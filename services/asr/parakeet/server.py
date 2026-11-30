"""OpenAI-compatible speech-to-text API for Parakeet TDT checkpoints on MLX (mlx-audio, ain-soph fork), behind
llama-swap. Deployed: moondream/parakeet-ultra (CC-BY-4.0; post-trained nvidia/parakeet-tdt-0.6b-v3: same
architecture and tokenizer, 25 European languages with punctuation and capitalization).

Computation: mlx-audio's Parakeet (FastConformer encoder + TDT greedy decoding), float32 activations on the stored
weights (16-bit matrices as released, 32-bit norms / biases). Audio longer than --chunk-seconds is decoded in chunks of
that length overlapping by --overlap-seconds and merged by mlx-audio (longest common token run in the overlap); the
single-pass decode degrades on long input (nvidia v3: 12 min WER 16 %, chunked 60 s 3.8 %, 30 s 1.8 %; Ultra: 0.85 %
either way), so chunking is the default and also keeps attention memory bounded.

Endpoints: GET /health, GET /v1/models, POST /v1/audio/transcriptions (multipart: file, model, response_format json |
text | srt | vtt | verbose_json, timestamp_granularities[]; language / prompt / temperature accepted and unused: the
model detects the language and decodes greedily). Extra fields: chunk_seconds, overlap_seconds (defaults from the
command line). verbose_json: sentences as segments (start / end from the token durations), words (tokens joined at
SentencePiece word starts) and tokens.
"""
import argparse
import concurrent.futures as cf
import logging
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from http_api import SR, BadRequest, Handler, Server, ts  # noqa: E402

log = logging.getLogger("parakeet")


class Engine:
    def __init__(self, a):
        self.a, self.ready = a, False
        self.pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="parakeet")
        self.pool.submit(self._load).result()

    def _load(self):
        import mlx.core as mx
        from mlx_audio.stt import load
        mx.set_cache_limit(self.a.cache_limit_mb << 20)
        t = time.time()
        self.mx = mx
        self.model = load(self.a.model)
        self.model.set_dtype(mx.float32)   # mlx-audio loads bfloat16 by default; the release is 16 / 32-bit
        mx.eval(self.model.parameters())
        self.ready = True
        log.info("loaded %s in %.1f s", self.a.model, time.time() - t)

    def transcribe(self, audio, language, context, timestamps, fields=None):
        return self.pool.submit(self._run, audio, fields or {}).result()

    def _run(self, audio, f):
        mx = self.mx
        try:
            cs = float(f.get("chunk_seconds") or self.a.chunk_seconds)
            ov = float(f.get("overlap_seconds") or self.a.overlap_seconds)
        except ValueError:
            raise BadRequest("chunk_seconds / overlap_seconds must be numbers")
        if not (cs > 0 and 0 <= ov < cs):
            raise BadRequest("need chunk_seconds > 0 and 0 <= overlap_seconds < chunk_seconds")
        t = time.time()
        r = self.model.generate(mx.array(audio), dtype=mx.float32, chunk_duration=cs, overlap_duration=ov)
        log.info("%.1f s audio in %.2f s", len(audio) / SR, time.time() - t)
        mx.clear_cache()
        return r


def words_of(tokens):
    words = []
    for tk in tokens:
        if not words or tk.text.startswith(" "):
            words.append({"word": tk.text.strip(), "start": tk.start, "end": tk.end})
        else:
            words[-1]["word"] += tk.text
            words[-1]["end"] = max(words[-1]["end"], tk.end)
    return [w for w in words if w["word"]]


def build_response(r, fmt, duration, words_wanted):
    text = r.text.strip()
    if fmt == "text":
        return "text/plain; charset=utf-8", text + "\n"
    if fmt == "json":
        return "application/json", {"text": text}
    sents = [s for s in r.sentences if s.text.strip()]
    if fmt in ("srt", "vtt"):
        sep = "." if fmt == "vtt" else ","
        body = "WEBVTT\n\n" if fmt == "vtt" else ""
        for i, s in enumerate(sents, 1):
            body += ("" if fmt == "vtt" else f"{i}\n") + f"{ts(s.start, sep)} --> {ts(s.end, sep)}\n{s.text.strip()}\n\n"
        return ("text/vtt" if fmt == "vtt" else "text/plain") + "; charset=utf-8", body
    toks = [t for s in sents for t in s.tokens]
    out = {"task": "transcribe", "language": None, "duration": round(duration, 3), "text": text,
           "segments": [{"id": i, "start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()}
                        for i, s in enumerate(sents)],
           "words": [{"word": w["word"], "start": round(w["start"], 3), "end": round(w["end"], 3)} for w in words_of(toks)],
           "tokens": [{"id": t.id, "text": t.text, "start": round(t.start, 3), "duration": round(t.duration, 3)} for t in toks]}
    return "application/json", out


class FieldsHandler(Handler):
    """http_api.Handler, but the engine also gets the form fields (chunk_seconds, overlap_seconds) and verbose_json is
    the default answer."""

    def _transcriptions(self, body):
        import email.parser
        import email.policy
        from http_api import FORMATS, decode_audio
        if not self.server.engine.ready:
            return self._error(503, "model is still loading", "server_error")
        ctype = self.headers.get("Content-Type", "")
        if not ctype.startswith("multipart/form-data"):
            raise BadRequest("transcriptions require multipart/form-data")
        msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
            f"Content-Type: {ctype}\r\n\r\n".encode() + body)
        fields, audio_raw = {}, None
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if name == "file":
                audio_raw = part.get_payload(decode=True)
            elif name:
                fields[name] = part.get_payload(decode=True).decode(errors="replace").strip()
        if not audio_raw:
            raise BadRequest("file is required")
        fmt = (fields.get("response_format") or "verbose_json").lower()
        if fmt not in FORMATS:
            raise BadRequest(f"response_format must be one of {', '.join(FORMATS)}")
        audio = decode_audio(audio_raw)
        if len(audio) / SR < 0.05:
            raise BadRequest("audio is too short")
        r = self.server.engine.transcribe(audio, None, "", True, fields)
        ctype_out, payload = build_response(r, fmt, len(audio) / SR, True)
        self._send(200, ctype_out, payload)


def main():
    models = Path(os.environ.get("LLM_MODELS", Path.home() / "models"))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model", default=str(models / "parakeet-ultra"))
    p.add_argument("--model-id", default="parakeet-ultra")
    p.add_argument("--chunk-seconds", type=float, default=60.0)
    p.add_argument("--overlap-seconds", type=float, default=5.0)
    p.add_argument("--cache-limit-mb", type=int, default=512)
    a = p.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    logging.basicConfig(level=logging.INFO, format="[parakeet] %(message)s")
    server = Server((a.host, a.port), FieldsHandler)
    server.model_id = a.model_id
    server.response_builder = build_response
    server.engine = type("Loading", (), {"ready": False})()
    threading.Thread(target=lambda: setattr(server, "engine", Engine(a)), daemon=True).start()
    server.serve_forever()


if __name__ == "__main__":
    main()

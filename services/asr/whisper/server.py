"""Whisper MLX models behind the shared local OpenAI audio HTTP API.

--no-timestamp-tokens (TheWhisper large-v3-turbo): decode without timestamp tokens. That checkpoint was fine-tuned
without them; in timestamp mode it starts at a late timestamp and drops the first word (en100 WER 5.66 % vs 1.81 % for
the official Transformers short-form decode). Audio up to 30 s is one window; longer audio is cut at FireRedVAD speech
segments merged into pieces of at most 30 s (mlx_whisper clip_timestamps), so no word is cut by a fixed 30 s window.
Word timestamps come from the cross-attention alignment heads either way."""
import argparse
import concurrent.futures as cf
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from http_api import SR, Handler, Server, ts

log = logging.getLogger("whisper-mlx-server")


class Engine:
    def __init__(self, path, no_ts=False, vad_dir=None):
        self.ready = False
        self.path, self.no_ts, self.vad_dir = path, no_ts, vad_dir
        self.pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper-mlx")
        self.pool.submit(self._load).result()

    def _load(self):
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder
        mx.set_cache_limit(512 * 1024**2)
        t = time.time()
        model = ModelHolder.get_model(self.path, mx.float16)
        mx.eval(model.parameters())
        self.vad = None
        if self.no_ts and self.vad_dir:
            sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "audio" / "analysis"))
            from firered import FireRed, VAD_DEFAULTS
            self.vad, self.vad_params = FireRed(self.vad_dir, "vad", "cpu"), dict(VAD_DEFAULTS)
        self.ready = True
        log.info("loaded %s in %.1fs", self.path, time.time() - t)

    def transcribe(self, audio, language, context, timestamps):
        return self.pool.submit(self._run, audio, language, context, timestamps).result()

    def _run(self, audio, language, context, timestamps):
        import mlx_whisper
        from mlx_whisper.tokenizer import LANGUAGES
        if language:
            language = language.lower()
            language = {v.lower(): k for k, v in LANGUAGES.items()}.get(language, language)
            if language not in LANGUAGES:
                from http_api import BadRequest
                raise BadRequest("unsupported language")
        t = time.time()
        extra = {}
        if self.no_ts:
            extra["without_timestamps"] = True
            if len(audio) > 30 * SR and self.vad is not None:
                extra["clip_timestamps"] = self.clips(audio)
        r = mlx_whisper.transcribe(audio, path_or_hf_repo=self.path, language=language,
                                  initial_prompt=context or None, word_timestamps=timestamps,
                                  condition_on_previous_text=False, temperature=0.0, verbose=None, **extra)
        log.info("transcribed %.1fs in %.2fs (lang=%s, timestamps=%s)",
                 len(audio) / SR, time.time() - t, r.get("language"), timestamps)
        return r


    def clips(self, audio, max_s=30.0):
        """FireRedVAD speech segments (official defaults: at most 20 s each) merged in order into pieces of at most
        max_s seconds -> [start, end, start, end, ...] for mlx_whisper's clip_timestamps."""
        segs = self.vad.detect(audio, self.vad_params)["events"]["speech"]["segments"]
        out = []
        for a, b in segs:
            if out and b - out[-2] <= max_s:
                out[-1] = b
            else:
                out += [a, b]
        return out or [0.0, len(audio) / SR]


def build_response(r, fmt, duration, words_wanted):
    if fmt == "text":
        return "text/plain; charset=utf-8", r["text"].strip() + "\n"
    if fmt == "json":
        return "application/json", {"text": r["text"].strip()}
    segments = r.get("segments") or []
    if fmt in ("srt", "vtt"):
        body = "WEBVTT\n\n" if fmt == "vtt" else ""
        sep = "." if fmt == "vtt" else ","
        for i, seg in enumerate(segments, 1):
            if fmt == "srt":
                body += f"{i}\n"
            body += f"{ts(seg['start'], sep)} --> {ts(seg['end'], sep)}\n{seg['text'].strip()}\n\n"
        return "text/vtt; charset=utf-8" if fmt == "vtt" else "text/plain; charset=utf-8", body
    result = {"task": "transcribe", "language": r.get("language"), "duration": round(duration, 3),
              "text": r["text"].strip(), "segments": segments}
    if words_wanted:
        result["words"] = [w for seg in segments for w in seg.get("words", [])]
    return "application/json", result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model", default=str(Path.home() / "models/whisper-large-v3-mlx"))
    p.add_argument("--model-id", default="whisper-large-v3")
    p.add_argument("--no-timestamp-tokens", action="store_true",
                   help="decode without timestamp tokens; long audio cut at VAD speech segments (--vad)")
    p.add_argument("--vad", default=None, help="FireRedVAD model dir (VAD) for --no-timestamp-tokens")
    a = p.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    logging.basicConfig(level=logging.INFO, format="[whisper-mlx] %(message)s")
    server = Server((a.host, a.port), Handler)
    server.model_id = a.model_id
    server.response_builder = build_response
    server.engine = type("Loading", (), {"ready": False})()
    import threading
    threading.Thread(target=lambda: setattr(server, "engine", Engine(a.model, a.no_timestamp_tokens, a.vad)), daemon=True).start()
    server.serve_forever()


if __name__ == "__main__":
    main()

"""Haas-ja-v1.0 (Japanese ASR, MLX port haas-ja-local) behind the shared local OpenAI audio HTTP API.

Model: Third Intelligence Haas-ja-v1.0 (Apache-2.0), 0.6B FastConformer encoder + TDT decoder with a Kimi Delta
Attention prediction network, run by haas-ja-local (ain-soph fork, branch serving) from the BF16 MLX weights.

Real constraints (everything else is passed through or ignored, never capped):
- Japanese only: the model has a Japanese-only vocabulary and no language token, so `language` other than ja /
  japanese / auto is a 400.
- No prompt conditioning (TDT has no text context), so `prompt` is accepted and ignored; `temperature` likewise
  (decoding is greedy TDT, as in NeMo).
- Timestamps come from the TDT token frames: one encoder frame = 80 ms (hop 10 ms x subsampling 8), so every start
  and end is a multiple of 80 ms. There are no word-level times (Japanese has no word spaces); `words` in
  verbose_json are tokenizer pieces with their own times.
- Long audio: the model's own handling, i.e. audio over 30 s is cut at the quietest 100 ms window within +-2 s of
  every 30 s mark and each piece is decoded on its own (haas_ja_local.transcribe). No VAD: Silero VAD drops
  whispered speech (reports/ja-asr-eval.md). Memory is bounded by the 32 s piece, so there is no length limit.
"""
import argparse
import concurrent.futures as cf
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from http_api import SR, BadRequest, Handler, Server, ts

log = logging.getLogger("haas-ja-server")
JA = {"ja", "japanese", "jpn"}
SENTENCE_END = re.compile(r"[。．！？!?…]$")
PAUSE_S = 1.0   # a new segment starts after a silence (gap between tokens) of at least this long


class Engine:
    def __init__(self, path):
        self.ready = False
        self.path = path
        self.pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="haas-mlx")
        self.pool.submit(self._load).result()

    def _load(self):
        from haas_ja_local import load_model
        t = time.time()
        self.backend, self.tokenizer = load_model(self.path)   # BF16, MLX cache limit 1 GiB, TF32 off (library defaults)
        self.frame_s = self.backend.config.frame_seconds
        self.ready = True
        log.info("loaded %s in %.2fs (frame %.0f ms)", self.path, time.time() - t, self.frame_s * 1000)

    def transcribe(self, audio, language, context, timestamps):
        if language and language.lower() not in JA:
            raise BadRequest("Haas-ja-v1.0 transcribes Japanese only (language must be ja or omitted)")
        return self.pool.submit(self._run, audio, timestamps).result()

    def _run(self, audio, timestamps):
        from haas_ja_local import transcribe
        t = time.time()
        r = transcribe(self.backend, self.tokenizer, audio)
        log.info("transcribed %.1fs in %.2fs (%d tokens)", len(audio) / SR, time.time() - t, len(r.tokens))
        out = {"text": r.text, "language": "japanese"}
        if timestamps:
            out["segments"], out["words"] = self._segments(r)
        return out

    def _segments(self, r):
        """Token times -> sentence-like segments (split at sentence punctuation, at pauses >= PAUSE_S and at the
        model's 30 s piece boundaries) plus per-piece `words`."""
        from haas_ja_local.pipeline import token_records
        tok, f = self.tokenizer, self.frame_s
        words = [{"word": w["text"], "start": w["start"], "end": w["end"]}
                 for w in token_records(r.tokens, r.offsets, tok, f)]
        # a bare word-boundary piece "▁" carries no sound of its own (it is often emitted at frame 0 of a piece), so
        # segment times come from the first / last token with text
        spoken = [p != "▁" for p in tok.pieces([t.id for t in r.tokens])]
        segments, cur = [], []

        def start(i):
            return r.offsets[i] + r.tokens[i].frame * f

        def end(i):
            return start(i) + max(r.tokens[i].duration, 1) * f

        def flush():
            if not cur:
                return
            text = tok.decode([r.tokens[i].id for i in cur]).strip()
            timed = [i for i in cur if spoken[i]] or cur
            if text:
                segments.append({"id": len(segments), "start": round(start(timed[0]), 3), "end": round(end(timed[-1]), 3),
                                 "text": text, "tokens": [r.tokens[i].id for i in cur]})
            cur.clear()

        for i in range(len(r.tokens)):
            last = next((j for j in reversed(cur) if spoken[j]), None)
            if cur and (r.offsets[i] != r.offsets[cur[-1]] or
                        (spoken[i] and last is not None and start(i) - end(last) >= PAUSE_S)):
                flush()
            cur.append(i)
            if SENTENCE_END.search(tok.decode([r.tokens[i].id])):
                flush()
        flush()
        return segments, words


def build_response(r, fmt, duration, words_wanted):
    text = r["text"].strip()
    if fmt == "text":
        return "text/plain; charset=utf-8", text + "\n"
    if fmt == "json":
        return "application/json", {"text": text}
    segments = r.get("segments") or []
    if fmt in ("srt", "vtt"):
        body = "WEBVTT\n\n" if fmt == "vtt" else ""
        sep = "." if fmt == "vtt" else ","
        for i, seg in enumerate(segments, 1):
            if fmt == "srt":
                body += f"{i}\n"
            body += f"{ts(seg['start'], sep)} --> {ts(seg['end'], sep)}\n{seg['text']}\n\n"
        return "text/vtt; charset=utf-8" if fmt == "vtt" else "text/plain; charset=utf-8", body
    result = {"task": "transcribe", "language": r["language"], "duration": round(duration, 3),
              "text": text, "segments": segments}
    if words_wanted:
        result["words"] = r.get("words") or []
    return "application/json", result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model", default=str(Path.home() / "models/haas-ja-v1.0-mlx"))
    p.add_argument("--model-id", default="haas-ja-v1.0")
    a = p.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    logging.basicConfig(level=logging.INFO, format="[haas-ja] %(message)s")
    server = Server((a.host, a.port), Handler)
    server.model_id = a.model_id
    server.response_builder = build_response
    server.engine = type("Loading", (), {"ready": False})()
    threading.Thread(target=lambda: setattr(server, "engine", Engine(a.model)), daemon=True).start()
    server.serve_forever()


if __name__ == "__main__":
    main()

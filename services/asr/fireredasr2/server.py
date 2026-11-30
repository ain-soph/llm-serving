"""OpenAI-compatible speech-to-text API for FireRedASR2-AED (FireRedTeam, Apache-2.0), behind llama-swap.

The official FireRedASR2S pipeline (FireRedAsr2System.process) with the official code (ain-soph/FireRedASR2S fork:
any torch device, per-token / per-word confidences, safe checkpoint loading), every model in FP32 on MPS:
  FireRedVAD (services/audio/analysis/firered.py, the same detector as /v1/audio/vad) -> speech segments
  -> FireRedASR2-AED (conformer encoder + transformer decoder, beam search) on the segments, several per batch
  -> word timestamps from the model's CTC head (torchaudio forced_align) and per-token confidences
  -> FireRedPunc (BERT) punctuation with timestamps -> sentences
  -> FireRedLID language / dialect per segment.
The model is trained on utterances up to 60 s (longer input may hallucinate; its positional table ends at 200 s),
so whole files go through the VAD (segments of at most 20 s by default), or the client gives `segments`.
Unlike the official pipeline, consecutive VAD segments are joined (with the pauses between them) into utterances of
at most `merge_seconds` (default 15; 0 = the official one utterance per VAD segment): FireRedVAD also cuts at 200 ms
pauses inside a sentence, and the AED then loses the context across the cut (zh100 CER 1.86 % without VAD, 2.93 % with
the official per-segment decode, 2.06 % merged; 12 min long_zh / long_en 0.79 / 0.85 -> 0.69 / 0.63 %; longer pieces
cost GPU memory with the square of their length; docs/performance.md).
GPU batches: segments sorted by length, rows limited by batch_size, --batch-seconds (rows x longest) and
--batch-seconds-sq (rows x longest^2: attention memory); a batch that runs out of MPS memory is split in halves.

Endpoints:
  GET  /health, GET /v1/models
  POST /v1/audio/transcriptions   multipart: file, model, response_format (json | text | srt | vtt | verbose_json,
       default verbose_json), timestamp_granularities[] (accepted; verbose_json always has segments and words),
       language / prompt / temperature (accepted, unused: the model detects zh / en / dialects itself and decodes
       with beam search), plus the pipeline's own options:
         vad (true), segments (JSON list of [start, end] seconds: transcribe these spans instead of running the VAD),
         VAD parameters as /v1/audio/vad (speech_threshold 0.4, max_speech_frame 2000, ...),
         punctuation (true), lid (true), beam_size (3), nbest (1), softmax_smoothing (1.25), length_penalty (0.6),
         eos_penalty (1.0), decode_max_len (0 = encoder length), batch_size (16; rows per GPU batch, reduced by the
         batch budgets above), merge_seconds (15; 0..200), merge_gap (no limit: longest pause joined, seconds).
JSON answers taking longer than 30 s start at once with 200 and a space every 15 s (proxy read timeouts); a later
failure then comes as {"error": ...} in that body.
"""
import argparse
import concurrent.futures as cf
import email.parser
import email.policy
import json
import logging
import os
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))                        # services/asr: http_api
sys.path.insert(0, str(HERE.parents[2] / "audio" / "analysis"))  # firered.py (FireRedVAD)
from http_api import SR, BadRequest, Handler as BaseHandler, Server, decode_audio, ts  # noqa: E402

log = logging.getLogger("fireredasr2")
FORMATS = ("json", "text", "srt", "vtt", "verbose_json")
MAX_SECONDS = 200.0          # positional encoding table: 5000 encoder frames x 40 ms
TRAINED_SECONDS = 60.0       # official FAQ: up to 60 s per utterance
KEEPALIVE_AFTER, KEEPALIVE_EVERY = 30, 15
MERGE_SECONDS, MERGE_GAP = 15.0, float("inf")   # VAD segments joined into utterances (merge_spans)


class HTTPError(BadRequest):
    def __init__(self, msg, status=400):
        super().__init__(msg)
        self.status = status


DECODE = dict(beam_size=3, nbest=1, softmax_smoothing=1.25, length_penalty=0.6, eos_penalty=1.0, decode_max_len=0)


def _bool(v, name):
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise BadRequest(f"{name} must be true or false")


def _num(fields, name, default, kind=float, lo=None, hi=None):
    v = fields.get(name)
    if v in (None, ""):
        return default
    try:
        v = kind(float(v)) if kind is int else float(v)
    except (TypeError, ValueError):
        raise BadRequest(f"{name} must be a number")
    if not np.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise BadRequest(f"{name} must be within [{lo}, {hi if hi is not None else 'inf'}]")
    return v


class Engine:
    """Owns the PyTorch models; GPU work runs one request at a time on one thread."""

    def __init__(self, a):
        self.a = a
        self.ready = False
        self.pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="fireredasr2")
        self.pool.submit(self._load).result()

    def _load(self):
        import torch
        from fireredasr2s.fireredasr2.asr import FireRedAsr2, FireRedAsr2Config
        from fireredasr2s.fireredpunc.punc import FireRedPunc, FireRedPuncConfig
        from firered import FireRed
        t = time.time()
        dev = self.a.device
        self.torch = torch
        self.cfg = FireRedAsr2Config(use_gpu=False, device=dev, return_timestamp=True)
        self.asr = FireRedAsr2.from_pretrained("aed", self.a.model, self.cfg)
        self.punc = FireRedPunc.from_pretrained(self.a.punc, FireRedPuncConfig(use_gpu=False, device=dev)) \
            if self.a.punc else None
        self.lid = None
        if self.a.lid:
            from fireredasr2s.fireredlid.lid import FireRedLid, FireRedLidConfig
            self.lid = FireRedLid.from_pretrained(self.a.lid, FireRedLidConfig(use_gpu=False, device=dev))
        self.vad = FireRed(self.a.vad, "vad", "cpu")
        if dev == "mps":
            weights = torch.mps.driver_allocated_memory()
            limit = weights + int(self.a.mps_work_gb * (1 << 30))
            torch.mps.set_per_process_memory_fraction(min(1.0, limit / torch.mps.recommended_max_memory()))
            self.keep = weights + int(self.a.mps_keep_gb * (1 << 30))
            log.info("MPS: weights %.2f GiB, limit %.2f GiB", weights / 2**30, limit / 2**30)
        self.ready = True
        log.info("loaded in %.1f s (punc=%s, lid=%s, device=%s)", time.time() - t, bool(self.punc), bool(self.lid), dev)

    def run(self, audio, opts):
        return self.pool.submit(self._run, audio, opts).result()

    # ------------------------------------------------------------ pipeline (FireRedAsr2System.process)
    def _run(self, audio, o):
        torch = self.torch
        t0 = time.time()
        dur = len(audio) / SR
        x16 = audio.astype(np.float32) * np.float32(32768)   # the official path reads int16 sample values
        if o["segments"] is not None:
            spans, vad_segments = o["segments"], None
        elif o["vad"]:
            r = self.vad.detect(audio, o["vad_params"])
            vad_segments = [tuple(s) for s in r["events"]["speech"]["segments"]]
            spans = merge_spans(vad_segments, o["merge_seconds"], o["merge_gap"])
        else:
            spans, vad_segments = [(0.0, dur)], None
        t_vad = time.time() - t0
        too_long = [(a, b) for a, b in spans if b - a > MAX_SECONDS]
        if too_long:
            raise BadRequest(f"a segment of {too_long[0][1] - too_long[0][0]:.1f} s is longer than the model's "
                             f"{MAX_SECONDS:.0f} s position table; use the VAD or shorter segments")
        utts = []
        for a, b in spans:
            w = x16[int(a * SR):int(b * SR)]
            if len(w) >= 400:      # at least one 25 ms fbank frame
                utts.append({"start": a, "end": b, "wav": w})
        # ASR (+ LID) in batches of similar length, longest first
        order = sorted(range(len(utts)), key=lambda i: -len(utts[i]["wav"]))
        self.asr.config = self.cfg.__class__(use_gpu=False, device=self.cfg.device, return_timestamp=True,
                                             beam_size=o["beam_size"], nbest=o["nbest"],
                                             softmax_smoothing=o["softmax_smoothing"],
                                             aed_length_penalty=o["length_penalty"], eos_penalty=o["eos_penalty"],
                                             decode_max_len=o["decode_max_len"])
        t_asr = t_lid = 0.0
        k = 0
        while k < len(order):
            longest = max(len(utts[order[k]]["wav"]) / SR, 1e-3)
            rows = max(1, min(o["batch_size"], int(self.a.batch_seconds // longest),
                              int(self.a.batch_seconds_sq // longest ** 2)))
            idx = order[k:k + rows]
            k += rows
            ids = [f"u{i}" for i in idx]
            wavs = [(SR, utts[i]["wav"]) for i in idx]
            t = time.time()
            res = self._complete(self.asr.transcribe, ids, wavs)
            t_asr += time.time() - t
            for i, r in zip(idx, res):
                utts[i]["asr"] = r
            if self.lid is not None and o["lid"]:
                t = time.time()
                for i, r in zip(idx, self._complete(self.lid.process, ids, wavs)):
                    utts[i]["lid"] = r
                t_lid += time.time() - t
        # official filter: empty text, <blank>, <sil>
        kept = [u for u in utts if u.get("asr", {}).get("text", "").strip()
                and not re.search(r"(<blank>)|(<sil>)", u["asr"]["text"])]
        t = time.time()
        if self.punc is not None and o["punctuation"] and kept:
            punc = []
            for s in range(0, len(kept), 32):
                part = kept[s:s + 32]
                punc += self._guard(self.punc.process_with_timestamp, [u["asr"].get("timestamp", []) for u in part],
                                    [f"p{j}" for j in range(len(part))])
            for u, p in zip(kept, punc):
                u["punc"] = p
        t_punc = time.time() - t
        if self.a.device == "mps" and torch.mps.driver_allocated_memory() > self.keep:
            torch.mps.empty_cache()
        out = self._assemble(kept, vad_segments, dur, o)
        out["timings"] = {"vad": round(t_vad, 3), "asr": round(t_asr, 3), "lid": round(t_lid, 3),
                          "punctuation": round(t_punc, 3), "total": round(time.time() - t0, 3)}
        log.info("%.1f s audio, %d segments: %.2f s (asr %.2f, lid %.2f, punc %.2f)", dur, len(utts),
                 time.time() - t0, t_asr, t_lid, t_punc)
        return out

    def _complete(self, fn, ids, wavs):
        """The official transcribe / process catch every exception and return fewer results (an MPS
        out-of-memory included): retry with the allocator cache emptied, then split the batch in halves (down to one
        segment) instead of dropping text; one segment that still fails -> 507."""
        def ok(res):
            return len(res) == len(ids) and all(r.get("uttid") == u for r, u in zip(res, ids))
        try:
            res = self._guard(fn, ids, wavs)
            if ok(res):
                return res
        except HTTPError as e:
            if e.status != 507:
                raise
        if self.a.device == "mps":
            self.torch.mps.empty_cache()
        if len(ids) > 1:
            h = len(ids) // 2
            log.info("%s: batch of %d failed, splitting", fn.__qualname__, len(ids))
            return self._complete(fn, ids[:h], wavs[:h]) + self._complete(fn, ids[h:], wavs[h:])
        res = self._guard(fn, ids, wavs)
        if ok(res):
            return res
        raise HTTPError(f"{fn.__qualname__} failed on a segment of {len(wavs[0][1]) / SR:.1f} s (see the server "
                        "log); shorter segments (merge_seconds, max_speech_frame) may help", 507)

    def _guard(self, fn, *a):
        """MPS out-of-memory: empty the cache and retry once, then 507."""
        torch = self.torch
        try:
            return fn(*a)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or self.a.device != "mps":
                raise
            torch.mps.empty_cache()
            try:
                return fn(*a)
            except RuntimeError as e2:
                if "out of memory" in str(e2).lower():
                    raise HTTPError("this request needs more GPU memory than the service's limit; "
                                    "use a smaller batch_size", 507)
                raise

    def _assemble(self, kept, vad_segments, dur, o):
        """Same assembly as FireRedAsr2System.process (sentences from the punctuated timestamps, the first / last
        sentence of a segment stretched to the segment edges, words shifted by the segment start), in seconds, with
        the per-word confidences and per-segment details added."""
        sentences, words, segs = [], [], []
        for si, u in enumerate(kept):
            r, a, b = u["asr"], u["start"], u["end"]
            lid = u.get("lid") or {}
            lang, lconf = lid.get("lang") or None, lid.get("confidence", 0)
            if "punc" in u:
                ps = u["punc"]["punc_sentences"]
                for i, p in enumerate(ps):
                    s = a if i == 0 else a + p["start_s"]
                    e = b if i == len(ps) - 1 else a + p["end_s"]
                    sentences.append({"start": s, "end": e, "text": p["punc_text"], "segment": si})
            else:
                sentences.append({"start": a, "end": b, "text": r["text"], "segment": si})
            wc = r.get("word_confidences") or [None] * len(r.get("timestamp", []))
            for (w, s, e), c in zip(r.get("timestamp", []), wc):
                words.append({"word": w, "start": round(a + s, 3), "end": round(a + e, 3), "confidence": c,
                              "segment": si})
            segs.append({"start": round(a, 3), "end": round(b, 3), "text": r["text"], "confidence": r["confidence"],
                         "token_confidences": r.get("token_confidences"), "language": lang,
                         "language_confidence": lconf})
        text = "".join(s["text"] for s in sentences) if (self.punc is not None and o["punctuation"]) else \
            " ".join(s["text"] for s in sentences)
        text = re.sub(r'([.,!?])\s*([a-zA-Z])', r'\1 \2', text)    # official: space after English punctuation
        langs = Counter()
        for sg in segs:
            if sg["language"]:
                langs[sg["language"]] += sg["end"] - sg["start"]
        return {"text": text, "language": langs.most_common(1)[0][0] if langs else None, "duration": round(dur, 3),
                "sentences": sentences, "words": words, "utterances": segs,
                "vad_segments": [[round(s, 3), round(e, 3)] for s, e in vad_segments] if vad_segments else None}


def merge_spans(segs, max_s, max_gap):
    """Consecutive VAD speech segments joined (with the pause between them) into utterances of at most max_s
    seconds, never across a pause longer than max_gap. The official pipeline transcribes every VAD segment on its
    own (max_s = 0); FireRedVAD also splits at 200 ms pauses inside a sentence, and the AED then loses the context
    across the cut (zh100 CER 1.86 -> 2.93 %, see the module docstring)."""
    out = []
    for a, b in segs:
        if out and max_s > 0 and b - out[-1][0] <= max_s and a - out[-1][1] <= max_gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def build_response(r, fmt, model_id):
    if fmt == "text":
        return "text/plain; charset=utf-8", r["text"] + "\n"
    if fmt == "json":
        return "application/json", {"text": r["text"]}
    cues = r["sentences"]
    if fmt in ("srt", "vtt"):
        sep = "." if fmt == "vtt" else ","
        body = "WEBVTT\n\n" if fmt == "vtt" else ""
        for i, c in enumerate(cues, 1):
            body += ("" if fmt == "vtt" else f"{i}\n") + f"{ts(c['start'], sep)} --> {ts(c['end'], sep)}\n{c['text'].strip()}\n\n"
        return ("text/vtt" if fmt == "vtt" else "text/plain") + "; charset=utf-8", body
    utt = r["utterances"]
    out = {"task": "transcribe", "model": model_id, "language": r["language"], "duration": r["duration"],
           "text": r["text"],
           "segments": [{"id": i, "start": round(c["start"], 3), "end": round(c["end"], 3), "text": c["text"],
                         "confidence": utt[c["segment"]]["confidence"], "language": utt[c["segment"]]["language"],
                         "utterance": c["segment"]} for i, c in enumerate(cues)],
           "words": [{"word": w["word"], "start": w["start"], "end": w["end"], "confidence": w["confidence"],
                      "utterance": w["segment"]} for w in r["words"]],
           "utterances": utt, "vad_segments": r["vad_segments"], "timings": r["timings"]}
    return "application/json", out


class Keepalive(threading.Thread):
    def __init__(self, h):
        super().__init__(daemon=True)
        self.h, self.stop, self.lock, self.started = h, threading.Event(), threading.Lock(), False

    def run(self):
        if self.stop.wait(KEEPALIVE_AFTER):
            return
        try:
            with self.lock:
                if self.stop.is_set():
                    return
                self.h.send_response(200)
                self.h.send_header("Content-Type", "application/json")
                self.h.send_header("Transfer-Encoding", "chunked")
                self.h.end_headers()
                self.started = True
                self.h._chunk(b" ")
            while not self.stop.wait(KEEPALIVE_EVERY):
                with self.lock:
                    if not self.stop.is_set():
                        self.h._chunk(b" ")
        except OSError:
            pass

    def finish(self):
        with self.lock:
            self.stop.set()
        if self.is_alive():
            self.join()


class Handler(BaseHandler):
    server_version = "local-fireredasr2"

    def _chunk(self, data):
        if data:
            self.wfile.write(b"%x\r\n" % len(data))
            self.wfile.write(data)
            self.wfile.write(b"\r\n")

    def _reply(self, ka, status, ctype, body):
        if ka is not None:
            ka.finish()
        if ka is not None and ka.started:
            if not isinstance(body, (bytes, str)):
                body = json.dumps(body, ensure_ascii=False)
            self._chunk(body.encode() if isinstance(body, str) else body)
            self.wfile.write(b"0\r\n\r\n")
            return
        self._send(status, ctype, body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        if self.path != "/v1/audio/transcriptions":
            return self._error(404, f"unknown path {self.path}")
        ka = None
        try:
            eng = self.server.engine
            if not eng.ready:
                return self._error(503, "model is still loading", "server_error")
            ctype = self.headers.get("Content-Type", "")
            if not ctype.startswith("multipart/form-data"):
                raise BadRequest("transcriptions require multipart/form-data")
            msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
                f"Content-Type: {ctype}\r\n\r\n".encode() + body)
            fields, raw = {}, None
            for part in msg.iter_parts():
                name = part.get_param("name", header="content-disposition")
                if name == "file":
                    raw = part.get_payload(decode=True)
                elif name:
                    fields[name] = part.get_payload(decode=True).decode(errors="replace").strip()
            if not raw:
                raise BadRequest("file is required")
            fmt = (fields.get("response_format") or "verbose_json").lower()
            if fmt not in FORMATS:
                raise BadRequest(f"response_format must be one of {', '.join(FORMATS)}")
            o = self._options(fields)
            audio = decode_audio(raw)
            if len(audio) / SR < 0.05:
                raise BadRequest("audio is too short")
            if not o["vad"] and o["segments"] is None and len(audio) / SR > MAX_SECONDS:
                raise BadRequest(f"{len(audio) / SR:.1f} s without VAD: the model's position table ends at "
                                 f"{MAX_SECONDS:.0f} s (trained up to {TRAINED_SECONDS:.0f} s); keep vad=true or "
                                 "give segments")
            if fmt in ("json", "verbose_json"):
                ka = Keepalive(self)
                ka.start()
            r = eng.run(audio, o)
            ctype_out, payload = build_response(r, fmt, self.server.model_id)
            self._reply(ka, 200, ctype_out, payload)
        except BadRequest as e:
            self._fail(ka, getattr(e, "status", 400), str(e))
        except Exception as e:
            log.exception("transcription failed")
            self._fail(ka, 500, f"transcription failed: {e}", "server_error")

    def _fail(self, ka, status, message, kind="invalid_request_error"):
        self._reply(ka, status, "application/json", {"error": {"message": message, "type": kind}})

    def _options(self, f):
        from firered import VAD_DEFAULTS
        o = {"vad": _bool(f.get("vad", "true"), "vad"), "punctuation": _bool(f.get("punctuation", "true"), "punctuation"),
             "lid": _bool(f.get("lid", "true"), "lid")}
        o["beam_size"] = _num(f, "beam_size", DECODE["beam_size"], int, 1, 64)
        o["nbest"] = _num(f, "nbest", DECODE["nbest"], int, 1, o["beam_size"])
        o["softmax_smoothing"] = _num(f, "softmax_smoothing", DECODE["softmax_smoothing"], float, 1e-3)
        o["length_penalty"] = _num(f, "length_penalty", DECODE["length_penalty"], float, 0.0)
        o["eos_penalty"] = _num(f, "eos_penalty", DECODE["eos_penalty"], float, 1e-6)
        o["decode_max_len"] = _num(f, "decode_max_len", DECODE["decode_max_len"], int, 0)
        o["batch_size"] = _num(f, "batch_size", 16, int, 1)
        o["merge_seconds"] = _num(f, "merge_seconds", MERGE_SECONDS, float, 0.0, MAX_SECONDS)
        o["merge_gap"] = _num(f, "merge_gap", MERGE_GAP, float, 0.0)
        vp = {}
        for k, v in VAD_DEFAULTS.items():
            kind = int if isinstance(v, int) else float
            lo, hi = (0.0, 1.0) if k.endswith("threshold") else (1 if k in ("chunk_max_frame", "min_speech_frame") else 0, None)
            vp[k] = _num(f, k, v, kind, lo, hi)
        o["vad_params"] = vp
        segs = f.get("segments")
        if segs:
            try:
                segs = json.loads(segs)
                o["segments"] = [(float(s["start"]), float(s["end"])) if isinstance(s, dict) else (float(s[0]), float(s[1]))
                                 for s in segs]
            except (ValueError, TypeError, KeyError, IndexError):
                raise BadRequest("segments must be a JSON list of [start, end] or {\"start\", \"end\"} (seconds)")
            if any(not b > a or a < 0 for a, b in o["segments"]):
                raise BadRequest("every segment needs 0 <= start < end")
        else:
            o["segments"] = None
        return o


def main():
    models = Path(os.environ.get("LLM_MODELS", Path.home() / "models"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default=str(models / "fireredasr2-aed"))
    ap.add_argument("--punc", default=str(models / "firered-punc"), help="FireRedPunc dir ('' or none = no punctuation)")
    ap.add_argument("--lid", default=str(models / "firered-lid"),
                    help="FireRedLID dir ('' or none = no language id: 3.3 GiB less MPS memory; language fields are null)")
    ap.add_argument("--vad", default=str(models / "firered-vad" / "VAD"))
    ap.add_argument("--model-id", default="fireredasr2-aed")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch-seconds-sq", type=float, default=6400.0,
                    help="rows x longest row^2 (s^2) per GPU batch at most: encoder self-attention and decoder "
                         "cross-attention grow with the square of the length (16 x 20 s fit, 11 x 30 s did not)")
    ap.add_argument("--batch-seconds", type=float, default=320.0,
                    help="audio seconds per GPU batch at most (rows = min(batch_size, this / longest row))")
    ap.add_argument("--mps-work-gb", type=float, default=6.0, help="MPS allocations above the weights at most")
    ap.add_argument("--mps-keep-gb", type=float, default=2.0, help="empty the MPS cache above weights + this")
    a = ap.parse_args()
    a.punc, a.lid = ("" if v.lower() == "none" else v for v in (a.punc, a.lid))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    logging.basicConfig(level=logging.INFO, format="[fireredasr2] %(message)s")
    server = Server((a.host, a.port), Handler)
    server.model_id = a.model_id
    server.engine = type("Loading", (), {"ready": False})()
    threading.Thread(target=lambda: setattr(server, "engine", Engine(a)), daemon=True).start()
    log.info("listening on http://%s:%d", a.host, a.port)
    server.serve_forever()


if __name__ == "__main__":
    main()

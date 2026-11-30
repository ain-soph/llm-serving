"""Audio analysis HTTP server, started by llama-swap (entry audio-analysis): forced alignment, voice activity, audio
events, speaker embeddings, audio tagging, diarization and quality scores with small models that share one process.

  POST /v1/audio/alignments          qwen3-forcedaligner-0.6b | qwen3-forcedaligner-ultra (+ Local Head, refine)
                                                                    text <-> audio: start / end of every unit
  POST /v1/audio/vad                 firered-vad | silero-vad      speech probability per frame (10 / 32 ms) + segments
  POST /v1/audio/events              firered-aed                   speech / singing / music per 10 ms frame + segments
  POST /v1/audio/speaker-embeddings  redimnet2-plus | redimnet2-b6-cnc 192-d speaker embedding per piece / window
  POST /v1/audio/tags                ced-base                      527 AudioSet class probabilities per piece / window
  POST /v1/audio/diarizations        nemotron-3-diarization        who spoke when: up to 8 speakers per 10 ms frame
  POST /v1/audio/quality             audiobox-aesthetics | utmosv2 | squim | tts-suitability | brouhaha
                                     CE / CU / PC / PQ (1-10) per piece and 10 s window | naturalness MOS (1-5) |
                                     MOS + STOI / PESQ / SI-SDR (per <= 30 s chunk) | p(suitable as TTS training data) |
                                     speech activity + SNR + C50 clarity (reverberation) per 16.875 ms frame
  GET  /health, GET /v1/models

Request: multipart/form-data (file=@a.wav [, file=@b.wav ...], other fields as text) or JSON
({"audio": "<base64 | data URL>" or a list of them, other fields}). Audio: anything ffmpeg reads, any length; it is
decoded to 16 kHz (every model here runs at 16 kHz; other rates are resampled by ffmpeg in memory) and the channels
are averaged (the models take one channel). `model` picks among the models of an endpoint (default: the first listed).
`segments` (JSON list of [start, end] or {"start", "end", ...} in seconds) restricts the work to those spans of the
(first) file; `window` + `hop` (seconds) cut sliding windows (embeddings, tags). Each endpoint returns everything the
model produces by default (frame probabilities, raw timestamps, confidences); float arrays come as JSON numbers
(9 significant digits = exact float32) or, with `encoding=base64`, as base64 little-endian float32.
JSON answers taking longer than 30 s start at once with 200 and a space every 15 s (proxy read timeouts); a later
failure then comes as {"error": ...} in that body.
"""
import argparse
import base64
import binascii
import concurrent.futures as cf
import json
import logging
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
log = logging.getLogger("audio-analysis")
SR = 16000
COPY = 1 << 20
KEEPALIVE_AFTER, KEEPALIVE_EVERY = 30, 15

# model id -> (endpoint, loader key, description); the first model of an endpoint is its default
MODELS = {
    "qwen3-forcedaligner-0.6b": ("alignments", "Qwen3-ForcedAligner-0.6B (8-bit weights, MLX)"),
    "firered-vad": ("vad", "FireRedVAD non-streaming DFSMN"),
    "firered-aed": ("events", "FireRedAED: speech / singing / music"),
    "redimnet2-plus": ("speaker-embeddings", "ReDimNet2+ (B6, LMFT; channel / codec robust)"),
    "redimnet2-b6-cnc": ("speaker-embeddings", "ReDimNet2-B6 trained on VoxBlink2 + VoxCeleb2 + CN-Celeb2 (release b6-vb2+vox2+cnc2_v0-lm)"),
    "ced-base": ("tags", "CED-Base AudioSet tagging (527 classes)"),
    "audiobox-aesthetics": ("quality", "Audiobox Aesthetics: content enjoyment / usefulness, production complexity / quality"),
    "utmosv2": ("quality", "UTMOSv2 naturalness MOS (fusion_stage3, fold 0)"),
    "nemotron-3-diarization": ("diarizations", "NVIDIA Nemotron 3 Diarization (8 speakers, overlap aware)"),
    "qwen3-forcedaligner-ultra": ("alignments", "Qwen3-ForcedAligner-Ultra (17slever17: fine-tuned official aligner, "
                                                "8-bit MLX) + its Local Head (10 ms boundary refinement)"),
    "silero-vad": ("vad", "Silero VAD v6 (silero-vad 6.3, TorchScript on the CPU)"),
    "squim": ("quality", "TorchAudio-Squim: MOS against a non-matching clean reference + STOI / PESQ / SI-SDR"),
    "tts-suitability": ("quality", "TTS-Suitability-Classifier (lab260; omniASR wav2vec2 300M): suitable as TTS "
                                   "training data?"),
    "brouhaha": ("quality", "Brouhaha (blind): speech activity, SNR and C50 clarity per frame; low C50 = reverberant"),
}
ENDPOINTS = {}
for _id, (_ep, _) in MODELS.items():
    ENDPOINTS.setdefault(_ep, []).append(_id)


class BadRequest(Exception):
    def __init__(self, msg, status=400):
        super().__init__(msg)
        self.status = status


# ---------------------------------------------------------------- request parsing
def parse_multipart(chunks, ctype, d):
    """Streams a multipart/form-data body -> ({field: [values]}, [file paths]). Parts with a filename or named
    file / file[] / audio go to files in d as they arrive; other parts are text fields (repeatable)."""
    m = re.search(r'boundary="?([^";]+)"?', ctype)
    if not m:
        raise BadRequest("multipart/form-data without a boundary")
    delim = b"\r\n--" + m.group(1).encode()
    keep = len(delim) + 4
    fields, files, out, cur, name, buf, state = {}, [], None, None, None, b"\r\n", "preamble"
    try:
        for data in chunks:
            buf += data
            while True:
                if state in ("preamble", "body"):
                    k = buf.find(delim)
                    piece = buf[:k] if k >= 0 else buf[:max(0, len(buf) - keep)]
                    if state == "body":
                        if out is not None:
                            out.write(piece)
                        elif cur is not None:
                            cur.append(piece)
                    buf = buf[len(piece):]
                    if k < 0:
                        break
                    if out is not None:
                        out.close()
                        out = None
                    elif cur is not None:
                        fields.setdefault(name, []).append(b"".join(cur).decode(errors="replace"))
                        cur = None
                    buf, state = buf[len(delim):], "after"
                if state == "after":
                    if len(buf) < 2:
                        break
                    if buf[:2] == b"--":
                        state = "end"
                        break
                    state = "head"
                if state == "head":
                    h = buf.find(b"\r\n\r\n")
                    if h < 0:
                        if len(buf) > 1 << 16:
                            raise BadRequest("malformed multipart body (part headers)")
                        break
                    head = buf[:h].decode("utf-8", errors="replace")
                    buf, state = buf[h + 4:], "body"
                    nm = re.search(r'\bname="([^"]*)"', head)
                    name = nm.group(1) if nm else None
                    if re.search(r'\bfilename="', head) or name in ("file", "file[]", "audio", "audio[]"):
                        path = os.path.join(d, f"in{len(files)}")
                        files.append(path)
                        out = open(path, "wb")
                    elif name is not None:
                        cur = []
                if state == "end":
                    break
    finally:
        if out is not None:
            out.close()
    if state != "end":
        raise BadRequest("malformed multipart body")
    return fields, files


def audio_from_json(v, d, i):
    """base64 or data URL string -> file path (never a local path or a URL: request strings are not opened)."""
    if not isinstance(v, str):
        raise BadRequest("audio must be base64 or a data: URL (or a list of them)")
    if v.startswith("data:"):
        v = v.split(",", 1)[1] if "," in v else ""
    try:
        raw = base64.b64decode(v, validate=False)
    except (binascii.Error, ValueError):
        raise BadRequest("audio is not valid base64")
    if not raw:
        raise BadRequest("empty audio")
    path = os.path.join(d, f"in{i}")
    with open(path, "wb") as f:
        f.write(raw)
    return path


# ---------------------------------------------------------------- audio
def decode(path):
    """Any file ffmpeg reads -> float32 mono 16 kHz (channel mean). 16 kHz files libsndfile reads are read directly."""
    import soundfile as sf
    try:
        info = sf.info(path)
        direct = info.samplerate == SR
    except Exception:
        direct = False
    if direct:
        x, _ = sf.read(path, dtype="float32", always_2d=True)
        return np.ascontiguousarray(x.mean(axis=1, dtype=np.float32) if x.shape[1] > 1 else x[:, 0])
    ff = os.environ.get("FFMPEG", "ffmpeg")
    probe = subprocess.run([ff[:-6] + "ffprobe" if ff.endswith("ffmpeg") else "ffprobe", "-v", "error",
                            "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0", path],
                           stdin=subprocess.DEVNULL, capture_output=True)
    try:
        ch = int(probe.stdout.split()[0])
    except (ValueError, IndexError):
        raise BadRequest("could not read the audio file (no audio stream)")
    p = subprocess.run([ff, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path, "-vn", "-map", "0:a:0",
                        "-ar", str(SR), "-f", "f32le", "pipe:1"], stdin=subprocess.DEVNULL, capture_output=True)
    if p.returncode != 0:
        raise BadRequest("could not decode the audio file: " + p.stderr.decode(errors="replace")[-300:])
    x = np.frombuffer(p.stdout, dtype=np.float32)
    x = x[:len(x) // ch * ch].reshape(-1, ch)
    return np.ascontiguousarray(x.mean(axis=1, dtype=np.float32) if ch > 1 else x[:, 0])


# ---------------------------------------------------------------- parameters
class Params:
    def __init__(self, fields):
        self.f = fields   # name -> value (JSON) or list of strings (multipart)

    def raw(self, name, default=None):
        v = self.f.get(name, default)
        if isinstance(v, list) and v and isinstance(v[0], str) and self.multipart:
            v = v[0] if len(v) == 1 else v
        return v

    multipart = False

    def has(self, name):
        return name in self.f and self.raw(name) not in (None, "")

    def num(self, name, default, kind=float, lo=None, hi=None):
        v = self.raw(name)
        if v in (None, ""):
            return default
        try:
            v = kind(v) if kind is float or isinstance(v, (int, float)) else kind(float(v))
            if kind is int and isinstance(v, float):
                v = int(v)
        except (TypeError, ValueError, OverflowError):
            raise BadRequest(f"{name} must be a number")
        if not np.isfinite(v):
            raise BadRequest(f"{name} must be a finite number")
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise BadRequest(f"{name} must be within [{lo}, {hi}]" if hi is not None else f"{name} must be >= {lo}")
        return v

    def text(self, name, default=None, choices=None):
        v = self.raw(name)
        if v in (None, ""):
            return default
        v = str(v).strip()
        if choices and v.lower() not in choices:
            raise BadRequest(f"{name} must be one of {', '.join(choices)}")
        return v.lower() if choices else v

    def json(self, name):
        v = self.raw(name)
        if v in (None, ""):
            return None
        if isinstance(v, str):
            try:
                return json.loads(v)
            except ValueError:
                raise BadRequest(f"{name} must be JSON")
        return v

    def texts(self, name):
        """A field that may repeat (multipart) or be a list (JSON)."""
        v = self.f.get(name)
        if v is None:
            return []
        return [str(x) for x in v] if isinstance(v, list) else [str(v)]


def spans(params, n_files, durations):
    """`segments` -> [(file index, start s, end s, extra dict)]; default: every file whole."""
    segs = params.json("segments")
    if segs is None:
        return [(i, 0.0, durations[i], {}) for i in range(n_files)]
    if not isinstance(segs, list):
        raise BadRequest("segments must be a JSON list of [start, end] or {\"start\", \"end\", ...}")
    out = []
    for k, s in enumerate(segs):
        extra = {}
        if isinstance(s, dict):
            extra = {kk: vv for kk, vv in s.items() if kk not in ("start", "end", "file")}
            fi, a, b = s.get("file", 0), s.get("start", 0.0), s.get("end")
        elif isinstance(s, (list, tuple)) and len(s) >= 2:
            fi, a, b = 0, s[0], s[1]
        else:
            raise BadRequest(f"segments[{k}] must be [start, end] or an object with start / end")
        try:
            fi = int(fi)
            a = float(a)
            b = durations[fi] if b is None else float(b)
        except (TypeError, ValueError, IndexError):
            raise BadRequest(f"segments[{k}]: bad file index or times")
        if not (0 <= fi < n_files):
            raise BadRequest(f"segments[{k}]: file index {fi} out of range")
        a, b = max(0.0, a), min(b, durations[fi])
        if not b > a:
            raise BadRequest(f"segments[{k}]: empty span ({a:.3f}-{b:.3f} s, the file is {durations[fi]:.3f} s)")
        out.append((fi, a, b, extra))
    return out


def windows(params, items):
    """With `window` (s): each span cut into windows of that length every `hop` s (default = window). Windows end
    inside the span; a span shorter than one window is one window. -> [(file, start, end, extra)]"""
    w = params.num("window", None, float, lo=0.01)
    if w is None:
        if params.has("hop"):
            raise BadRequest("hop needs window")
        return items
    hop = params.num("hop", w, float, lo=0.001)
    out = []
    for fi, a, b, extra in items:
        if b - a <= w + 1e-9:
            out.append((fi, a, b, extra))
            continue
        n = int(np.floor((b - a - w) / hop + 1e-9)) + 1
        out.extend((fi, a + k * hop, a + k * hop + w, extra) for k in range(n))
    return out


def cut(audio, a, b):
    """Samples of [a, b) s; equal-length spans (windows) always give the same number of samples (batchable)."""
    s = int(round(a * SR))
    return audio[s:s + int(round((b - a) * SR))]


# ---------------------------------------------------------------- JSON output
class Arr:
    """A float array that serializes as JSON numbers (exact float32, 9 significant digits) or base64 float32."""
    def __init__(self, a, b64=False):
        self.a, self.b64 = np.asarray(a, dtype=np.float32), b64


def dumps(obj):
    arrays = []

    def enc(o):
        if isinstance(o, Arr):
            arrays.append(o)
            return f"\x00{len(arrays) - 1}\x00"
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o))

    s = json.dumps(obj, ensure_ascii=False, default=enc)

    def sub(m):
        o = arrays[int(m.group(1))]
        if o.b64:
            return '"' + base64.b64encode(o.a.astype("<f4").tobytes()).decode() + '"'
        a = o.a
        if a.ndim == 1:
            return "[" + ",".join(np.char.mod("%.9g", a).tolist()) + "]" if a.size else "[]"
        return "[" + ",".join("[" + ",".join(np.char.mod("%.9g", r).tolist()) + "]" for r in a) + "]"
    return re.sub(r'"\\u0000(\d+)\\u0000"', sub, s)


# ---------------------------------------------------------------- engines
class GpuLock:
    """The lock every GPU model shares (MLX aligner and PyTorch MPS models), with the PyTorch MPS cache size kept
    between requests (set after loading)."""

    def __init__(self):
        self.lock, self.keep = threading.Lock(), float("inf")

    def __enter__(self):
        self.lock.acquire()

    def __exit__(self, *exc):
        self.lock.release()


class Worker:
    """One model, one thread (MLX / MPS state stays on the thread that created it).

    The GPU models share `gpu_lock`: one request computes at a time (PyTorch runs MPS work on one stream anyway and
    the aligner takes < 1 s per 400 s item), so the process peak is the largest single request, which is what
    capacities.gpu is measured on. PyTorch MPS memory is bounded by a hard allocation limit (weights +
    --mps-work-gb); a request that runs out retries once with the allocator cache emptied, then fails with 507.
    After a request the cache is emptied when it holds more than --mps-keep-gb: emptying it after every request
    would make every new input length allocate fresh buffers (100 utterances of different lengths: 4 s -> 15 s)."""

    def __init__(self, mid, load, gpu_lock=None, torch_mps=False):
        self.mid, self.load_fn, self.gpu_lock, self.torch_mps = mid, load, gpu_lock, torch_mps
        self.pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix=mid)
        self.model, self.error = None, None

    def load(self):
        t = time.time()
        try:
            self.model = self.pool.submit(self.load_fn).result()
            log.info("loaded %s in %.1f s", self.mid, time.time() - t)
        except Exception as e:
            self.error = e
            log.exception("loading %s failed", self.mid)

    def run(self, fn, *a):
        if self.model is None:
            raise BadRequest(f"model {self.mid} is not available: {self.error or 'loading'}", 503)
        return self.pool.submit(self._call, fn, *a).result()

    def _call(self, fn, *a):
        if self.gpu_lock is None:
            return fn(self.model, *a)
        with self.gpu_lock:
            if not self.torch_mps:
                return fn(self.model, *a)
            import torch
            try:
                try:
                    return fn(self.model, *a)
                except RuntimeError as e:
                    if "out of memory" not in str(e):
                        raise
                    torch.mps.empty_cache()
                try:
                    return fn(self.model, *a)
                except RuntimeError as e:
                    if "out of memory" not in str(e):
                        raise
                    raise BadRequest("this request needs more GPU memory than the service's limit (--mps-work-gb): "
                                     "send shorter pieces / windows or a smaller batch_size", 507)
            finally:
                if torch.mps.driver_allocated_memory() > self.gpu_lock.keep:
                    torch.mps.empty_cache()


MLX_MODELS = {"qwen3-forcedaligner-0.6b", "qwen3-forcedaligner-ultra"}
# silero-vad: tiny recurrent model, per-frame calls, faster on the CPU. squim: on MPS every new input length keeps
# ~0.35 GiB of non-tensor allocations (graph caches; 33 utterances of different lengths filled the 7 GiB work limit
# and every later request failed with 507), so it runs on the CPU.
CPU_ONLY = {"silero-vad", "squim"}


def loaders(models_dir, devices):
    """devices: model id -> torch device of that PyTorch model ("mps" | "cpu")."""
    M = Path(models_dir)

    def aligner():
        from aligner import Aligner
        return Aligner(M / "qwen3-forcedaligner-0.6b-q8")

    def fire(kind, sub):
        def f():
            from firered import FireRed
            return FireRed(M / "firered-vad" / sub, kind, devices[f"firered-{kind}"])
        return f

    def spk(path, kind, mid):
        def f():
            from speaker import SpeakerEmbedder
            return SpeakerEmbedder(M / path, kind, devices[mid])
        return f

    def ced():
        from tagging import Tagger
        return Tagger(M / "ced-base", devices["ced-base"])

    def diar():
        from diarization import Diarizer
        return Diarizer(M / "nemotron-3-diarization", devices["nemotron-3-diarization"])

    def aes():
        from quality import Aesthetics
        return Aesthetics(M / "audiobox-aesthetics", devices["audiobox-aesthetics"])

    def utmos():
        from quality import UTMOS
        return UTMOS(M / "utmosv2", M / "wav2vec2-base", devices["utmosv2"])

    def ultra():
        from aligner import UltraAligner
        return UltraAligner(M / "qwen3-forcedaligner-ultra-q8")

    def silero():
        from silero import Silero
        return Silero()

    def squim():
        from quality import Squim
        return Squim(M / "squim", devices["squim"])

    def brouhaha():
        from brouhaha import Brouhaha
        return Brouhaha(M / "brouhaha", devices["brouhaha"])

    def tts():
        from tts_suitability import TTSSuitability
        return TTSSuitability(M / "tts-suitability-classifier", devices["tts-suitability"])

    return {"brouhaha": brouhaha, "qwen3-forcedaligner-ultra": ultra, "silero-vad": silero, "squim": squim, "tts-suitability": tts,
            "audiobox-aesthetics": aes, "utmosv2": utmos, "nemotron-3-diarization": diar, "qwen3-forcedaligner-0.6b": aligner, "firered-vad": fire("vad", "VAD"),
            "firered-aed": fire("aed", "AED"),
            "redimnet2-plus": spk("redimnet2-plus/pytorch_model_fsdp.bin", "plus", "redimnet2-plus"),
            "redimnet2-b6-cnc": spk("redimnet2-b6-cnc/b6-vb2+vox2+cnc2_v0-lm.pt", "release", "redimnet2-b6-cnc"),
            "ced-base": ced}


# ---------------------------------------------------------------- tasks (run on the model's thread)
def task_alignments(m, audios, params, b64):
    langs = params.texts("language")
    texts = params.texts("text")
    items = spans(params, len(audios), [len(a) / SR for a in audios])
    if params.json("segments") is None:
        if len(texts) != len(audios):
            raise BadRequest(f"give one text per file ({len(audios)} file(s), {len(texts)} text(s)), or segments "
                             "with a text each")
        items = [(i, a, b, {"text": texts[i]}) for i, a, b, _ in items]
    out = []
    for k, (fi, a, b, extra) in enumerate(items):
        text = extra.get("text")
        if text is None:
            raise BadRequest(f"segments[{k}] has no text")
        lang = extra.get("language") or (langs[fi] if len(langs) == len(audios) and len(langs) > 1 else
                                         (langs[0] if langs else None))
        try:
            lang = m.language(lang)
            if hasattr(m, "head"):   # Ultra: Local Head refinement on by default (refine=false: the coarse result)
                r = m.align_one(cut(audios[fi], a, b), str(text), lang,
                                refine=params.text("refine", "true", ("true", "false")) == "true")
            else:
                r = m.align_one(cut(audios[fi], a, b), str(text), lang)
        except ValueError as e:
            raise BadRequest(f"item {k}: {e}")
        units = [{"text": u["text"], "start": round(u["start"] + a, 3), "end": round(u["end"] + a, 3)}
                 for u in r["units"]]
        raw = [round(t + a, 3) for t in r["raw"]]
        item = {"file": fi, "start": round(a, 3), "end": round(b, 3), "language": lang, "text": text,
                "units": units, "raw_boundaries": raw, "confidence": Arr(r["confidence"], b64)}
        if "coarse" in r:
            item["coarse_units"] = [{"text": u["text"], "start": round(u["start"] + a, 3), "end": round(u["end"] + a, 3)}
                                    for u in r["coarse"]]
            item["refinement_ms"] = Arr(r["offsets"], b64)
        out.append(item)
    return {"object": "audio.alignment", "step": m.step_ms / 1000.0, "items": out}


def _detect(endpoint):
    def task(m, audios, params, b64):
        keys = m.defaults
        p = {}
        for k, v in keys.items():
            kind = int if isinstance(v, int) else float
            lo, hi = (0.0, 1.0) if k.endswith("threshold") else (0 if kind is int else None, None)
            if k == "chunk_max_frame":
                lo = 1
            p[k] = params.num(k, v, kind, lo=lo, hi=hi)
        if p.get("min_speech_frame", p.get("min_event_frame", 1)) <= 0:
            raise BadRequest("min_speech_frame / min_event_frame must be positive")
        want = params.text("probabilities", "float", ("float", "none"))
        if hasattr(m, "detect_many"):   # Silero VAD: its own parameters, all files in one batch
            p = {}
            for k, v in m.defaults.items():
                if k == "use_max_poss_sil_at_max_speech":
                    p[k] = params.text(k, "true" if v else "false", ("true", "false")) == "true"
                elif k == "neg_threshold":
                    p[k] = params.num(k, None, float, lo=0.0, hi=1.0)
                elif k.endswith("threshold"):
                    p[k] = params.num(k, v, float, lo=0.0, hi=1.0)
                else:
                    p[k] = params.num(k, v, float, lo=0.0)
            res = m.detect_many(audios, p)
            for fi, r in enumerate(res):
                r["file"] = fi
                if want == "none":
                    r.pop("probabilities")
                else:
                    r["probabilities"] = Arr(r["probabilities"], b64)
            return {"object": f"audio.{endpoint}", **m.frame, "parameters": p, "files": res}
        res = []
        for fi, x in enumerate(audios):
            r = m.detect(x, p)
            for e in r["events"].values():
                if want == "none":
                    e.pop("probabilities")
                else:
                    e["probabilities"] = Arr(e["probabilities"], b64)
            r["file"] = fi
            if endpoint == "vad":
                sp = r.pop("events")["speech"]
                r.update(sp)
            res.append(r)
        from firered import FRAME
        return {"object": f"audio.{endpoint}", **FRAME, "parameters": p, "files": res}
    return task


def task_speaker(m, audios, params, b64):
    items = windows(params, spans(params, len(audios), [len(a) / SR for a in audios]))
    bs = params.num("batch_size", 16, int, lo=1)
    try:
        emb, norm = m.embed([cut(audios[fi], a, b) for fi, a, b, _ in items], bs)
    except ValueError as e:
        raise BadRequest(str(e))
    meta = [{"file": fi, "start": round(a, 3), "end": round(b, 3), **extra} for fi, a, b, extra in items]
    return {"object": "audio.speaker_embeddings", "dimensions": int(emb.shape[1]), "normalized": True,
            "items": meta, "embeddings": Arr(emb, b64), "norms": Arr(norm, b64)}


def task_tags(m, audios, params, b64):
    items = windows(params, spans(params, len(audios), [len(a) / SR for a in audios]))
    bs = params.num("batch_size", 32, int, lo=1)
    top = params.num("top_k", 0, int, lo=0)
    try:
        probs = m.tag([cut(audios[fi], a, b) for fi, a, b, _ in items], bs)
    except ValueError as e:
        raise BadRequest(str(e))
    meta = [{"file": fi, "start": round(a, 3), "end": round(b, 3), **extra} for fi, a, b, extra in items]
    if top:
        for r, p in zip(meta, probs):
            idx = np.argsort(-p)[:top]
            r["top"] = [{"label": m.labels[i], "index": int(i), "probability": float(p[i])} for i in idx]
    return {"object": "audio.tags", "labels": m.labels, "items": meta, "probabilities": Arr(probs, b64)}


def task_quality(m, audios, params, b64):
    items = windows(params, spans(params, len(audios), [len(a) / SR for a in audios]))
    kind = type(m).__name__
    if kind == "UTMOS":
        mos = m.score([cut(audios[fi], a, b) for fi, a, b, _ in items], seed=params.num("seed", 0, int),
                      num_repetitions=params.num("num_repetitions", 1, int, lo=1),
                      domain=params.text("domain", "sarulab"),
                      remove_silent_section=params.text("remove_silent_section", "true", ("true", "false")) == "true")
        return {"object": "audio.quality", "axes": ["MOS"], "items": [
            {"file": fi, "start": round(a, 3), "end": round(b, 3), **extra, "scores": {"MOS": v}}
            for (fi, a, b, extra), v in zip(items, mos)]}
    bs = params.num("batch_size", 16, int, lo=1)
    if kind == "Squim":            # reference_file = index of an uploaded file used as the NMR
        rf = params.num("reference_file", None, int, lo=0)
        ref = None
        if rf is not None:
            if rf >= len(audios):
                raise BadRequest(f"reference_file {rf} out of range ({len(audios)} file(s))")
            ref = audios[rf]
            if params.json("segments") is None:
                items = [it for it in items if it[0] != rf]
        from quality import SQUIM_CHUNK_SECONDS
        cs = params.num("chunk_seconds", SQUIM_CHUNK_SECONDS, float, lo=0.0)
        res = m.score([cut(audios[fi], a, b) for fi, a, b, _ in items], ref, bs, cs)
        return {"object": "audio.quality", "axes": list(m.AXES), "chunk_seconds": cs,
                "reference": "file %d" % rf if rf is not None else "default (torchaudio tutorial NMR)",
                "items": [{"file": fi, "start": round(a, 3), "end": round(b, 3), **extra, **r}
                          for (fi, a, b, extra), r in zip(items, res)]}
    if kind == "Brouhaha":
        return _brouhaha(m, audios, items, params, b64)
    if kind == "TTSSuitability":
        res = m.score([cut(audios[fi], a, b) for fi, a, b, _ in items], bs)
        return {"object": "audio.quality", "axes": ["p_tts", "p_not_tts"], "chunk_seconds": 10.0,
                "items": [{"file": fi, "start": round(a, 3), "end": round(b, 3), **extra, **r}
                          for (fi, a, b, extra), r in zip(items, res)]}
    res = m.score([cut(audios[fi], a, b) for fi, a, b, _ in items], bs)
    out = []
    for (fi, a, b, extra), r in zip(items, res):
        out.append({"file": fi, "start": round(a, 3), "end": round(b, 3), **extra, "scores": r["scores"],
                    "windows": {k: Arr(v, b64) for k, v in r["windows"].items()}})
    return {"object": "audio.quality", "axes": m.axes, "window_seconds": 10.0, "items": out}


def _brouhaha(m, audios, items, params, b64):
    """Each span (default: each file) is one input, as the official code treats a file: frames + span summary
    (+ an optional `grid` of `grid` seconds for long tracks)."""
    step = params.num("step", 0.6, float, lo=0.1, hi=6.0)
    onset = params.num("onset", m.cfg["vad_onset"], float, lo=0.0, hi=1.0)
    g = params.num("grid", None, float, lo=0.1)
    want = params.text("frames", "float", ("float", "none"))
    bs = min(params.num("batch_size", 32, int, lo=1), 64)   # 128 x 6 s chunks exceeded the MPS work limit (507)
    pieces = [cut(audios[fi], a, b) for fi, a, b, _ in items]
    if any(len(p) < 1 for p in pieces):
        raise BadRequest("an empty span")
    frs = m.frames_many(pieces, step, bs)
    out = []
    for (fi, a, b, extra), fr in zip(items, frs):
        r = {"file": fi, "start": round(a, 3), "end": round(b, 3), **extra, "scores": m.summarize(fr, onset)}
        if want == "float":
            r["frames"] = {k: Arr(fr[:, i], b64) for i, k in enumerate(m.AXES)}
        if g is not None:
            r["grid"] = {k: Arr(v, b64) for k, v in m.grid(fr, g, onset).items()}
        out.append(r)
    return {"object": "audio.quality", "axes": ["C50", "SNR", "speech_ratio"],
            "frame": {"step": m.frame_step, "duration": m.frame_duration, "rate": SR / 270},
            "parameters": {"step": step, "onset": onset, "grid": g}, "units": {"C50": "dB", "SNR": "dB"},
            "items": out}


def task_diarizations(m, audios, params, b64):
    thr = params.num("threshold", 0.5, float, lo=0.0, hi=1.0)
    want = params.text("probabilities", "float", ("float", "none"))
    res = []
    for fi, x in enumerate(audios):
        r = m.diarize(x, thr)
        r["file"] = fi
        r["frames"] = int(r["probabilities"].shape[0])
        if want == "none":
            r.pop("probabilities")
        else:
            r["probabilities"] = Arr(r["probabilities"], b64)
        res.append(r)
    return {"object": "audio.diarization", "frame_shift": m.frame_shift, "max_speakers": m.speakers,
            "threshold": thr, "files": res}


TASKS = {"quality": task_quality, "diarizations": task_diarizations, "alignments": task_alignments, "vad": _detect("vad"), "events": _detect("events"),
         "speaker-embeddings": task_speaker, "tags": task_tags}


# ---------------------------------------------------------------- HTTP
class Server(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        # HTTPServer.server_bind calls socket.getfqdn(), which can block ~35 s on this Mac; the name is unused.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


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


class Handler(BaseHTTPRequestHandler):
    server_version = "local-audio-analysis"
    protocol_version = "HTTP/1.1"

    def _send(self, status, ctype, body):
        if not isinstance(body, (bytes, str)):
            body = json.dumps(body, ensure_ascii=False)
        if isinstance(body, str):
            body = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _chunk(self, data):
        if data:
            self.wfile.write(b"%x\r\n" % len(data))
            self.wfile.write(data)
            self.wfile.write(b"\r\n")

    def _error(self, status, message, kind="invalid_request_error"):
        err = {"error": {"message": message, "type": kind}}
        ka = getattr(self, "_ka", None)
        if ka is not None:
            ka.finish()
        if ka is not None and ka.started:
            self._chunk(json.dumps(err).encode())
            self.wfile.write(b"0\r\n\r\n")
            return
        self._send(status, "application/json", err)

    def do_GET(self):
        s = self.server
        if self.path == "/health":
            ok = s.ready and all(w.model is not None for w in s.workers.values())
            return self._send(200 if ok else 503, "application/json",
                              {"status": "ok" if ok else ("error" if s.ready else "loading"),
                               "models": {k: ("ok" if w.model is not None else str(w.error or "loading"))
                                          for k, w in s.workers.items()}})
        if self.path == "/v1/models":
            return self._send(200, "application/json", {"object": "list", "data": [
                {"id": k, "object": "model", "owned_by": "local", "endpoint": f"/v1/audio/{MODELS[k][0]}",
                 "description": MODELS[k][1]} for k in s.workers]})
        self._error(404, f"unknown path {self.path}")

    def _body_chunks(self):
        chunked = "chunked" in (self.headers.get("Transfer-Encoding") or "").lower()
        length = int(self.headers.get("Content-Length") or 0)
        if not chunked and length > shutil.disk_usage(self.server.tmp_dir).free - self.server.disk_reserve:
            raise BadRequest(f"not enough temporary disk space for a {length >> 20} MB upload", 507)

        def take(n):
            while n > 0:
                buf = self.rfile.read(min(n, COPY))
                if not buf:
                    raise BadRequest("request body ended early")
                n -= len(buf)
                yield buf
        if not chunked:
            yield from take(length)
            return
        while True:
            n = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
            if n == 0:
                while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                    pass
                return
            yield from take(n)
            self.rfile.readline()

    def do_POST(self):
        self._ka = None
        path = self.path.split("?")[0].rstrip("/")
        endpoint = path[len("/v1/audio/"):] if path.startswith("/v1/audio/") else None
        if endpoint not in ENDPOINTS:
            self.close_connection = True
            return self._error(404, f"unknown path {self.path}; endpoints: " +
                               ", ".join("/v1/audio/" + e for e in ENDPOINTS))
        t0 = time.time()
        try:
            with tempfile.TemporaryDirectory(prefix="audio-analysis-", dir=self.server.tmp_dir) as d:
                ctype = self.headers.get("Content-Type", "")
                try:
                    if ctype.startswith("multipart/form-data"):
                        fields, files = parse_multipart(self._body_chunks(), ctype, d)
                        params = Params(fields)
                        params.multipart = True
                    elif ctype.startswith("application/json"):
                        try:
                            fields = json.loads(b"".join(self._body_chunks()) or b"{}")
                        except ValueError:
                            raise BadRequest("the body is not valid JSON")
                        if not isinstance(fields, dict):
                            raise BadRequest("the JSON body must be an object")
                        a = fields.pop("audio", fields.pop("file", None))
                        a = a if isinstance(a, list) else ([] if a is None else [a])
                        files = [audio_from_json(v, d, i) for i, v in enumerate(a)]
                        params = Params(fields)
                    else:
                        raise BadRequest("send multipart/form-data (file=@audio.wav) or application/json "
                                         "({\"audio\": base64})")
                except BadRequest:
                    self.close_connection = True
                    raise
                if not files:
                    raise BadRequest("no audio: give file (multipart) or audio (JSON)")
                mid = params.text("model") or ENDPOINTS[endpoint][0]
                if mid not in MODELS:
                    raise BadRequest(f"unknown model {mid!r}; models: {', '.join(MODELS)}", 404)
                if MODELS[mid][0] != endpoint:
                    raise BadRequest(f"model {mid} serves /v1/audio/{MODELS[mid][0]}, not /v1/audio/{endpoint}")
                if mid not in self.server.workers:
                    raise BadRequest(f"model {mid} is not loaded on this server", 404)
                b64 = params.text("encoding", "float", ("float", "base64")) == "base64"
                self._ka = Keepalive(self)
                self._ka.start()
                audios = [decode(f) for f in files]
                for f in files:
                    os.unlink(f)
                if any(len(a) == 0 for a in audios):
                    raise BadRequest("a file has no audio samples")
                t1 = time.time()
                res = self.server.workers[mid].run(TASKS[endpoint], audios, params, b64)
                t2 = time.time()
                res = {"object": res.pop("object"), "model": mid,
                       "durations": [round(len(a) / SR, 3) for a in audios], "sample_rate": SR,
                       "encoding": "base64-float32" if b64 else "float", **res,
                       "timings": {"decode": round(t1 - t0, 3), "model": round(t2 - t1, 3)}}
                body = dumps(res).encode()
            log.info("%s %s: %.1f s audio in %.2f s (decode %.2f)", endpoint, mid,
                     sum(len(a) for a in audios) / SR, time.time() - t0, t1 - t0)
            ka = self._ka
            ka.finish()
            if ka.started:
                self._chunk(body)
                self.wfile.write(b"0\r\n\r\n")
            else:
                self._send(200, "application/json", body)
        except BadRequest as e:
            self._error(e.status, str(e))
        except Exception as e:
            log.exception("%s failed", endpoint)
            self._error(500, f"{endpoint} failed: {e}", "server_error")
        finally:
            if self._ka is not None:
                self._ka.finish()

    def log_message(self, fmt, *args):
        log.info("%s %s", self.address_string(), fmt % args)


def main():
    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--models-dir", default=os.environ.get("LLM_MODELS", str(root.parent / "models")))
    ap.add_argument("--models", default=",".join(MODELS), help="comma-separated model ids to load")
    ap.add_argument("--device", default="mps", help="torch device for the PyTorch models (mps | cpu)")
    ap.add_argument("--cpu-models", default="", help="comma-separated PyTorch model ids that run on the CPU instead")
    ap.add_argument("--mps-work-gb", type=float, default=7.0,
                    help="MPS memory for computation on top of the PyTorch weights (hard limit; requests needing more fail)")
    ap.add_argument("--mps-keep-gb", type=float, default=2.0,
                    help="MPS allocator cache kept between requests on top of the weights (more is emptied)")
    ap.add_argument("--tmp-dir", default=tempfile.gettempdir())
    ap.add_argument("--disk-reserve-gb", type=float, default=20)
    ap.add_argument("--cache-limit-mb", type=int, default=1024, help="MLX allocator cache limit")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    logging.basicConfig(level=logging.INFO, format="[audio-analysis] %(message)s")
    want = [m.strip() for m in a.models.split(",") if m.strip()]
    for m in want:
        if m not in MODELS:
            ap.error(f"unknown model {m}")
    server = Server((a.host, a.port), Handler)   # bind first so llama-swap sees the port while loading
    server.tmp_dir, server.disk_reserve = a.tmp_dir, int(a.disk_reserve_gb * (1 << 30))
    cpu = {m.strip() for m in a.cpu_models.split(",") if m.strip()}
    for m in cpu:
        if m not in MODELS or m in MLX_MODELS:
            ap.error(f"--cpu-models: {m} is not a PyTorch model of this server")
    devices = {m: ("cpu" if m in cpu or m in CPU_ONLY else a.device) for m in MODELS if m not in MLX_MODELS}
    L = loaders(a.models_dir, devices)
    gpu_lock = GpuLock()
    server.workers = {m: Worker(m, L[m], gpu_lock if m in MLX_MODELS or devices[m] == "mps" else None,
                                torch_mps=devices.get(m) == "mps") for m in want}
    server.ready = False

    def load_all():
        import mlx.core as mx
        mx.set_cache_limit(a.cache_limit_mb << 20)
        for w in server.workers.values():
            w.load()
        if any(w.torch_mps for w in server.workers.values()):
            import torch
            weights = torch.mps.driver_allocated_memory()
            limit = weights + int(a.mps_work_gb * (1 << 30))
            torch.mps.set_per_process_memory_fraction(min(1.0, limit / torch.mps.recommended_max_memory()))
            gpu_lock.keep = weights + int(a.mps_keep_gb * (1 << 30))
            log.info("MPS: weights %.2f GiB, limit %.2f GiB, cache kept up to %.2f GiB", weights / 2**30,
                     limit / 2**30, gpu_lock.keep / 2**30)
        server.ready = True
    threading.Thread(target=load_all, daemon=True).start()
    log.info("listening on http://%s:%d (%s)", a.host, a.port, ", ".join(want))
    server.serve_forever()


if __name__ == "__main__":
    main()

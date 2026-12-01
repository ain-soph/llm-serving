"""Client for the OpenAI-style /v1/audio/transcriptions endpoints (language=ja, response_format=srt).

The ASR source is always a 16 kHz mono s16 FLAC made with ffmpeg, so every model sees the same input and the
timelines share one origin. qwen3-asr refuses a whole request (HTTP 500, "token budget") when any ~30 s chunk
exhausts its decoder budget; then the audio is cut client side at the quietest 100 ms near every 30 s mark and sent
piece by piece (a failing piece is halved at its quietest point down to 8 s; what still fails is reported as lost)."""
from __future__ import annotations

import io
import subprocess
import time
import urllib.error
import urllib.request
import uuid
import wave

from .llm import Unavailable
from .textproc import parse_srt, write_srt

SR = 16000


class HTTPFail(Exception):
    def __init__(self, code, body):
        super().__init__(f"HTTP {code}: {body[:300]}")
        self.code, self.body = code, body


def to_flac16k(src, dst):
    r = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", str(SR),
                        "-sample_fmt", "s16", "-c:a", "flac", "-f", "flac", "-y", dst], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg could not decode the audio (rc {r.returncode}): {' '.join(r.stderr.split())[:300]}")


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return None


def post(base_url, model, audio_bytes, fname, api_key=None, timeout=3600):
    b = uuid.uuid4().hex
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
             for k, v in (("model", model), ("language", "ja"), ("response_format", "srt"))]
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{fname}"\r\n'
                 f'Content-Type: application/octet-stream\r\n\r\n'.encode() + audio_bytes + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    hdr = {"Content-Type": f"multipart/form-data; boundary={b}"}
    if api_key:
        hdr["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/audio/transcriptions", data=b"".join(parts), headers=hdr)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        body = " ".join(e.read().decode(errors="replace").split())
        if e.code == 503 and "paused" in body:
            raise Unavailable(f"HTTP 503: {body[:200]}")
        raise HTTPFail(e.code, body)


def _pcm(path):
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype="<i2")


def _wav(x):
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(x.tobytes())
    return bio.getvalue()


def _quiet(x, lo, hi):
    import numpy as np
    win = SR // 10
    seg = x[lo:hi].astype(np.float32)
    if len(seg) <= win:
        return (lo + hi) // 2
    e = np.convolve(seg * seg, np.ones(win, np.float32), "valid")
    return lo + int(np.argmin(e)) + win // 2


def chunked(base_url, model, path, api_key=None):
    x = _pcm(path)
    cues, lost = [], []

    def run(a, b):
        if (b - a) / SR < 0.1:
            return
        try:
            s = post(base_url, model, _wav(x[a:b]), "piece.wav", api_key)
            cues.extend((st + a / SR, en + a / SR, t) for st, en, t in parse_srt(s))
        except HTTPFail as e:
            if e.code in (502, 503, 504):
                raise Unavailable(str(e))
            if (b - a) / SR > 8.0 and "budget" in e.body:
                mid = _quiet(x, a + (b - a) // 4, b - (b - a) // 4)
                run(a, mid)
                run(mid, b)
            else:
                lost.append((a / SR, b / SR))
    n, start, step, srch = len(x), 0, 30 * SR, 2 * SR
    while n - start > step + srch:
        cut = _quiet(x, start + step - srch, min(n, start + step + srch))
        run(start, cut)
        start = cut
    run(start, n)
    cues.sort()
    return write_srt(cues), lost


def transcribe(base_url, model, flac_path, api_key=None, attempts=3, log=print):
    """Returns (srt text with empty cues removed, note)."""
    err, down = None, False
    for att in range(1, attempts + 1):
        try:
            try:
                with open(flac_path, "rb") as f:
                    srt = post(base_url, model, f.read(), "a.flac", api_key)
                note = ""
            except HTTPFail as e:
                if "budget" not in e.body:
                    raise
                srt, lost = chunked(base_url, model, flac_path, api_key)
                note = f"chunked; lost {sum(b - a for a, b in lost):.1f} s" if lost else "chunked"
            return write_srt(parse_srt(srt)), note
        except Unavailable:
            raise
        except HTTPFail as e:
            if e.code in (401, 403):   # wrong or missing API key: retrying cannot help and the task is not at fault
                raise Unavailable(f"asr {model}: HTTP {e.code} {e.body[:200]}")
            err, down = e, e.code in (502, 503, 504)
            log(f"asr {model} attempt {att}/{attempts}: {' '.join(repr(e).split())[:300]}")
            time.sleep(min(300, 20 * att * att))
        except Exception as e:     # model swap, gateway restart, timeouts
            err = e
            down = isinstance(e, OSError) or (isinstance(e, HTTPFail) and e.code in (502, 503, 504))
            log(f"asr {model} attempt {att}/{attempts}: {' '.join(repr(e).split())[:300]}")
            time.sleep(min(300, 20 * att * att))
    if down:
        raise Unavailable(f"asr {model}: {err}")
    raise RuntimeError(f"asr {model} failed: {err}")

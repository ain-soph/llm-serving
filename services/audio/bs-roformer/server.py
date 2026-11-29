"""Vocal separation HTTP server (BS-RoFormer, MLX port in bs_roformer_mlx.py), started by llama-swap.

  POST /v1/audio/separations   multipart/form-data
      file           audio or video in any format ffmpeg reads (required)
      model          optional; must be this server's model id when given
      stems          both (default) | vocals | instrumental
      output_format  flac (default) | wav | mp3      (alias: format)
      response_format  "json" forces the JSON form for a single stem as well
      bitrate        mp3 only: kbit/s, 64-320 (default 320)
    One stem  -> the audio file itself (Content-Type audio/flac | audio/wav | audio/mpeg).
    both      -> JSON {"object": "audio.separation", "model", "sample_rate", "channels", "duration",
                       "processing_seconds", "stems": {"vocals": {"format", "content_type", "data" (base64)},
                                                       "instrumental": {...}}}
    Output: 44.1 kHz, the input's channel count (mono stays mono, more than 2 channels are downmixed to stereo);
    flac / wav 16-bit, mp3 CBR (320 kbit/s unless `bitrate`). instrumental = mixture - vocals (the model predicts
    vocals; MVSEP scores the instrumental the same way).
  GET /health, GET /v1/models

The gateway routes /v1/audio/separations to this llama-swap model (/upstream/<id>/...); llama-swap itself has no route
for that path. One separation runs at a time (the GPU is the bottleneck); others wait in order.
"""
import argparse
import base64
import io
import json
import logging
import os
import re
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlx.core as mx  # noqa: E402
from bs_roformer_mlx import BSRoFormer, separate  # noqa: E402

log = logging.getLogger("separation")
SR = 44100
FORMATS = {"flac": "audio/flac", "wav": "audio/wav", "mp3": "audio/mpeg"}
STEMS = ("both", "vocals", "instrumental")
BLOCK = 1 << 20   # samples per block when converting / encoding (keeps temporary copies small for long tracks)


class BadRequest(Exception):
    def __init__(self, msg, status=400):
        super().__init__(msg)
        self.status = status


def _run(cmd):
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
    if p.returncode != 0:
        raise BadRequest("could not decode the audio file: " + p.stderr.decode(errors="replace")[-300:])
    return p.stdout


def decode(raw):
    """Any input -> (float32 [channels<=2, T] at 44.1 kHz, writable, possibly a transposed view; channel count 1 or 2).
    44.1 kHz files libsndfile reads (WAV, FLAC, MP3, OGG, ...) are read directly; everything else (other rates, AAC/M4A,
    video) goes through ffmpeg via temporary files (a pipe cannot seek: MP4 with the index at the end, and a piped
    WAV header has no length)."""
    try:
        info = sf.info(io.BytesIO(raw))
        if info.samplerate == SR and info.channels <= 2:
            x, _ = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            return x.T, x.shape[1]
    except Exception:
        pass
    ff = os.environ.get("FFMPEG", "ffmpeg")
    with tempfile.TemporaryDirectory(prefix="separation-") as d:
        src, dst = os.path.join(d, "in"), os.path.join(d, "out.f32")
        with open(src, "wb") as f:
            f.write(raw)
        probe = _run([ff.replace("ffmpeg", "ffprobe") if ff.endswith("ffmpeg") else "ffprobe", "-v", "error",
                      "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0", src])
        try:
            ch = 1 if int(probe.split()[0]) == 1 else 2   # more than 2 channels are downmixed to stereo
        except (ValueError, IndexError):
            raise BadRequest("the file has no audio stream")
        _run([ff, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", src, "-vn", "-ar", str(SR), "-ac", str(ch),
              "-f", "f32le", "-y", dst])
        x = np.fromfile(dst, "<f4")
    return x.reshape(-1, ch).T, ch


def encode(y, fmt, bitrate=320):
    """float32 [channels, T] -> bytes in fmt, converted block by block (16-bit, clipped to [-1, 1])."""
    ch, T = y.shape
    if fmt == "mp3":
        pcm = np.empty((T, ch), "<i2")
        for i in range(0, T, BLOCK):
            pcm[i:i + BLOCK] = (np.clip(y[:, i:i + BLOCK], -1.0, 1.0).T * 32767.0).round()
        p = subprocess.run([os.environ.get("FFMPEG", "ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error",
                            "-f", "s16le", "-ar", str(SR), "-ac", str(ch), "-i", "pipe:0",
                            "-c:a", "libmp3lame", "-b:a", f"{bitrate}k", "-f", "mp3", "pipe:1"],
                           input=memoryview(pcm).cast("B"), capture_output=True)
        if p.returncode != 0:
            raise RuntimeError("mp3 encoding failed: " + p.stderr.decode(errors="replace")[-300:])
        return p.stdout
    buf = io.BytesIO()
    with sf.SoundFile(buf, "w", SR, ch, subtype="PCM_16", format=fmt.upper()) as f:
        for i in range(0, T, BLOCK):
            f.write(np.clip(y[:, i:i + BLOCK], -1.0, 1.0).T)
    return buf.getvalue()


def parse_multipart(body, ctype):
    """multipart/form-data body -> ({field: str}, file bytes or None). One copy of the file part, nothing else."""
    m = re.search(r'boundary="?([^";]+)"?', ctype)
    if not m:
        raise BadRequest("multipart/form-data without a boundary")
    delim = b"--" + m.group(1).encode()
    fields, raw = {}, None
    pos = body.find(delim)
    while pos >= 0:
        start = pos + len(delim)
        if body[start:start + 2] == b"--":
            break
        hend = body.find(b"\r\n\r\n", start)
        nxt = body.find(b"\r\n" + delim, hend + 4)
        if hend < 0 or nxt < 0:
            raise BadRequest("malformed multipart body")
        head = body[start:hend].decode("latin-1")
        name = re.search(r'\bname="([^"]*)"', head)
        if name and name.group(1) == "file":
            raw = body[hend + 4:nxt]
        elif name:
            fields[name.group(1)] = body[hend + 4:nxt].decode(errors="replace").strip()
        pos = nxt + 2
    return fields, raw


class Engine:
    def __init__(self, a):
        self.a = a
        self.ready = False
        self.lock = threading.Lock()
        mx.set_memory_limit(int(a.memory_limit_gb * 2**30))
        mx.set_cache_limit(int(a.cache_limit_mb * 2**20))
        t = time.time()
        self.model = BSRoFormer.load(a.model, getattr(mx, a.dtype), getattr(mx, a.head_dtype))
        self.load_s = time.time() - t
        self.ready = True
        log.info("loaded %s in %.2f s (trunk %s, bands %s, batch %d)", a.model, self.load_s, a.dtype, a.head_dtype,
                 a.batch)

    def run(self, mix):
        with self.lock:
            try:
                return separate(self.model, mix, batch_size=self.a.batch)
            finally:
                mx.clear_cache()


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        # HTTPServer.server_bind calls socket.getfqdn(), which can block ~35 s on this Mac; the name is unused.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class Handler(BaseHTTPRequestHandler):
    server_version = "local-separation-server"
    protocol_version = "HTTP/1.1"

    def _send(self, status, ctype, body, headers=None):
        if not isinstance(body, (bytes, str)):
            body = json.dumps(body, ensure_ascii=False)
        if isinstance(body, str):
            body = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, message, kind="invalid_request_error"):
        self._send(status, "application/json", {"error": {"message": message, "type": kind}})

    def do_GET(self):
        eng = self.server.engine
        if self.path == "/health":
            self._send(200 if eng.ready else 503, "application/json", {"status": "ok" if eng.ready else "loading"})
        elif self.path == "/v1/models":
            self._send(200, "application/json", {"object": "list", "data": [
                {"id": self.server.model_id, "object": "model", "owned_by": "local"}]})
        else:
            self._error(404, f"unknown path {self.path}")

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > self.server.max_bytes:
            self.close_connection = True
            return self._error(413, f"file larger than {self.server.max_bytes >> 20} MB")
        body = self.rfile.read(length)
        if self.path.split("?")[0].rstrip("/") != "/v1/audio/separations":
            return self._error(404, f"unknown path {self.path}")
        try:
            ctype = self.headers.get("Content-Type", "")
            if not ctype.startswith("multipart/form-data"):
                raise BadRequest("separations require multipart/form-data (file=@song.mp3)")
            fields, raw = parse_multipart(body, ctype)
            del body
            box = [raw]   # handed over in a list so that _separations can drop the last reference after decoding
            del raw
            self._separations(fields, box)
        except BadRequest as e:
            self._error(e.status, str(e))
        except Exception as e:
            log.exception("separation failed")
            self._error(500, f"separation failed: {e}", "server_error")

    def _separations(self, fields, box):
        raw = box.pop()
        if not raw:
            raise BadRequest("file is required")
        model = fields.get("model") or self.server.model_id
        if model != self.server.model_id:
            raise BadRequest(f"unknown model {model!r}; this server runs {self.server.model_id}", 404)
        stems = (fields.get("stems") or "both").lower()
        if stems not in STEMS:
            raise BadRequest(f"stems must be one of {', '.join(STEMS)}")
        fmt = (fields.get("output_format") or fields.get("format") or "flac").lower()
        if fmt not in FORMATS:
            raise BadRequest(f"output_format must be one of {', '.join(FORMATS)}")
        try:
            bitrate = int((fields.get("bitrate") or "320").lower().rstrip("k"))
        except ValueError:
            raise BadRequest("bitrate must be a number of kbit/s")
        if not 64 <= bitrate <= 320:
            raise BadRequest("bitrate must be 64-320 (kbit/s)")
        as_json = stems == "both" or (fields.get("response_format") or "").lower() == "json"
        mix, channels = decode(raw)
        del raw
        dur = mix.shape[1] / SR
        if dur < 0.1:
            raise BadRequest("audio is too short")
        if dur > self.server.max_seconds:
            raise BadRequest(f"audio is {dur / 60:.1f} min; the limit is {self.server.max_seconds / 60:.0f} min", 413)
        t = time.time()
        voc = self.server.engine.run(mix if channels == 2 else np.repeat(mix, 2, axis=0))
        proc = time.time() - t
        if channels == 1:
            voc = voc.mean(axis=0, keepdims=True)
        log.info("separated %.1f s (%d ch) in %.2f s (%.1fx real time) -> %s %s", dur, channels, proc, dur / proc,
                 stems, fmt)

        def stem(name):   # encoded bytes; the instrumental (mixture - vocals) overwrites the decoded mixture in place
            nonlocal voc
            if name == "vocals":
                return encode(voc, fmt, bitrate)
            np.subtract(mix, voc, out=mix)
            voc = None
            return encode(mix, fmt, bitrate)

        names = ["vocals", "instrumental"] if stems == "both" else [stems]
        hdr = {"X-Audio-Duration": f"{dur:.3f}", "X-Processing-Seconds": f"{proc:.3f}"}
        if not as_json:
            hdr["Content-Disposition"] = f'attachment; filename="{names[0]}.{fmt}"'
            return self._send(200, FORMATS[fmt], stem(names[0]), hdr)
        meta = {"object": "audio.separation", "model": self.server.model_id, "sample_rate": SR, "channels": channels,
                "duration": round(dur, 3), "processing_seconds": round(proc, 3)}
        parts = [json.dumps(meta)[:-1].encode() + b', "stems": {']   # JSON assembled as bytes: no str copies of the audio
        for i, name in enumerate(names):
            parts.append(("{}{}: {{\"format\": {}, \"content_type\": {}, \"data\": \"".format(
                ", " if i else "", json.dumps(name), json.dumps(fmt), json.dumps(FORMATS[fmt]))).encode())
            parts.append(base64.b64encode(stem(name)))
            parts.append(b'"}')
        parts.append(b"}}")
        self._send(200, "application/json", b"".join(parts), hdr)

    def log_message(self, fmt, *args):
        log.info("%s %s", self.address_string(), fmt % args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", required=True, help="directory with config.json + model.safetensors (convert.py)")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--dtype", default="float16", help="transformer stack precision")
    ap.add_argument("--head-dtype", default="float32", help="band split + mask estimator precision")
    ap.add_argument("--batch", type=int, default=1, help="chunks per forward pass (2 is no faster on M5 Ultra and doubles the memory)")
    ap.add_argument("--max-minutes", type=float, default=60)
    ap.add_argument("--max-mb", type=int, default=512, help="largest upload")
    ap.add_argument("--memory-limit-gb", type=float, default=24)
    ap.add_argument("--cache-limit-mb", type=float, default=4096, help="MLX buffer cache; 512 is 12 %% slower (2026-11-29)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    srv = Server((a.host, a.port), Handler)
    srv.model_id, srv.max_seconds, srv.max_bytes = a.model_id, a.max_minutes * 60, a.max_mb << 20
    srv.engine = Engine(a)
    log.info("listening on %s:%d as %s", a.host, a.port, a.model_id)
    srv.serve_forever()


if __name__ == "__main__":
    main()

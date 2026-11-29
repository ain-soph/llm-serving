"""Vocal separation HTTP server (BS-RoFormer, MLX port in bs_roformer_mlx.py), started by llama-swap.

  POST /v1/audio/separations   multipart/form-data (Content-Length or chunked)
      file           audio or video in any format ffmpeg reads (required); any length, any size
      model          optional; must be this server's model id when given
      stems          both (default) | vocals | instrumental
      output_format  wav (default) | flac | mp3 | aac      (alias: format; m4a = aac)
      response_format  "json" forces the JSON form for a single stem as well
      bitrate        mp3 / aac only: kbit/s (default = the encoder's highest at 44.1 kHz: 320; aac mono 256);
                     any positive number, the encoder takes its nearest legal rate (lame 32-320, AAC 64-320 stereo)
    One stem  -> the audio file itself (Content-Type audio/wav | audio/flac | audio/mpeg | audio/mp4).
    both      -> JSON {"object": "audio.separation", "model", "sample_rate", "channels", "duration",
                       "processing_seconds", "stems": {"vocals": {"format", "content_type", "data" (base64)},
                                                       "instrumental": {...}}}
    Output = what the model produces: 44.1 kHz (the model's rate; other inputs are resampled to it by ffmpeg),
    the input's channel count (mono stays mono = mean of the model's two channels; more than 2 channels are downmixed
    to stereo, the model separates stereo). Per format the most it can hold:
      wav   32-bit float, not clipped (RF64 when larger than 4 GiB)
      flac  24-bit integer (FLAC has no float; 32-bit FLAC needs ffmpeg's experimental encoder and libsndfile cannot
            read it), clipped to [-1, 1]
      mp3   libmp3lame CBR 320 kbit/s from float input;  aac  AudioToolbox AAC-LC (aac_at) CBR in MP4 (.m4a), 320 kbit/s
    instrumental = mixture - vocals (the model predicts vocals; MVSEP scores the instrumental the same way).
    JSON responses that take longer than 30 s start at once with 200 and send a space every 15 s until the JSON (SWAG
    drops a response after 240 s without data); a later failure then comes as {"error": ...} in that body.
  GET /health, GET /v1/models

Memory does not depend on the input's length: the upload, the decoded audio, the vocals and the encoded stems live in
temporary files, the model reads and writes them chunk by chunk (bs_roformer_mlx.separate_stream). Requests are
refused with 507 only when the temporary disk would drop below --disk-reserve-gb free.
The gateway routes /v1/audio/separations to this llama-swap model (/upstream/<id>/...); llama-swap itself has no route
for that path. One separation runs on the GPU at a time (one chunk saturates it: batch 2 is no faster); decoding and
encoding of other requests run meanwhile.
"""
import argparse
import base64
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
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlx.core as mx  # noqa: E402
from bs_roformer_mlx import BSRoFormer, separate_stream  # noqa: E402

log = logging.getLogger("separation")
SR = 44100
FORMATS = {"wav": ("audio/wav", "wav"), "flac": ("audio/flac", "flac"), "mp3": ("audio/mpeg", "mp3"),
           "aac": ("audio/mp4", "m4a")}   # format -> (Content-Type, file extension)
ALIASES = {"m4a": "aac"}
STEMS = ("both", "vocals", "instrumental")
BLOCK = 1 << 20   # samples per block when reading / encoding
COPY = 3 << 20    # bytes per read when copying files (a multiple of 3: base64 in pieces)
KEEPALIVE_AFTER, KEEPALIVE_EVERY = 30, 15
SFC_SET_ADD_PEAK_CHUNK = 0x1050   # sndfile.h


class BadRequest(Exception):
    def __init__(self, msg, status=400):
        super().__init__(msg)
        self.status = status


def _run(cmd):
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
    if p.returncode != 0:
        raise BadRequest("could not decode the audio file: " + p.stderr.decode(errors="replace")[-300:])
    return p.stdout


def decode(src, d):
    """Input file -> (path of float32 interleaved samples at 44.1 kHz, channels 1 or 2, frames).
    44.1 kHz files libsndfile reads (WAV, FLAC, MP3, OGG, ...) are read directly; everything else (other rates, AAC/M4A,
    video) goes through ffmpeg (default resampler), which writes raw f32le to a file."""
    dst = os.path.join(d, "mix.f32")
    try:
        info = sf.info(src)
        direct = info.samplerate == SR and info.channels <= 2
    except Exception:
        direct = False
    if direct:
        frames = 0
        with sf.SoundFile(src) as f, open(dst, "wb") as o:
            for x in f.blocks(BLOCK, dtype="float32", always_2d=True):
                o.write(x.tobytes())
                frames += len(x)
        return dst, info.channels, frames
    ff = os.environ.get("FFMPEG", "ffmpeg")
    probe = _run([ff.replace("ffmpeg", "ffprobe") if ff.endswith("ffmpeg") else "ffprobe", "-v", "error",
                  "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0", src])
    try:
        ch = 1 if int(probe.split()[0]) == 1 else 2   # more than 2 channels are downmixed to stereo
    except (ValueError, IndexError):
        raise BadRequest("the file has no audio stream")
    _run([ff, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", src, "-vn", "-ar", str(SR), "-ac", str(ch),
          "-f", "f32le", "-y", dst])
    return dst, ch, os.path.getsize(dst) // (4 * ch)


def blocks(path, ch, T):
    """float32 interleaved file -> [ch, n] blocks of BLOCK samples."""
    with open(path, "rb") as f:
        for i in range(0, T, BLOCK):
            n = min(BLOCK, T - i)
            yield np.frombuffer(f.read(n * ch * 4), "<f4").reshape(n, ch).T


def encode(gen, ch, T, fmt, path, kbps):
    """[ch, n] float32 blocks -> file in fmt (see the module docstring for what each format keeps)."""
    if fmt in ("wav", "flac"):
        big = fmt == "wav" and 44 + T * ch * 4 > 0xFFFFFFFF
        with sf.SoundFile(path, "w", SR, ch, subtype="FLOAT" if fmt == "wav" else "PCM_24",
                          format="RF64" if big else fmt.upper()) as f:
            if fmt == "wav":   # no PEAK chunk: it carries a timestamp, so the same audio would give different bytes
                sf._snd.sf_command(f._file, SFC_SET_ADD_PEAK_CHUNK, sf._ffi.NULL, 0)
            for y in gen:
                f.write(y.T if fmt == "wav" else np.clip(y, -1.0, 1.0).T)
        return
    ff = os.environ.get("FFMPEG", "ffmpeg")
    cmd = [ff, "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", str(ch),
           "-i", "pipe:0"]
    if fmt == "mp3":
        cmd += ["-c:a", "libmp3lame", "-b:a", f"{kbps}k", "-f", "mp3", "pipe:1"]
    else:
        cmd += ["-c:a", "aac_at", "-aac_at_quality", "0", "-b:a", f"{kbps}k", "-movflags", "+faststart",
                "-f", "mp4", "-y", path]
    with open(path if fmt == "mp3" else os.devnull, "wb") as out, tempfile.TemporaryFile() as err:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out, stderr=err)
        try:
            for y in gen:
                p.stdin.write(np.ascontiguousarray(y.T, "<f4").data)
        except BrokenPipeError:
            pass
        p.stdin.close()
        rc = p.wait()
        if rc != 0:
            err.seek(0)
            raise RuntimeError(f"{fmt} encoding failed: " + err.read().decode(errors="replace")[-300:])


def parse_multipart(chunks, ctype, file_path):
    """Streams a multipart/form-data body (iterable of bytes) -> {field: str}; the part named "file" is written to
    file_path as it arrives (returns its size under the key None). Holds at most one chunk + one delimiter."""
    m = re.search(r'boundary="?([^";]+)"?', ctype)
    if not m:
        raise BadRequest("multipart/form-data without a boundary")
    delim = b"\r\n--" + m.group(1).encode()
    keep = len(delim) + 4
    fields, size, out, cur, buf, state = {None: 0}, 0, None, None, b"\r\n", "preamble"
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
                            fields[None] += len(piece)
                        elif cur is not None:
                            cur.append(piece)
                    buf = buf[len(piece):]
                    if k < 0:
                        break
                    if out is not None:
                        out.close()
                        out = None
                    elif cur is not None:
                        fields[name] = b"".join(cur).decode(errors="replace").strip()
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
                    head = buf[:h].decode("latin-1")
                    buf, state = buf[h + 4:], "body"
                    nm = re.search(r'\bname="([^"]*)"', head)
                    name = nm.group(1) if nm else None
                    if name == "file":
                        out = open(file_path, "wb")
                    elif name is not None:
                        cur = []
                if state == "end":
                    break
    finally:
        if out is not None:
            out.close()
    if state != "end":
        raise BadRequest("malformed multipart body")
    return fields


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

    def run(self, src, ch, T, dst):
        """Separates the float32 interleaved file src ([T, ch]) into vocals at dst ([T, 2] float32); returns the GPU
        seconds (without the wait for the lock)."""
        with open(src, "rb") as fi, open(dst, "wb") as fo:
            def read(a, b):
                fi.seek(a * ch * 4)
                return np.frombuffer(fi.read((b - a) * ch * 4), "<f4").reshape(-1, ch).T

            def write(y):
                fo.write(np.ascontiguousarray(y.T).data)

            with self.lock:
                t = time.time()
                try:
                    separate_stream(self.model, read, T, write, batch_size=self.a.batch)
                finally:
                    mx.clear_cache()
                return time.time() - t


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        # HTTPServer.server_bind calls socket.getfqdn(), which can block ~35 s on this Mac; the name is unused.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class Keepalive(threading.Thread):
    """For the JSON form: after KEEPALIVE_AFTER s without an answer, send 200 + chunked JSON headers and a space every
    KEEPALIVE_EVERY s (leading whitespace is valid JSON), so proxies with a read timeout keep the connection."""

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
        if ka is not None and ka.started:   # 200 + whitespace already sent: the error is the JSON body
            self._chunk(json.dumps(err).encode())
            self.wfile.write(b"0\r\n\r\n")
            return
        self._send(status, "application/json", err)

    def _disk_free(self):
        return shutil.disk_usage(self.server.tmp_dir).free - self.server.disk_reserve

    def do_GET(self):
        eng = self.server.engine
        if self.path == "/health":
            self._send(200 if eng.ready else 503, "application/json", {"status": "ok" if eng.ready else "loading"})
        elif self.path == "/v1/models":
            self._send(200, "application/json", {"object": "list", "data": [
                {"id": self.server.model_id, "object": "model", "owned_by": "local"}]})
        else:
            self._error(404, f"unknown path {self.path}")

    def _body_chunks(self):
        """Request body (Content-Length or chunked) in pieces, refusing with 507 when the disk would get too full."""
        chunked = "chunked" in (self.headers.get("Transfer-Encoding") or "").lower()
        length = int(self.headers.get("Content-Length") or 0)
        if not chunked and length > self._disk_free():
            raise BadRequest(f"not enough temporary disk space for a {length >> 20} MB upload", 507)
        got = check = 0

        def take(n):
            nonlocal got, check
            while n > 0:
                buf = self.rfile.read(min(n, COPY))
                if not buf:
                    raise BadRequest("request body ended early")
                n -= len(buf)
                got += len(buf)
                if got - check > 256 << 20:
                    check = got
                    if self._disk_free() < 0:
                        raise BadRequest("not enough temporary disk space for this upload", 507)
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
        if self.path.split("?")[0].rstrip("/") != "/v1/audio/separations":
            self.close_connection = True
            return self._error(404, f"unknown path {self.path}")
        try:
            with tempfile.TemporaryDirectory(prefix="separation-", dir=self.server.tmp_dir) as d:
                ctype = self.headers.get("Content-Type", "")
                if not ctype.startswith("multipart/form-data"):
                    self.close_connection = True
                    raise BadRequest("separations require multipart/form-data (file=@song.mp3)")
                src = os.path.join(d, "in")
                try:
                    fields = parse_multipart(self._body_chunks(), ctype, src)
                except BadRequest:
                    self.close_connection = True   # the rest of the body was not read
                    raise
                if not fields.pop(None):
                    raise BadRequest("file is required")
                self._separations(fields, src, d)
        except BadRequest as e:
            self._error(e.status, str(e))
        except Exception as e:
            log.exception("separation failed")
            self._error(500, f"separation failed: {e}", "server_error")
        finally:
            if self._ka is not None:
                self._ka.finish()

    def _separations(self, fields, src, d):
        model = fields.get("model") or self.server.model_id
        if model != self.server.model_id:
            raise BadRequest(f"unknown model {model!r}; this server runs {self.server.model_id}", 404)
        stems = (fields.get("stems") or "both").lower()
        if stems not in STEMS:
            raise BadRequest(f"stems must be one of {', '.join(STEMS)} (the model predicts vocals; "
                             "instrumental = mixture - vocals)")
        fmt = (fields.get("output_format") or fields.get("format") or "wav").lower()
        fmt = ALIASES.get(fmt, fmt)
        if fmt not in FORMATS:
            raise BadRequest(f"output_format must be one of {', '.join(FORMATS)}")
        try:
            kbps = int((fields.get("bitrate") or "320").lower().rstrip("k"))
        except ValueError:
            raise BadRequest("bitrate must be a number of kbit/s")
        if kbps <= 0:
            raise BadRequest("bitrate must be positive (kbit/s)")
        as_json = stems == "both" or (fields.get("response_format") or "").lower() == "json"
        mixf, ch, T = decode(src, d)
        os.unlink(src)
        if T == 0:
            raise BadRequest("the file has no audio samples")
        dur = T / SR
        names = ["vocals", "instrumental"] if stems == "both" else [stems]
        need = T * 8 + len(names) * T * ch * 4   # vocals [T, 2] float32 + the stems (wav float32 is the largest)
        if need > self._disk_free():
            raise BadRequest(f"not enough temporary disk space for {dur / 60:.1f} min of audio "
                             f"(needs {need >> 20} MB)", 507)
        if as_json:
            self._ka = Keepalive(self)
            self._ka.start()
        vocf = os.path.join(d, "vocals.f32")
        proc = self.server.engine.run(mixf, ch, T, vocf)
        log.info("separated %.1f s (%d ch) in %.2f s (%.1fx real time) -> %s %s", dur, ch, proc, dur / proc,
                 stems, fmt)

        def stem_blocks(name):   # vocals (mono input: mean of the model's two channels); instrumental = mix - vocals
            mix = blocks(mixf, ch, T) if name == "instrumental" else None
            for v in blocks(vocf, 2, T):
                if ch == 1:
                    v = v.mean(axis=0, keepdims=True)
                yield v if mix is None else np.subtract(next(mix), v)

        files = {}
        for name in names:
            files[name] = os.path.join(d, f"{name}.{FORMATS[fmt][1]}")
            encode(stem_blocks(name), ch, T, fmt, files[name], kbps)
        os.unlink(vocf)
        os.unlink(mixf)
        hdr = {"X-Audio-Duration": f"{dur:.3f}", "X-Processing-Seconds": f"{proc:.3f}"}
        if not as_json:
            f = files[names[0]]
            hdr["Content-Disposition"] = f'attachment; filename="{names[0]}.{FORMATS[fmt][1]}"'
            self.send_response(200)
            self.send_header("Content-Type", FORMATS[fmt][0])
            self.send_header("Content-Length", str(os.path.getsize(f)))
            for k, v in hdr.items():
                self.send_header(k, v)
            self.end_headers()
            with open(f, "rb") as fi:
                shutil.copyfileobj(fi, self.wfile, COPY)
            return
        meta = {"object": "audio.separation", "model": self.server.model_id, "sample_rate": SR, "channels": ch,
                "duration": round(dur, 3), "processing_seconds": round(proc, 3)}
        pieces = [json.dumps(meta)[:-1].encode() + b', "stems": {']   # JSON assembled as bytes, base64 streamed
        for i, name in enumerate(names):
            pieces.append(("{}{}: {{\"format\": {}, \"content_type\": {}, \"data\": \"".format(
                ", " if i else "", json.dumps(name), json.dumps(fmt), json.dumps(FORMATS[fmt][0]))).encode())
            pieces.append(files[name])
            pieces.append(b'"}')
        pieces.append(b"}}")
        ka = self._ka
        ka.finish()
        if ka.started:
            write = self._chunk
        else:
            size = sum(len(p) if isinstance(p, bytes) else 4 * ((os.path.getsize(p) + 2) // 3) for p in pieces)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(size))
            for k, v in hdr.items():
                self.send_header(k, v)
            self.end_headers()
            write = self.wfile.write
        for p in pieces:
            if isinstance(p, bytes):
                write(p)
                continue
            with open(p, "rb") as fi:
                while buf := fi.read(COPY):
                    write(base64.b64encode(buf))
        if ka.started:
            self.wfile.write(b"0\r\n\r\n")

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
    ap.add_argument("--tmp-dir", default=tempfile.gettempdir(), help="upload, decoded audio and stems while working")
    ap.add_argument("--disk-reserve-gb", type=float, default=20,
                    help="refuse a request (507) that would leave less free space than this on --tmp-dir")
    ap.add_argument("--memory-limit-gb", type=float, default=24)
    ap.add_argument("--cache-limit-mb", type=float, default=4096, help="MLX buffer cache; 512 is 12 %% slower (2026-11-29)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    srv = Server((a.host, a.port), Handler)
    srv.model_id, srv.tmp_dir, srv.disk_reserve = a.model_id, a.tmp_dir, int(a.disk_reserve_gb * 2**30)
    srv.engine = Engine(a)
    log.info("listening on %s:%d as %s", a.host, a.port, a.model_id)
    srv.serve_forever()


if __name__ == "__main__":
    main()

"""OpenAI-compatible image API for FLUX 3 Image Klein via mflux, meant to run behind llama-swap.

Endpoints:
  GET  /health                  readiness probe for llama-swap's checkEndpoint
  GET  /v1/models               lists the single model ID
  POST /v1/images/generations   JSON: prompt, size ("WxH" or "auto"), n, seed, steps, output_format (png default | jpeg | webp), output_compression, bit_depth (8 | 16, png)
  POST /v1/images/edits         multipart: prompt, image[] (1..10 references), size ("WxH" or "auto"), n, seed, steps

Usage: .venv/bin/python server.py --port PORT --model DIR [--model-id ID] [--cache-mb N]
"""
import argparse
import base64
import email.parser
import email.policy
import io
import json
import logging
import os
import secrets
import socketserver
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mlx.core as mx
from PIL import Image
from mflux.models.common.config import ModelConfig
from mflux.models.flux3.latent_creator.flux3_reference_images import Flux3ReferenceImages
from mflux.models.flux3.variants import Flux3KleinEdit

MAX_REFERENCES = 10
MAX_N = 4
DEFAULT_SIDE = 1024
MIN_SIDE, MAX_SIDE = 256, 2048
MEDIA_DIR = Path(os.environ.get("H3_MEDIA_IMAGES") or Path(__file__).resolve().parents[3] / "data/media/images")
MEDIA_KEEP_DAYS, MEDIA_KEEP_BYTES = 30, 2 << 30

log = logging.getLogger("flux3-server")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared/common"))
import image_output  # noqa: E402  (png default / jpeg / webp encoding, shared by the image servers)


class BadRequest(Exception):
    pass


def output_spec(req):
    """(output_format, quality, bit_depth) from the request; see shared/common/image_output.py (png default, lossless)."""
    try:
        return image_output.parse(req)
    except image_output.OutputError as e:
        raise BadRequest(str(e))


def keep_media(image):
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    mid = "img_" + secrets.token_hex(8)
    image.save(MEDIA_DIR / f"{mid}.png", format="PNG")
    files = sorted(MEDIA_DIR.glob("img_*.png"), key=lambda f: f.stat().st_mtime)
    total, cutoff = sum(f.stat().st_size for f in files), time.time() - MEDIA_KEEP_DAYS * 86400
    for f in files[:-1]:
        if f.stat().st_mtime >= cutoff and total <= MEDIA_KEEP_BYTES:
            break
        total -= f.stat().st_size
        f.unlink(missing_ok=True)
    return mid


def parse_size(size, allow_auto_none=False):
    if size in (None, "", "auto"):
        return (None, None) if allow_auto_none else (DEFAULT_SIDE, DEFAULT_SIDE)
    try:
        w, h = (int(v) for v in str(size).lower().split("x"))
    except ValueError:
        raise BadRequest(f"size must be WIDTHxHEIGHT or auto, got {size!r}")
    if not all(MIN_SIDE <= v <= MAX_SIDE and v % 16 == 0 for v in (w, h)):
        raise BadRequest(f"width and height must be multiples of 16 from {MIN_SIDE} through {MAX_SIDE}")
    return w, h


def parse_int(value, name, default, lo, hi):
    if value in (None, ""):
        return default
    try:
        v = int(value)
    except (TypeError, ValueError):
        raise BadRequest(f"{name} must be an integer")
    if not lo <= v <= hi:
        raise BadRequest(f"{name} must be between {lo} and {hi}")
    return v


def parse_float(value, name, default, lo, hi):
    if value in (None, ""):
        return default
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise BadRequest(f"{name} must be a number")
    if not lo <= v <= hi:
        raise BadRequest(f"{name} must be between {lo} and {hi}")
    return v


class Generator:
    def __init__(self, model_dir, base_model, quantize, cache_mb):
        self.cache_bytes = int(float(cache_mb) * (2 ** 20))
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="mlx")
        self.worker.submit(self._load, model_dir, base_model, quantize).result()

    def _load(self, model_dir, base_model, quantize):
        mx.set_cache_limit(self.cache_bytes)
        cfg = ModelConfig.flux3_image_klein_base() if base_model == "flux-3-image-klein-base" else ModelConfig.flux3_image_klein()
        t = time.time()
        self.model = Flux3KleinEdit(quantize=quantize, model_path=model_dir, model_config=cfg)
        log.info("model ready in %.1fs (%s, q=%s, cache=%dMB)",
                 time.time() - t, base_model, self.model.bits, self.cache_bytes >> 20)

    def run(self, req, refs=None):
        prompt = req.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise BadRequest("prompt is required")
        fmt = output_spec(req)
        fmt_name = fmt[0]
        width, height = parse_size(req.get("size"), allow_auto_none=bool(refs))
        n = parse_int(req.get("n"), "n", 1, 1, MAX_N)
        seed = parse_int(req.get("seed"), "seed", secrets.randbelow(2 ** 31), 0, 2 ** 32 - 1)
        default_steps = 50 if self.model.model_config.supports_guidance else 16
        steps = parse_int(req.get("steps"), "steps", default_steps, 1, 100)
        guidance_raw = req.get("guidance")
        guidance = None if guidance_raw in (None, "") else parse_float(guidance_raw, "guidance", 3.5, 0.0, 20.0)
        return self.worker.submit(self._generate, prompt, fmt, fmt_name, width, height, n, seed, steps, guidance, refs).result()

    def _generate(self, prompt, fmt, fmt_name, width, height, n, seed, steps, guidance, refs):
        mx.set_cache_limit(self.cache_bytes)
        mx.clear_cache()
        cond_tokens = cond_ids = crop_box = None
        if refs:
            references, box = Flux3ReferenceImages.prepare(refs)
            width, height, crop_box = Flux3ReferenceImages.resolve_canvas(references, box, width, height)
            cond_tokens, cond_ids = self.model.encode_references(references)
        data = []
        for i in range(n):
            t = time.time()
            result = self.model._generate(
                seed=seed + i,
                prompt=prompt,
                num_inference_steps=steps,
                height=height,
                width=width,
                guidance=guidance,
                cond_tokens=cond_tokens,
                cond_ids=cond_ids,
                crop_box=crop_box,
            )
            image = result.image.convert("RGB")
            mx.clear_cache()
            pixels = getattr(result, "pixels", None)   # the float decoder output (mflux fork), for bit_depth 16
            data.append({"b64_json": base64.b64encode(image_output.encode(image, *fmt, pixels=pixels)).decode(), "seed": seed + i,
                         "id": keep_media(image)})
            log.info("generated %dx%d refs=%d steps=%d seed=%d in %.1fs",
                     image.width, image.height, len(refs or ()), steps, seed + i, time.time() - t)
        return {"created": int(time.time()), "output_format": fmt_name, "data": data}


class Server(ThreadingHTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class Handler(BaseHTTPRequestHandler):
    server_version = "flux3-server"

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, message, kind="invalid_request_error"):
        self._send_json(status, {"error": {"message": message, "type": kind}})

    def _body(self):
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [
                {"id": self.server.model_id, "object": "model", "owned_by": "local"}]})
        else:
            self._error(404, f"unknown path {self.path}")

    def do_POST(self):
        try:
            if self.path == "/v1/images/generations":
                try:
                    req = json.loads(self._body() or b"{}")
                except json.JSONDecodeError:
                    raise BadRequest("body must be JSON")
                if not isinstance(req, dict):
                    raise BadRequest("body must be a JSON object")
                self._send_json(200, self.server.generator.run(req))
            elif self.path == "/v1/images/edits":
                self._send_json(200, self._edits())
            else:
                self._error(404, f"unknown path {self.path}")
        except (BadRequest, ValueError) as e:
            self._error(400, str(e))
        except Exception as e:
            log.exception("generation failed")
            self._error(500, f"generation failed: {e}", "server_error")

    def _edits(self):
        ctype = self.headers.get("Content-Type", "")
        if not ctype.startswith("multipart/form-data"):
            raise BadRequest("edits require multipart/form-data")
        msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
            f"Content-Type: {ctype}\r\n\r\n".encode() + self._body())
        fields, images = {}, []
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if name in ("image", "image[]"):
                images.append(part.get_payload(decode=True))
            elif name:
                fields[name] = part.get_content().strip() if part.get_content_maintype() == "text" else None
        if not images:
            raise BadRequest("at least one image is required")
        if len(images) > MAX_REFERENCES:
            raise BadRequest(f"at most {MAX_REFERENCES} reference images are supported")
        refs = []
        for i, raw in enumerate(images):
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    refs.append(im.convert("RGB"))
            except Exception:
                raise BadRequest(f"image {i + 1} is not a readable image")
        return self.server.generator.run(fields, refs)

    def log_message(self, fmt, *args):
        log.info("%s %s", self.address_string(), fmt % args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True, help="FLUX 3 Image Klein checkpoint dir (BF16 or page-aligned Q8 save)")
    parser.add_argument("--base-model", default="flux-3-image-klein", choices=("flux-3-image-klein", "flux-3-image-klein-base"))
    parser.add_argument("-q", "--quantize", type=int, choices=(4, 6, 8))
    parser.add_argument("--model-id", default="flux-3-image-klein")
    parser.add_argument("--cache-mb", type=int, default=int(os.environ.get("FLUX3_CACHE_MB", "512")))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[flux3] %(message)s")
    server = Server((args.host, args.port), Handler)
    server.generator = Generator(args.model, args.base_model, args.quantize, args.cache_mb)
    server.model_id = args.model_id
    log.info("listening on http://%s:%d (%s)", args.host, args.port, args.model)
    server.serve_forever()


if __name__ == "__main__":
    main()

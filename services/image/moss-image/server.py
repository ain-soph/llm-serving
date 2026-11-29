"""OpenAI-compatible image API for MOSS-Image (SFT / Base) via mflux, meant to run behind llama-swap.

Endpoints:
  GET  /health                  readiness probe for llama-swap's checkEndpoint
  GET  /v1/models               lists the single model ID
  POST /v1/images/generations   JSON: prompt, negative_prompt, size ("WxH"), n, seed, steps, guidance,
                                step_cache_ratio, uncond_skip_layers, output_format, output_compression, bit_depth (8 | 16, png)

Usage: .venv/bin/python server.py --port PORT --model DIR --base-model {moss-image-sft,moss-image-base} --model-id ID
"""
import argparse
import base64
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
from mflux.models.common.config import ModelConfig
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.moss_image import MOSSImage

MAX_N = 4
DEFAULT_SIDE = 1024
MIN_SIDE, MAX_SIDE = 256, 2048
MEDIA_DIR = Path(os.environ.get("H3_MEDIA_IMAGES") or Path(__file__).resolve().parents[3] / "data/media/images")
MEDIA_KEEP_DAYS, MEDIA_KEEP_BYTES = 30, 2 << 30

log = logging.getLogger("moss-image-server")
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


def parse_size(size):
    if size in (None, "", "auto"):
        return DEFAULT_SIDE, DEFAULT_SIDE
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


def parse_skip_layers(value, num_layers):
    if value is None:
        return MOSSImage.DEFAULT_UNCOND_SKIP_LAYERS
    if not isinstance(value, (list, tuple)):
        raise BadRequest("uncond_skip_layers must be a list of layer indices")
    out = []
    for item in value:
        try:
            idx = int(item)
        except (TypeError, ValueError):
            raise BadRequest("uncond_skip_layers must contain integers")
        if not 0 <= idx < num_layers:
            raise BadRequest(f"uncond_skip_layers index {idx} out of range 0..{num_layers - 1}")
        out.append(idx)
    return tuple(out)


class Generator:
    def __init__(self, model_dir, base_model, quantize, cache_mb, low_memory_vae, ssd_stream):
        self.cache_bytes = int(float(cache_mb) * (2 ** 20))
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="mlx")
        self.worker.submit(self._load, model_dir, base_model, quantize, low_memory_vae, ssd_stream).result()

    def _load(self, model_dir, base_model, quantize, low_memory_vae, ssd_stream):
        mx.set_cache_limit(self.cache_bytes)
        cfg = ModelConfig.moss_image_base() if base_model == "moss-image-base" else ModelConfig.moss_image_sft()
        t = time.time()
        self.model = MOSSImage(
            quantize=quantize,
            model_path=model_dir,
            model_config=cfg,
            ssd_stream=ssd_stream,
        )
        if low_memory_vae:
            self.model.vae.decode_mode = Flux2VAE.DECODE_LOW_MEMORY
        self.num_layers = len(self.model.transformer.layers)
        log.info("model ready in %.1fs (%s, q=%s, cache=%dMB, low_vae=%s)",
                 time.time() - t, base_model, self.model.bits, self.cache_bytes >> 20, low_memory_vae)

    def run(self, req):
        prompt = req.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise BadRequest("prompt is required")
        negative_prompt = req.get("negative_prompt")
        if negative_prompt is not None and not isinstance(negative_prompt, str):
            raise BadRequest("negative_prompt must be a string")
        fmt = output_spec(req)
        fmt_name = fmt[0]
        width, height = parse_size(req.get("size"))
        n = parse_int(req.get("n"), "n", 1, 1, MAX_N)
        seed = parse_int(req.get("seed"), "seed", secrets.randbelow(2 ** 31), 0, 2 ** 32 - 1)
        steps = parse_int(req.get("steps"), "steps", MOSSImage.DEFAULT_STEPS, 1, 218)
        guidance = parse_float(req.get("guidance"), "guidance", MOSSImage.DEFAULT_GUIDANCE, 0.0, 20.0)
        ratio = req.get("step_cache_ratio")
        step_cache_ratio = None if ratio in (None, "") else parse_float(ratio, "step_cache_ratio", 0.0, 0.0, 0.95)
        skip_layers = parse_skip_layers(req.get("uncond_skip_layers"), self.num_layers)
        return self.worker.submit(
            self._generate, prompt, negative_prompt, fmt, fmt_name, width, height,
            n, seed, steps, guidance, skip_layers, step_cache_ratio
        ).result()

    def _generate(self, prompt, negative_prompt, fmt, fmt_name, width, height,
                  n, seed, steps, guidance, skip_layers, step_cache_ratio):
        mx.set_cache_limit(self.cache_bytes)
        mx.clear_cache()
        data = []
        for i in range(n):
            t = time.time()
            result = self.model.generate_image(
                seed=seed + i,
                prompt=prompt,
                num_inference_steps=steps,
                width=width,
                height=height,
                guidance=guidance,
                negative_prompt=negative_prompt,
                uncond_skip_layers=skip_layers,
                step_cache_ratio=step_cache_ratio,
            )
            image = result.image.convert("RGB")
            mx.clear_cache()
            pixels = getattr(result, "pixels", None)   # the float decoder output (mflux fork), for bit_depth 16
            data.append({"b64_json": base64.b64encode(image_output.encode(image, *fmt, pixels=pixels)).decode(), "seed": seed + i,
                         "id": keep_media(image)})
            log.info("generated %dx%d steps=%d guidance=%.1f seed=%d in %.1fs",
                     width, height, steps, guidance, seed + i, time.time() - t)
        return {"created": int(time.time()), "output_format": fmt_name, "data": data}


class Server(ThreadingHTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class Handler(BaseHTTPRequestHandler):
    server_version = "moss-image-server"

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, message, kind="invalid_request_error"):
        self._send_json(status, {"error": {"message": message, "type": kind}})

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
            if self.path != "/v1/images/generations":
                self._error(404, f"unknown path {self.path}")
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except json.JSONDecodeError:
                raise BadRequest("body must be JSON")
            if not isinstance(req, dict):
                raise BadRequest("body must be a JSON object")
            self._send_json(200, self.server.generator.run(req))
        except (BadRequest, ValueError) as e:
            self._error(400, str(e))
        except Exception as e:
            log.exception("generation failed")
            self._error(500, f"generation failed: {e}", "server_error")

    def log_message(self, fmt, *args):
        log.info("%s %s", self.address_string(), fmt % args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True, help="MOSS-Image checkpoint dir (BF16 or page-aligned Q8 save)")
    parser.add_argument("--base-model", default="moss-image-sft", choices=("moss-image-sft", "moss-image-base"))
    parser.add_argument("-q", "--quantize", type=int, choices=(4, 6, 8))
    parser.add_argument("--model-id", default="moss-image-sft")
    parser.add_argument("--cache-mb", type=int, default=int(os.environ.get("MOSS_IMAGE_CACHE_MB", "512")))
    parser.add_argument("--no-low-memory-vae", action="store_true")
    parser.add_argument("--ssd-stream", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[moss-image] %(message)s")
    server = Server((args.host, args.port), Handler)
    server.generator = Generator(
        args.model, args.base_model, args.quantize, args.cache_mb,
        not args.no_low_memory_vae, args.ssd_stream,
    )
    server.model_id = args.model_id
    log.info("listening on http://%s:%d (%s)", args.host, args.port, args.model)
    server.serve_forever()


if __name__ == "__main__":
    main()

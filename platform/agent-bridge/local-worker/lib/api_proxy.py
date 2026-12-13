#!/usr/bin/python3
"""The harness's only way to the model: a local reverse proxy for one local-worker run (runs outside the sandbox).

  api_proxy.py --upstream URL --key-file F --model ID --log FILE [--sampling JSON]

- Listens on 127.0.0.1 (a free port, printed on the first stdout line). The sandbox lets the harness reach only this
  port and the deny proxy, not the gateway itself.
- Forwards only inference calls: POST /v1/messages[/count_tokens], /v1/responses, /v1/chat/completions,
  /v1/completions and GET /v1/models[/ID]. Everything else (llama-swap's /api/*, /upstream/*, /running, ...) gets 403.
- Pins the model: every JSON body's "model" becomes ID, whatever the harness or a tool inside it asked for.
- Holds the key: the harness gets a dummy key; the proxy sends `Authorization: Bearer <key>` upstream.
- Sampling: --sampling '{"temperature": 1.0, ...}' fills those fields only where a request has none (the request's own
  values win). Empty for Strata models: their server applies the model card itself (README "采样").
- Streams responses through as they arrive (SSE), and appends one JSON line per request to --log: path, status, time,
  bytes, the sampling fields the request carried and what was filled in.
"""
import argparse
import http.client
import json
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlsplit

ALLOWED_POST = ("/v1/messages", "/v1/messages/count_tokens", "/v1/responses", "/v1/chat/completions", "/v1/completions")
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty")
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding",
       "upgrade", "host", "content-length", "authorization", "x-api-key"}

ap = argparse.ArgumentParser()
ap.add_argument("--upstream", required=True)
ap.add_argument("--key-file", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--log", required=True)
ap.add_argument("--sampling", default="{}")
A = ap.parse_args()
UP = urlsplit(A.upstream)
with open(A.key_file) as fh:
    KEY = fh.read().strip()
SAMPLING = json.loads(A.sampling or "{}")
LOCK = threading.Lock()


def record(rec):
    with LOCK, open(A.log, "a") as f:
        f.write(json.dumps(rec) + "\n")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def deny(self, why):
        body = json.dumps({"error": {"type": "forbidden", "message": f"local-worker: {why}"}}).encode()
        self.send_response(403)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        record({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "method": self.command, "path": self.path, "status": 403,
                "denied": why})

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/v1/models" or path.startswith("/v1/models/"):
            return self.forward(None)
        self.deny(f"GET {path} is not an inference call")

    def do_POST(self):
        path = urlsplit(self.path).path.rstrip("/")
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        if path not in ALLOWED_POST:
            return self.deny(f"POST {path} is not an inference call")
        return self.forward(raw)

    def do_DELETE(self):
        self.deny("DELETE is not allowed")

    do_PUT = do_PATCH = do_DELETE

    def forward(self, raw):
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "method": self.command, "path": urlsplit(self.path).path}
        t0 = time.monotonic()
        if raw is not None:
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                return self.deny("request body is not JSON")
            if not isinstance(body, dict):
                return self.deny("request body is not a JSON object")
            rec["model_asked"] = body.get("model")
            rec["stream"] = bool(body.get("stream"))
            rec["sampling_in_request"] = {k: body[k] for k in SAMPLING_KEYS if body.get(k) is not None}
            body["model"] = A.model
            filled = {}
            for k, v in SAMPLING.items():
                if body.get(k) is None:
                    body[k] = v
                    filled[k] = v
            rec["sampling_filled"] = filled
            raw = json.dumps(body).encode()
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        headers["Authorization"] = f"Bearer {KEY}"
        if raw is not None:
            headers["Content-Length"] = str(len(raw))
        conn_cls = http.client.HTTPSConnection if UP.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(UP.hostname, UP.port, timeout=1800)
        sent = 0
        try:
            conn.request(self.command, UP.path.rstrip("/") + self.path, body=raw, headers=headers)
            resp = conn.getresponse()
            rec["status"] = resp.status
            length = resp.getheader("Content-Length")
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            if length is not None:
                self.send_header("Content-Length", length)
            else:
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                sent += len(chunk)
                if length is not None:
                    self.wfile.write(chunk)
                else:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            if length is None:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except (OSError, http.client.HTTPException) as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
            if "status" not in rec:
                try:
                    msg = json.dumps({"error": {"type": "upstream", "message": rec["error"]}}).encode()
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    self.wfile.write(msg)
                except OSError:
                    pass
            self.close_connection = True
        finally:
            conn.close()
            rec["ms"] = round((time.monotonic() - t0) * 1000)
            rec["bytes"] = sent
            record(rec)


class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    srv = Server(("127.0.0.1", 0), Handler)
    print(srv.server_address[1], flush=True)
    srv.serve_forever()

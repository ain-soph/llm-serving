"""Serve the ACE Music song API under a llama-swap model."""

import argparse
from contextlib import closing
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
from threading import Event
import time
from urllib.parse import parse_qs

READ = re.compile(r"/api/(?:identity|info|startup|sessions(?:/[0-9a-f]{32}(?:/(?:events|flac|wav|mp3|pcm|cover))?)?)")
WRITE = re.compile(r"/api/sessions(?:/[0-9a-f]{32}/(?:pause|stop|resume|retake|song))?")
TERMINAL = {"complete", "failed", "stopped", "paused"}
RESPONSE_HEADERS = {"content-type", "content-length", "content-disposition", "accept-ranges", "content-range"}


class Handler(BaseHTTPRequestHandler):
    def reply_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")

    def dispatch(self, method):
        path, _, query = self.path.partition("?")
        conn = http.client.HTTPConnection("127.0.0.1", self.server.native_port, timeout=45)
        try:
            with closing(conn):
                if method == "GET" and path == "/health":
                    self.health(conn)
                elif (READ if method == "GET" else WRITE).fullmatch(path):
                    length = int(self.headers.get("Content-Length", "0"))
                    if self.headers.get("Transfer-Encoding") or length < 0:
                        self.reply_json(400, {"error": "Send a fixed-length request body"})
                        return
                    if length > 16 * 1024**2:
                        self.reply_json(413, {"error": "Request body is too large"})
                        return
                    body = self.rfile.read(length) if method == "POST" else None
                    headers = {name: self.headers[name] for name in ("Content-Type", "Range") if name in self.headers}
                    wait = method == "POST" and path == "/api/sessions" and parse_qs(query).get("wait") == ["1"]
                    self.forward(conn, method, path if wait else self.path, body, headers, wait)
                else:
                    self.reply_json(404, {"error": "Unknown ACE Music endpoint"})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (OSError, http.client.HTTPException, ValueError) as error:
            self.log_error("ACE Music request failed: %s", error)
            self.reply_json(502, {"error": "ACE Music upstream unavailable"})

    def health(self, conn):
        try:
            conn.request("GET", "/api/startup")
            info = json.loads(conn.getresponse().read())
            readiness = info.get("readiness")
        except (OSError, http.client.HTTPException, ValueError):
            readiness = "starting"
        self.reply_json(200 if readiness == "ready" else 503, {"readiness": readiness})

    def forward(self, conn, method, path, body, headers, wait):
        conn.request(method, path, body, headers)
        with conn.getresponse() as reply:
            if wait and 200 <= reply.status < 300:
                created = json.loads(reply.read())
                self.wait_for_songs(conn, reply.status, created)
                return
            self.send_response(reply.status)
            for key, value in reply.getheaders():
                if key.lower() in RESPONSE_HEADERS:
                    self.send_header(key, value)
            self.end_headers()
            try:
                shutil.copyfileobj(reply, self.wfile, length=64 * 1024)
            except (OSError, http.client.HTTPException):
                self.close_connection = True

    def wait_for_songs(self, conn, status, created):
        batch = created.get("batch") or [created["id"]]
        pending = set(batch)
        states = {}
        deadline = time.monotonic() + 900
        while pending and not self.server.stopping.is_set():
            if time.monotonic() >= deadline:
                self.reply_json(202, created)
                return
            for song_id in tuple(pending):
                conn.request("GET", f"/api/sessions/{song_id}")
                with conn.getresponse() as reply:
                    song = json.loads(reply.read())
                if reply.status != 200:
                    self.reply_json(202, created)
                    return
                if song["status"] in TERMINAL:
                    states[song_id] = song
                    pending.remove(song_id)
            if pending:
                self.server.stopping.wait(0.5)
        if not pending:
            created = {**states[created["id"]], "batch": batch, "results": states}
        self.reply_json(status, created)


class Server(ThreadingHTTPServer):
    # Avoid reverse DNS on startup and use one short loop to monitor the native worker.
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stopping = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.set())

    env = dict(os.environ, ACEMUSIC_PYTHON=sys.executable,
               XDG_CONFIG_HOME=str(args.out / "config"), XDG_DATA_HOME=str(args.out / "data"),
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    with Server(("127.0.0.1", args.port), Handler) as server:
        server.timeout = 0.5
        server.stopping = stopping
        with socket.socket() as port:
            port.bind(("127.0.0.1", 0))
            server.native_port = port.getsockname()[1]
        child = subprocess.Popen([
            args.binary, "serve", "--port", str(server.native_port), "--models", args.models,
            "--out", args.out, "--backend", "mlx", "--lm-backend", "mlx", "--bits", "4",
        ], env=env)
        try:
            while not stopping.is_set() and child.poll() is None:
                server.handle_request()
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        return 0 if stopping.is_set() else (child.returncode or 1)


if __name__ == "__main__":
    raise SystemExit(main())

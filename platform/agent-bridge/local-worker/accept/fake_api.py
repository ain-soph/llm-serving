#!/usr/bin/python3
"""A scripted stand-in for llama-swap, for the offline policy tests (accept/policy_test.sh; no model, no GPU).

  fake_api.py SCRIPT.json LOG.jsonl      (prints its port on the first stdout line)

SCRIPT.json: {"steps": [STEP, ...]}. The reply to a model call is the step whose index is the number of tool results
already in the conversation: {"bash": "command"} (Claude Code Bash / Codex exec_command), {"write": {"file_path": ..,
"content": ..}} (Claude Code Write), {"sleep": S} (answer after S seconds with the next step), or {"text": ".."} (final
answer). Speaks /v1/messages (Anthropic SSE or JSON) and /v1/responses (OpenAI Responses SSE), plus the llama-swap
calls `run` makes (/running, /upstream/<id>/<check>, /api/models/unload|resume). Every request is logged.
"""
import json
import socketserver
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler

SCRIPT_FILE, LOG = sys.argv[1], sys.argv[2]   # the script is read on every call (a test may write it after the start)


def log(rec):
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def step_for(n):
    with open(SCRIPT_FILE) as f:
        SCRIPT = json.load(f)["steps"]
    s = SCRIPT[min(n, len(SCRIPT) - 1)]
    if "sleep" in s:
        time.sleep(s["sleep"])
        s = SCRIPT[min(n + 1, len(SCRIPT) - 1)]
    return s


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def sse(self, events):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for name, data in events:
            chunk = (f"event: {name}\n" if name else "") + f"data: {json.dumps(data)}\n\n"
            b = chunk.encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b))
        self.wfile.write(b"0\r\n\r\n")

    def do_GET(self):
        log({"method": "GET", "path": self.path, "auth": self.headers.get("Authorization", "")[:12]})
        if self.path.startswith("/running"):
            return self.send_json({"running": []})
        if self.path.startswith("/upstream/"):
            return self.send_json({"status": "ok"})
        if self.path.startswith("/v1/models"):
            return self.send_json({"data": [{"id": "qwen4-35b-a3b", "object": "model"}]})
        self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        path = self.path.split("?")[0]
        rec = {"method": "POST", "path": path, "model": body.get("model"),
               "auth": self.headers.get("Authorization", "")[:12],
               "sampling": {k: body[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty")
                            if k in body},
               "tools": sorted(t.get("name") or t.get("type", "") for t in body.get("tools") or [])}
        log(rec)
        if path.startswith("/api/models/"):
            return self.send_json({"ok": True})
        if path == "/v1/messages/count_tokens":
            return self.send_json({"input_tokens": 100})
        if path == "/v1/messages":
            return self.anthropic(body)
        if path == "/v1/responses":
            return self.openai_responses(body)
        self.send_json({"error": "not found"}, 404)

    def anthropic(self, body):
        done = sum(1 for m in body.get("messages", []) if isinstance(m.get("content"), list)
                   for c in m["content"] if isinstance(c, dict) and c.get("type") == "tool_result")
        s = step_for(done)
        mid = "msg_" + uuid.uuid4().hex[:12]
        if "text" in s:
            block, stop = {"type": "text", "text": s["text"]}, "end_turn"
        elif "write" in s:
            block, stop = {"type": "tool_use", "id": "tu_" + uuid.uuid4().hex[:8], "name": "Write", "input": s["write"]}, "tool_use"
        else:
            block, stop = {"type": "tool_use", "id": "tu_" + uuid.uuid4().hex[:8], "name": "Bash",
                           "input": {"command": s["bash"], "description": "step"}}, "tool_use"
        usage = {"input_tokens": 100, "output_tokens": 10}
        if not body.get("stream"):
            return self.send_json({"id": mid, "type": "message", "role": "assistant", "model": body.get("model"),
                                   "content": [block], "stop_reason": stop, "usage": usage})
        start = dict(block)
        ev = [("message_start", {"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": body.get("model"), "content": [],
            "stop_reason": None, "usage": usage}})]
        if block["type"] == "text":
            start["text"] = ""
            ev += [("content_block_start", {"type": "content_block_start", "index": 0, "content_block": start}),
                   ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                            "delta": {"type": "text_delta", "text": block["text"]}})]
        else:
            start["input"] = {}
            ev += [("content_block_start", {"type": "content_block_start", "index": 0, "content_block": start}),
                   ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {
                       "type": "input_json_delta", "partial_json": json.dumps(block["input"])}})]
        ev += [("content_block_stop", {"type": "content_block_stop", "index": 0}),
               ("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 10}}),
               ("message_stop", {"type": "message_stop"})]
        self.sse(ev)

    def openai_responses(self, body):
        items = body.get("input") if isinstance(body.get("input"), list) else []
        done = sum(1 for i in items if isinstance(i, dict) and i.get("type") == "function_call_output")
        s = step_for(done)
        rid = "resp_" + uuid.uuid4().hex[:12]
        if "text" in s:
            item = {"type": "message", "id": "msg_" + uuid.uuid4().hex[:8], "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": s["text"], "annotations": []}]}
        else:
            cmd = s.get("bash") or "true"
            item = {"type": "function_call", "id": "fc_" + uuid.uuid4().hex[:8], "call_id": "call_" + uuid.uuid4().hex[:8],
                    "name": "exec_command", "arguments": json.dumps({"cmd": cmd}), "status": "completed"}
        resp = {"id": rid, "object": "response", "status": "completed", "model": body.get("model"), "output": [item],
                "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
                          "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}}
        self.sse([("response.created", {"type": "response.created", "response": dict(resp, status="in_progress", output=[])}),
                  ("response.output_item.added", {"type": "response.output_item.added", "output_index": 0, "item": item}),
                  ("response.output_item.done", {"type": "response.output_item.done", "output_index": 0, "item": item}),
                  ("response.completed", {"type": "response.completed", "response": resp})])


class S(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    srv = S(("127.0.0.1", 0), H)
    print(srv.server_address[1], flush=True)
    srv.serve_forever()

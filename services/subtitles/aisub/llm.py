"""OpenAI-compatible chat client (llama-swap gateway or a direct Strata server) plus the numbered-line protocol:
the model gets `[n] text` lines and must answer with the same numbers; code-block wrapping is removed before parsing."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request


class LLMError(Exception):
    pass


class Unavailable(Exception):
    """The model service is down or paused (gpu-lock pauses llama-swap while agents hold the GPU, a server is gone).
    Not an LLMError on purpose: callers that degrade on model errors must not degrade on this; the job is retried
    later instead."""


class Chat:
    def __init__(self, base_url, model, api_key=None, timeout=900, retries=6, cache_path=None, log=print,
                 thinking=False):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.retries = retries
        self.log = log
        self.thinking = thinking
        self.cache_path = cache_path
        self._cache = {}
        self._lock = threading.Lock()
        self.stats = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0, "cache_hits": 0}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        self._cache[r["k"]] = r["v"]
                    except Exception:
                        pass

    def complete(self, messages, temperature=0.3, max_tokens=8192, use_cache=True, **extra):
        body = {"model": self.model, "messages": messages, "temperature": temperature, "top_p": 0.8, "top_k": 20,
                "presence_penalty": 0.0, "max_tokens": max_tokens, "stream": False,
                "chat_template_kwargs": {"enable_thinking": bool(self.thinking)}}
        body.update(extra)
        key = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if use_cache and key in self._cache:
            self.stats["cache_hits"] += 1
            return self._cache[key]
        data = json.dumps(body, ensure_ascii=False).encode()
        hdr = {"Content-Type": "application/json"}
        if self.api_key:
            hdr["Authorization"] = f"Bearer {self.api_key}"
        delay = 10
        down = False
        for attempt in range(1, self.retries + 1):
            t0 = time.time()
            try:
                req = urllib.request.Request(f"{self.base_url}/v1/chat/completions", data=data, headers=hdr)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    resp = json.loads(r.read().decode("utf-8"))
                msg = resp["choices"][0]["message"]
                text = msg.get("content") or ""
                u = resp.get("usage") or {}
                with self._lock:
                    self.stats["requests"] += 1
                    self.stats["prompt_tokens"] += u.get("prompt_tokens", 0)
                    self.stats["completion_tokens"] += u.get("completion_tokens", 0)
                    self.stats["seconds"] += time.time() - t0
                    if self.cache_path:
                        self._cache[key] = text
                        with open(self.cache_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps({"k": key, "v": text}, ensure_ascii=False) + "\n")
                return text
            except urllib.error.HTTPError as e:
                msg = f"HTTP {e.code}: {' '.join(e.read().decode(errors='replace').split())[:300]}"
                if (e.code == 503 and "paused" in msg) or e.code in (401, 403):
                    raise Unavailable(msg)     # paused, or a wrong/missing API key: a deployment problem, not the task's
                if e.code in (400, 404, 413, 422):
                    raise LLMError(msg)
                down = e.code in (502, 503, 504)
            except Exception as e:     # connection refused while a model swaps / llama-swap restarts, timeouts
                msg = " ".join(repr(e).split())[:300]
                down = True
            self.log(f"llm attempt {attempt}/{self.retries} failed: {msg}; retry in {delay} s")
            if attempt < self.retries:
                time.sleep(delay)
                delay = min(delay * 2, 300)
        raise (Unavailable if down else LLMError)(msg)


FENCE = re.compile(r"```[^\n]*\n(.*?)(?:```|\Z)", re.S)
NUM = re.compile(r"^\s*\[(\d+)\]\s?(.*?)\s*$")


def strip_fence(text: str) -> str:
    """Content of the last fenced code block (the prompt asks for one); the whole text when there is none."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    blocks = FENCE.findall(text)
    return blocks[-1] if blocks else text


def parse_numbered(text: str) -> dict[int, str]:
    """`[n] text` lines -> {n: text}. A line without a number continues the previous one. A repeated number keeps
    the first occurrence (and is reported by the caller as a count mismatch when it matters)."""
    out, last = {}, None
    for line in strip_fence(text).splitlines():
        m = NUM.match(line)
        if m:
            n = int(m.group(1))
            if n in out:
                last = None
                continue
            out[n] = m.group(2).strip()
            last = n
        elif last is not None and line.strip():
            out[last] = (out[last] + " " + line.strip()).strip()
    return out

"""Image prompt enhancement after the resident chat model became qwen4-35b-a3b (2026-12-13).

- The chat-model rewrite (Qwen-Image prompt_enhance=llm / qwen-image-2.1-turbo-pe, MiniMax-H3-Image prompt_enhance=llm)
  goes to the resident qwen4-35b-a3b, not the archived qwen3.8-flash-next.
- A llama-swap model of the capacity router: making room for minimax-h3-image-pe-expander never unloads the
  minimax-h3-image-pe entry whose request waits for the expansion (evict_cost 101 > the resident's 100).
- The plain minimax-h3-image entry refuses prompt_enhance=official (it would be the entry unloaded for the expander).

Run: .venv/bin/python -m unittest tests.test_image_prompt_enhance
"""
import importlib.util
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
LSW = ROOT / "platform/llama-swap"
QWEN_IMAGE = ROOT / "services/image/qwen-image/server.py"
H3_IMAGE = ROOT / "services/image/h3-image-mlx/server.py"
RESIDENT = "qwen4-35b-a3b"
PE, EXPANDER, PLAIN = "minimax-h3-image-pe", "minimax-h3-image-pe-expander", "minimax-h3-image"


def load(path, name, env=None):
    """A fresh copy of a server module (its defaults are read from the environment at import)."""
    saved = dict(os.environ)
    try:
        for key, value in (env or {}).items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        os.environ.clear()
        os.environ.update(saved)


def lsw_models():
    """{model id: (capacities.gpu, evict_cost)} of every entry with a numeric capacity (config.yaml + conf.d)."""
    out = {}
    for f in [LSW / "config.yaml", *sorted((LSW / "conf.d").glob("*.yaml"))]:
        for mid, entry in ((yaml.safe_load(f.read_text()) or {}).get("models") or {}).items():
            gpu = (entry.get("capacities") or {}).get("gpu")
            if isinstance(gpu, int):
                out[mid] = (gpu, entry.get("evict_cost", 0))
    return out


def pool_mb():
    try:
        return int(subprocess.run([str(ROOT / "bin/gpu-pool")], capture_output=True, text=True, timeout=10).stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 82032      # docs/models.md section 1


def eviction_sets(models, pool, loaded, new):
    """The sets llama-swap's capacity router may unload to load `new`: least summed evict_cost, then fewest models
    (reports/gpu-lock-budget-admission.md; the id tie-break is left open, so every tied set is returned)."""
    used = sum(models[m][0] for m in loaded)
    if used + models[new][0] <= pool:
        return [()]
    best, out = None, []
    for n in range(1, len(loaded) + 1):
        for subset in itertools.combinations(sorted(loaded), n):
            if used - sum(models[m][0] for m in subset) + models[new][0] > pool:
                continue
            key = (sum(models[m][1] for m in subset), n)
            if best is None or key < best:
                best, out = key, [subset]
            elif key == best:
                out.append(subset)
    return out


class RouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models, cls.pool = lsw_models(), pool_mb()

    def test_pe_entry_costs_more_than_the_resident_chat_model(self):
        """The exact branch: evict_cost(minimax-h3-image-pe) > evict_cost(preloaded resident)."""
        preload = yaml.safe_load((LSW / "config.yaml").read_text())["hooks"]["on_startup"]["preload"]
        self.assertIn(RESIDENT, preload)
        self.assertGreater(self.models[PE][1], self.models[RESIDENT][1])
        # the expander can never sit beside the resident and the image entry: someone has to go
        self.assertGreater(sum(self.models[m][0] for m in (RESIDENT, PE, EXPANDER)), self.pool)

    def test_expander_never_unloads_the_image_entry_waiting_for_it(self):
        """Scenario: a -pe request is in flight next to any chat model and up to two other entries; loading its
        expander must pick an eviction set without the -pe entry (otherwise both wait forever)."""
        chats = [None, RESIDENT, "qwen4-35b-a3b-uncensored", "qwen3.8-flash-next"]
        others = [m for m in ("minimax-h3-image", "qwen-image-2.1-turbo", "qwen-image-2.1-turbo-pe", "z-image-turbo",
                              "audio-analysis", "qwen3-asr-1.7b") if m in self.models]
        checked = 0
        for chat in chats:
            for k in range(3):
                for extra in itertools.combinations(others, k):
                    loaded = {PE, *extra} | ({chat} if chat else set())
                    if sum(self.models[m][0] for m in loaded) > self.pool:
                        continue
                    for subset in eviction_sets(self.models, self.pool, loaded, EXPANDER):
                        self.assertNotIn(PE, subset, f"loaded {sorted(loaded)}: unloads {subset}")
                    checked += 1
        self.assertGreater(checked, 20)
        # the common case: the resident goes, the image entry stays
        self.assertEqual(eviction_sets(self.models, self.pool, {RESIDENT, PE}, EXPANDER), [(RESIDENT,)])

    def test_resident_fits_beside_the_pe_entry_and_a_qwen_image_entry(self):
        """Side effect of 101: an idle -pe entry outranks the resident, so the resident must still fit beside it and
        a Qwen-Image entry that waits on it for a rewrite (the 2026-11-23 cost-150 deadlock with Flash-Next)."""
        for image in ("qwen-image-2.1-turbo-pe", "qwen-image-2.1-turbo", "qwen-image-2.1"):
            self.assertEqual(eviction_sets(self.models, self.pool, {RESIDENT, PE}, image), [()])
            self.assertEqual(eviction_sets(self.models, self.pool, {PE, image}, RESIDENT), [()])


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def capture_chat(reply_content, sent):
    def urlopen(req, timeout=None):
        sent.append(json.loads(req.data))
        return FakeResponse(json.dumps({"choices": [{"message": {"content": reply_content}, "finish_reason": "stop"}],
                                        "usage": {"completion_tokens": 42}}).encode())
    return urlopen


class QwenImageRewriteTests(unittest.TestCase):
    def test_default_rewrite_model_is_the_resident(self):
        """The exact branch: QWEN_IMAGE_LLM_MODEL unset or empty -> qwen4-35b-a3b; set -> that model."""
        self.assertEqual(load(QWEN_IMAGE, "qi_default", {"QWEN_IMAGE_LLM_MODEL": None}).LLM_MODEL, RESIDENT)
        self.assertEqual(load(QWEN_IMAGE, "qi_empty", {"QWEN_IMAGE_LLM_MODEL": ""}).LLM_MODEL, RESIDENT)
        self.assertEqual(load(QWEN_IMAGE, "qi_set", {"QWEN_IMAGE_LLM_MODEL": "other"}).LLM_MODEL, "other")

    def test_llm_rewrite_asks_the_resident(self):
        """Scenario: prompt_enhance=llm sends the official system prompt to qwen4-35b-a3b and parses its JSON."""
        server = load(QWEN_IMAGE, "qi_scenario", {"QWEN_IMAGE_LLM_MODEL": None})
        sent = []
        reply = 'thinking...</think>{"rewritten_prompt": "A red apple on an oak table", "wh_ratio": "4:3"}'
        with tempfile.NamedTemporaryFile("w") as key:
            key.write("k")
            key.flush()
            with patch.object(server, "LLM_KEY_FILE", Path(key.name)), \
                    patch.object(server.urllib.request, "urlopen", capture_chat(reply, sent)):
                self.assertEqual(server.llm_rewrite("apple"), ("A red apple on an oak table", "4:3"))
        self.assertEqual(sent[0]["model"], RESIDENT)
        self.assertEqual(sent[0]["messages"][1]["content"][0]["text"], "apple")

    def test_no_entry_overrides_the_rewrite_model_with_another_one(self):
        text = "\n".join(f.read_text() for f in (LSW / "conf.d").glob("*.yaml"))
        for knob in ("QWEN_IMAGE_LLM_MODEL", "H3_PE_LLM_MODEL"):
            for line in text.splitlines():
                if knob + "=" in line:
                    self.assertIn(knob + "=" + RESIDENT, line)


class H3ImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = load(H3_IMAGE, "h3_default", {"H3_PE_LLM_MODEL": None})

    def test_default_llm_expansion_model_is_the_resident(self):
        self.assertEqual(self.server.PE_LLM_MODEL, RESIDENT)
        self.assertEqual(load(H3_IMAGE, "h3_set", {"H3_PE_LLM_MODEL": "other"}).PE_LLM_MODEL, "other")

    def test_llm_expansion_asks_the_resident(self):
        """Scenario: prompt_enhance=llm sends MiniMax's released T2I prompt to qwen4-35b-a3b."""
        sent = []
        reply = '{"expanded_caption": "A red apple, soft daylight", "aspect_ratio": "4:3"}'
        with tempfile.TemporaryDirectory() as d:
            t2i = Path(d) / "prompt/t2i"
            t2i.mkdir(parents=True)
            (t2i / "request_params.json").write_text(json.dumps({"temperature": 1.0, "top_p": 0.95}))
            (t2i / "system_prompt.txt").write_text("system")
            (t2i / "task_prompt.txt").write_text("Prompt: {}")
            key = Path(d) / "key"
            key.write_text("k")
            with patch.object(self.server, "PE_DIR", Path(d)), patch.object(self.server, "API_KEY_FILE", key), \
                    patch.object(self.server.urllib.request, "urlopen", capture_chat(reply, sent)):
                caption, ratio, info = self.server.expand_prompt("apple", "llm")
        self.assertEqual((caption, ratio, info["attempts"]), ("A red apple, soft daylight", "4:3", 1))
        self.assertEqual(sent[0]["model"], RESIDENT)
        self.assertEqual(sent[0]["messages"][1]["content"], "Prompt: apple")

    def test_request_enhance(self):
        """The exact branch: official only where it is the entry's default."""
        request_enhance, BadRequest = self.server.request_enhance, self.server.BadRequest
        self.assertEqual(request_enhance(None, "official"), "official")
        self.assertEqual(request_enhance("official", "official"), "official")
        self.assertEqual(request_enhance("off", "official"), "off")
        self.assertEqual(request_enhance("llm", "off"), "llm")
        self.assertEqual(request_enhance("", "off"), "off")
        with self.assertRaises(BadRequest):
            request_enhance("official", "off")
        with self.assertRaises(BadRequest):
            request_enhance("official", "llm")

    def test_plain_entry_refuses_official_before_any_expansion(self):
        """Scenario: POST /v1/images/generations with prompt_enhance=official on the plain entry -> 400, and the
        expander is never called (no load request reaches llama-swap)."""
        httpd = self.server.Server(("127.0.0.1", 0), self.server.Handler)
        httpd.models, httpd.model_id, httpd.enhance = "/nonexistent", PLAIN, "off"
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/images/generations"
            body = json.dumps({"prompt": "apple", "size": "512x512", "prompt_enhance": "official"}).encode()
            with patch.object(self.server, "expand_prompt", side_effect=AssertionError("expander called")) as expand, \
                    patch.object(self.server, "run_generation", side_effect=AssertionError("generation ran")):
                with self.assertRaises(urllib.error.HTTPError) as err:
                    urllib.request.urlopen(urllib.request.Request(url, data=body, headers={
                        "Content-Type": "application/json"}), timeout=30)
                self.assertEqual(err.exception.code, 400)
                self.assertIn("minimax-h3-image-pe", err.exception.read().decode())
                err.exception.close()
                expand.assert_not_called()
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()

import importlib.util
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "services/tts/server.py"


def load_server():
    spec = importlib.util.spec_from_file_location("tts_server", SERVER)
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    return server


def engine(server, kind="custom_voice", config=None, max_chars=220):
    e = object.__new__(server.Engine)   # no model load
    e.kind, e.speakers, e.max_chars, e.single = kind, ["narrator", "vivian"], max_chars, None
    if config is not None:
        e.single = config
        e.max_chars = config.get("max_chars") or max_chars
    return e


class SingleVoiceTests(unittest.TestCase):
    def setUp(self):
        self.server = load_server()
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "voice.json"
        self.path.write_text(json.dumps({
            "voice": "Narrator One", "speaker": "Narrator", "max_chars": 80,
            "text_map": [{"pattern": r"\bnarr\b", "replace": "Narr", "ignore_case": True}]}))
        self.cfg = self.server.load_voice_config(str(self.path))
        self.engine = engine(self.server, config=self.cfg)

    def tearDown(self):
        self.dir.cleanup()

    def test_config_normalised(self):
        self.assertEqual((self.cfg["speaker"], self.cfg["language"], self.cfg["instructions"]),
                         ("narrator", "auto", False))

    def test_voice_name_default_and_absent(self):
        for voice in (None, "", "default", "Narrator One", {"id": "Narrator One"}):
            req = {"input": "hello", "voice": voice} if voice is not None else {"input": "hello"}
            opts = self.engine.options(req)
            self.assertEqual((opts["voice"], opts["language"]), ("narrator", "auto"))

    def test_other_voice_rejected(self):
        for voice in ("bogus", "vivian", "narrator", "Narrator one", "serena"):
            with self.assertRaises(self.server.BadRequest):
                self.engine.options({"input": "hello", "voice": voice})

    def test_openai_names_are_aliases(self):
        plain = self.engine.options({"input": "hello", "seed": 5})
        for voice in list(self.server.OPENAI_VOICES) + ["Alloy", " CORAL ", {"id": "coral"}]:
            opts = self.engine.options({"input": "hello", "voice": voice, "seed": 5})
            self.assertEqual(opts, plain)                       # exactly the plain voice: same speaker, no extras
        unseeded = self.engine.options({"input": "hello", "voice": "alloy"})
        self.assertNotIn("seed", unseeded)                      # no seed stays random
        self.assertEqual(self.cfg["voice_aliases"], {k: {} for k in self.server.OPENAI_VOICES})
        for key in ("ref_audio", "ref_text"):                   # an alias does not open cloning
            with self.assertRaises(self.server.BadRequest):
                self.engine.options({"input": "hello", "voice": "alloy", key: "x"})
        with self.assertRaises(self.server.BadRequest):         # nor instructions
            self.engine.options({"input": "hello", "voice": "alloy", "instructions": "happy"})

    def test_voice_aliases_config(self):
        self.path.write_text(json.dumps({"voice": "Narrator One", "speaker": "Narrator",
                                         "voice_aliases": {"Story": {}, "alloy": None}}))
        cfg = self.server.load_voice_config(str(self.path))
        self.assertEqual(set(cfg["voice_aliases"]), set(self.server.OPENAI_VOICES) | {"story"})
        e = engine(self.server, config=cfg)
        self.assertEqual(e.options({"input": "hi", "voice": "STORY"})["voice"], "narrator")
        for bad in ({"x": {"seed": 1}}, {"default": {}}, {" ": {}}, ["alloy"], {"x": 1}):
            self.path.write_text(json.dumps({"voice": "v", "speaker": "s", "voice_aliases": bad}))
            with self.assertRaises(ValueError):
                self.server.load_voice_config(str(self.path))

    def test_alias_defaults_hook(self):
        # per-alias defaults (none allowed in voice.json yet): request values win, absent ones take the default
        cfg = dict(self.cfg, voice_aliases=dict(self.cfg["voice_aliases"], story={"seed": 7, "temperature": 0.5}))
        e = engine(self.server, config=cfg)
        self.assertEqual(e.options({"input": "hi", "voice": "story"})["seed"], 7)
        opts = e.options({"input": "hi", "voice": "story", "seed": 9, "temperature": None})
        self.assertEqual((opts["seed"], opts["temperature"]), (9, 0.5))
        self.assertNotIn("seed", e.options({"input": "hi"}))
        self.assertNotIn("seed", e.options({"input": "hi", "voice": "alloy"}))

    def test_voices_endpoint(self):
        import http.client
        import threading
        e = engine(self.server, config=self.cfg)
        e.refiner, e.ready, e.sr = self.server.Refiner(self.server.parse_refiner(True), self.cfg), True, 24000
        httpd = self.server.Server(("127.0.0.1", 0), self.server.Handler)
        httpd.engine, httpd.model_id = e, "voice-model"
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            c.request("GET", "/v1/audio/voices")
            out = json.loads(c.getresponse().read())
            c.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
        self.assertEqual((out["kind"], out["voices"]), ("single", ["Narrator One"]))
        self.assertEqual(out["openai_voices"], {k: "Narrator One" for k in self.server.OPENAI_VOICES})
        self.assertNotIn("aliases", out)
        self.assertEqual((out["instructions"], out["inline_tags"], out["tags"]), (False, "keep", []))

    def test_voice_config_tags(self):
        base = {"voice": "Narrator One", "speaker": "Narrator"}

        def load(**kw):
            self.path.write_text(json.dumps(dict(base, **kw)))
            return self.server.load_voice_config(str(self.path))
        self.assertEqual(load(tags=["breath", "breath"], inline_tags="canonical")["tags"], ["breath"])
        self.assertEqual(load()["tags"], [])
        for bad in ("breath", ["[breath]"], ["1x"], [3]):
            with self.assertRaises(ValueError):
                load(tags=bad)
        with self.assertRaises(ValueError):
            load(tags=["breath"], inline_tags="drop")

    def test_clone_params_rejected(self):
        for key in ("ref_audio", "ref_text", "ref_speaker"):
            with self.assertRaises(self.server.BadRequest):
                self.engine.options({"input": "hello", key: "x" if key != "ref_speaker" else 0})

    def test_instructions_only_when_enabled(self):
        with self.assertRaises(self.server.BadRequest):
            self.engine.options({"input": "hello", "instructions": "happy"})
        on = engine(self.server, config=dict(self.cfg, instructions=True))
        self.assertEqual(on.options({"input": "hello", "instructions": "happy"})["instruct"], "happy")

    def test_language_forced_and_sampling_passed(self):
        opts = self.engine.options({"input": "hello", "language": "english", "seed": 3, "temperature": 0.7,
                                    "top_p": 0.9, "stream": True, "response_format": "wav"})
        self.assertEqual((opts["language"], opts["seed"], opts["temperature"], opts["top_p"]),
                         ("auto", 3, 0.7, 0.9))
        with self.assertRaises(self.server.BadRequest):
            self.engine.options({"input": "hello", "top_p": 0})

    def test_text_map_and_chunking(self):
        opts = self.engine.options({"input": "NARR said hi. " * 20})
        self.assertTrue(all("Narr said" in p for p in opts["pieces"]))
        self.assertTrue(all(len(p) <= 80 for p in opts["pieces"]))

    def test_bad_config(self):
        self.path.write_text(json.dumps({"voice": "x"}))
        with self.assertRaises(ValueError):
            self.server.load_voice_config(str(self.path))
        self.path.write_text(json.dumps({"voice": "x", "speaker": "y", "extra": 1}))
        with self.assertRaises(ValueError):
            self.server.load_voice_config(str(self.path))


class PunctuationTests(unittest.TestCase):
    def setUp(self):
        self.server = load_server()

    def test_written_to_prosodic(self):
        n = self.server.normalize_punctuation
        self.assertEqual(n("他说——好的、行；可以：真的……对吧？"), "他说，好的，行，可以，真的，对吧？")
        self.assertEqual(n("《书名》和“引号”「括号」"), "书名和引号括号")
        self.assertEqual(n("你好，，。真的！？"), "你好。真的？")
        self.assertEqual(n("等一下……"), "等一下。")
        self.assertEqual(n("Hello, world! It's 10:30, 3.5 yuan."), "Hello，world！It's 10:30，3.5 yuan。")
        self.assertEqual(n("……开头"), "开头")
        self.assertEqual(n("没有标点的句子"), "没有标点的句子")

    def test_clause_split(self):
        n = self.server.normalize_punctuation
        long = "今天天气很好我们一起去公园散步然后去吃饭但是下雨了所以我们就回家看电视了其实也挺好的"
        out = n(long, 12)
        self.assertEqual(out.replace("，", ""), long)
        self.assertGreaterEqual(out.count("，"), 2)
        self.assertEqual(n(long), long)                        # off by default
        self.assertEqual(n("短句然后结束", 12), "短句然后结束")   # short runs untouched

    def test_inline_tags_kept(self):
        n = self.server.normalize_punctuation
        self.assertEqual(n("好的[breath]我们开始吧……"), "好的[breath]我们开始吧。")
        self.assertEqual(n("[laugh]真的吗？[breath]"), "[laugh]真的吗？[breath]")
        self.assertEqual(n("他说：[breath]“好”"), "他说，[breath]好")
        self.assertEqual(n("【注意】和[1]"), "注意，和，1。")          # non-tag brackets still map to pauses
        long = "今天天气很好我们一起去公园散步[breath]然后去吃饭但是下雨了所以我们就回家看电视了其实也挺好的"
        out = n(long, 12)
        self.assertEqual(out.replace("，", ""), long)
        self.assertIn("[breath]", out)
        cut = self.server.split_text("一二三四五六七[breath]八九十" * 2, 10)
        self.assertTrue(all(c.count("[") == c.count("]") for c in cut))
        self.assertEqual("".join(cut), "一二三四五六七[breath]八九十" * 2)

    def test_config_and_options(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "v.json"
            p.write_text(json.dumps({"voice": "V", "speaker": "s", "punctuation": "prosodic", "clause_max_chars": 30}))
            cfg = self.server.load_voice_config(str(p))
            self.assertEqual((cfg["punctuation"], cfg["clause_max_chars"]), ("prosodic", 30))
            opts = engine(self.server, config=cfg).options({"input": "他说：“好的”……"})
            self.assertEqual(opts["pieces"], ["他说，好的。"])
            raw = engine(self.server, config=dict(cfg, punctuation="raw")).options({"input": "他说：“好的”"})
            self.assertEqual(raw["pieces"], ["他说：“好的”"])
            p.write_text(json.dumps({"voice": "V", "speaker": "s", "punctuation": "written"}))
            with self.assertRaises(ValueError):
                self.server.load_voice_config(str(p))


class DurationGuardTests(unittest.TestCase):
    def setUp(self):
        self.server = load_server()
        self.g = dict(self.server.GUARD_DEFAULTS)

    def test_units(self):
        u = self.server.speech_units
        self.assertEqual(u("你好，世界。"), 4)
        self.assertEqual(u("Hello world, 2026年[breath]好"), 5)   # hello, world, 2026, 年, 好; tag not counted

    def test_verdict(self):
        v = lambda s, n: self.server.guard_verdict(s, n, self.g)
        self.assertEqual(v(5.0, 20), 0.0)
        self.assertGreater(v(2.0, 20), 0.0)                 # 0.10 s/unit: early stop
        self.assertEqual(v(0.2, 3), 0.0)                     # below min_units: never "too short"
        self.assertEqual(v(12.0, 20), 0.0)                   # 4 + 0.4 x 20 = 12 s still plausible
        self.assertGreater(v(12.5, 20), 0.0)                 # long silence / runaway

    def test_parse(self):
        self.assertIsNone(self.server.parse_guard(None))
        self.assertEqual(self.server.parse_guard(True), self.g)
        self.assertEqual(self.server.parse_guard({"retries": 1})["retries"], 1)
        for bad in ({"retry": 1}, {"retries": 1.5}, {"min_s_per_unit": -1}, "yes"):
            with self.assertRaises(ValueError):
                self.server.parse_guard(bad)

    def _run(self, lengths, opts=None, guard=None):
        """Fake model: attempt k yields lengths[k] seconds of audio; returns (sent seconds, attempts, retries)."""
        e = engine(self.server)
        e.sr, calls = 10, []

        class R:
            def __init__(self, n):
                self.audio = [0.0] * n

        class M:
            def generate_custom_voice(self, **kw):
                calls.append(kw)
                yield R(int(lengths[len(calls) - 1] * 10))
        e.model = M()
        import queue as q
        out = q.Queue()
        o = dict({"voice": "narrator", "language": "auto", "instruct": None}, **(opts or {}))
        e._guarded_piece(0, 1, "一二三四五六七八九十", o, {}, guard or self.g, out)
        sent = sum(len(out.get()) for _ in range(out.qsize())) / 10
        return sent, len(calls), o.get("guard_retries", 0)

    def test_retry_until_plausible(self):
        self.assertEqual(self._run([0.5, 3.0], {"seed": 1}), (3.0, 2, 1))   # 10 units: 0.5 s is an early stop

    def test_plausible_first_try(self):
        self.assertEqual(self._run([3.0]), (3.0, 1, 0))

    def test_all_implausible_sends_closest(self):
        self.assertEqual(self._run([0.2, 1.0, 0.5]), (1.0, 3, 2))

    def test_greedy_no_retry(self):
        self.assertEqual(self._run([0.5, 3.0], {"temperature": 0}), (0.5, 1, 0))

    def test_config_key(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "v.json"
            p.write_text(json.dumps({"voice": "V", "speaker": "narrator", "duration_guard": True}))
            cfg = self.server.load_voice_config(str(p))
            opts = engine(self.server, config=cfg).options({"input": "你好"})
            self.assertEqual(opts["guard"], self.g)
            p.write_text(json.dumps({"voice": "V", "speaker": "narrator"}))
            opts = engine(self.server, config=self.server.load_voice_config(str(p))).options({"input": "你好"})
            self.assertNotIn("guard", opts)


class InlineTagTests(unittest.TestCase):
    def test_keep_and_drop(self):
        server = load_server()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "v.json"
            for tags, want in ((None, "好啦[breath]晚安"), ("drop", "好啦，晚安")):
                cfg = {"voice": "V", "speaker": "narrator", "punctuation": "prosodic"}
                if tags:
                    cfg["inline_tags"] = tags
                p.write_text(json.dumps(cfg))
                opts = engine(server, config=server.load_voice_config(str(p))).options({"input": "好啦[breath]晚安"})
                self.assertEqual(opts["pieces"], [want])
            p.write_text(json.dumps({"voice": "V", "speaker": "narrator", "inline_tags": "strip"}))
            with self.assertRaises(ValueError):
                server.load_voice_config(str(p))

    def test_canonical_moves_tag_before_punctuation(self):
        server = load_server()
        c = server.canonicalize_tags
        self.assertEqual(c("好啦，[breath]晚安"), "好啦[breath]，晚安")
        self.assertEqual(c("好啦[breath]，晚安"), "好啦[breath]，晚安")
        self.assertEqual(c("Hi [breath] there"), "Hi[breath] there")
        self.assertEqual(c("好啦。 [breath][laugh]晚安"), "好啦[breath][laugh]。 晚安")
        self.assertEqual(c("[breath]好啦"), "[breath]好啦")
        self.assertEqual(c("好啦，[breath]"), "好啦[breath]，")
        self.assertEqual(c("没有标签，照旧。"), "没有标签，照旧。")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "v.json"
            p.write_text(json.dumps({"voice": "V", "speaker": "narrator", "punctuation": "prosodic",
                                     "inline_tags": "canonical"}))
            eng = engine(server, config=server.load_voice_config(str(p)))
            self.assertEqual(eng.options({"input": "好啦：[breath]晚安！"})["pieces"], ["好啦[breath]，晚安！"])
            self.assertEqual(eng.options({"input": "好啦，[breath]晚安"})["pieces"], ["好啦[breath]，晚安"])


class FakeLLM:
    """llama-swap stand-in: GET /running lists `loaded`; chat completions answer with `reply(user text)`;
    `fail` = HTTP 500, `delay` = seconds before answering; requests and headers are recorded."""

    def __init__(self, reply, loaded=("chat",)):
        import http.server
        import threading
        fake = self
        self.reply, self.loaded, self.calls, self.headers = reply, loaded, [], []
        self.fail, self.delay = False, 0.0

        class H(http.server.BaseHTTPRequestHandler):
            def _json(self, obj, status=200):
                body = json.dumps(obj, ensure_ascii=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                fake.headers.append(dict(self.headers))
                self._json({"running": [{"model": m, "state": "ready"} for m in fake.loaded]})

            def do_POST(self):
                import time
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.calls.append(req)
                fake.headers.append(dict(self.headers))
                if fake.delay:
                    time.sleep(fake.delay)
                if fake.fail:
                    return self._json({"error": "boom"}, 500)
                self._json({"choices": [{"message": {"content": fake.reply(req["messages"][-1]["content"])}}]})

            def log_message(self, *a):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class RefinerTests(unittest.TestCase):
    def setUp(self):
        self.server = load_server()
        self.dir = tempfile.TemporaryDirectory()
        d = Path(self.dir.name)
        (d / "ex.jsonl").write_text(json.dumps({"input": "你好，世界。", "output": "你好世界。"}, ensure_ascii=False) + "\n")
        self.ex = str(d / "ex.jsonl")
        self.voice = d / "v.json"

    def tearDown(self):
        self.dir.cleanup()

    def cfg(self, **refiner):
        cfg = {"voice": "V", "speaker": "narrator", "punctuation": "prosodic",
               "text_map": [{"pattern": "narr", "replace": "Narr"}]}
        if refiner:
            cfg["refiner"] = refiner
        self.voice.write_text(json.dumps(cfg, ensure_ascii=False))
        return self.server.load_voice_config(str(self.voice))

    def test_core(self):
        core = self.server.text_core
        self.assertEqual(core("你好，[breath] 世界！～ ok."), core("你好[breath]世界ok"))
        self.assertNotEqual(core("好啦[breath]晚安"), core("[breath]好啦晚安"))        # a moved tag is a change
        self.assertNotEqual(core("好啦[breath]晚安"), core("好啦晚安"))
        self.assertEqual(core("Hello world，3.5 点"), core("Hello, world。3.5点"))
        self.assertNotEqual(core("Hello world"), core("Helloworld"))
        self.assertNotEqual(core("3.5"), core("35"))
        self.assertNotEqual(core("10:30"), core("1030"))
        self.assertNotEqual(core("3.5"), core("3，5"))

    def test_chunks(self):
        chunks = self.server.refine_chunks
        self.assertEqual(chunks("一二。三四。五\n\n六七", 3), ["一二。", "三四。", "五", "\n\n", "六七"])
        self.assertEqual("".join(chunks("甲乙丙。丁戊己。\n庚", 100)), "甲乙丙。丁戊己。\n庚")
        long = "一" * 450                                     # unpunctuated: hard cuts at the limit
        self.assertEqual([len(c) for c in chunks(long, 200)], [200, 200, 50])
        tagged = "一" * 198 + "[breath]" + "二" * 10           # never cut inside a tag
        out = chunks(tagged, 200)
        self.assertEqual("".join(out), tagged)
        self.assertTrue(all(self.server._TAG.sub("", c).count("[") == 0 for c in out))
        self.assertEqual(chunks("前半句，" + "三" * 300, 200)[0], "前半句，")

    def test_rules_default_no_text_map(self):
        cfg = self.cfg()
        self.assertIsNone(cfg["refiner"])
        r = self.server.Refiner(self.server.parse_refiner(True), cfg)
        self.assertEqual(r.methods, ["rules"])
        text, info = r.refine("narr说：“你好”……再见")
        self.assertEqual(text, "narr说，你好，再见")            # text_map stays a synthesis step
        self.assertEqual((info["method"], info["fallback"]), ("rules", None))
        self.assertEqual(r.rules(text), text)                   # re-normalizing refined text changes nothing
        text, info = r.refine("你好", "llm")                    # asked for, not configured
        self.assertEqual((text, info["method"]), ("你好", "rules"))
        self.assertIn("no LLM", info["fallback"])

    def test_config_errors(self):
        for bad in ({"parallel": 17}, {"api_key_file": "/nonexistent/key"}, {"method": "rules"}, {"default": "llm"}, {"default": "magic"}, {"shots": -1}, {"colour": 1},
                    {"model": "chat", "shots": 2}, {"timeout_s": "x"}, {"deadline_s": 0}, {"model": 3}):
            with self.assertRaises(ValueError, msg=str(bad)):
                self.cfg(**bad)
        cfg = self.cfg(model="chat")                            # zero-shot llm, opt-in; default stays rules
        self.assertEqual((cfg["refiner"]["default"], cfg["refiner"]["example_rows"]), ("rules", []))
        Path(self.ex).write_text(json.dumps({"input": "你好", "output": "你们好"}) + "\n")
        with self.assertRaises(ValueError):
            self.cfg(model="chat", examples=self.ex, shots=1)

    def test_llm_accepted_and_fallbacks(self):
        fake = FakeLLM(lambda t: t.replace("，", "").replace("后", "后，"))
        try:
            cfg = self.cfg(default="llm", model="chat", examples=self.ex, shots=1, url=fake.url, chunk_chars=6)
            r = self.server.Refiner(cfg["refiner"], cfg)
            text, info = r.refine("先这样，然后那样。最后，narr。")
            self.assertEqual(text, "先这样然后，那样。最后，narr。")
            self.assertEqual((info["method"], info["chunks"], info["fallback_chunks"], info["fallback"]),
                             ("llm", 4, 0, None))     # over-long sentences are cut at clause marks
            req = fake.calls[0]
            self.assertEqual((req["model"], req["temperature"], req["chat_template_kwargs"]["enable_thinking"]),
                             ("chat", 0, False))
            self.assertEqual([m["role"] for m in req["messages"]], ["system", "user", "assistant", "user"])
            fake.reply = lambda t: t + "呀"                 # changed characters -> rules text, method rules
            text, info = r.refine("先这样，然后那样。")
            self.assertEqual((text, info["method"], info["fallback_chunks"], info["fallback"]),
                             ("先这样，然后那样。", "rules", 2, "llm changed the text"))
            fake.reply = lambda t: t.replace("[breath]", "")  # a dropped tag is a change
            self.assertEqual(r.refine("好啦[breath]晚安")[1]["fallback"], "llm changed the text")
            fake.reply = lambda t: "[breath]" + t.replace("[breath]", "")   # so is a moved tag
            self.assertEqual(r.refine("好啦[breath]晚安")[1]["fallback"], "llm changed the text")
            fake.reply = lambda t: t.replace(" ", "")          # Latin words glued -> change
            fake.reply = lambda t: t                          # a hard cut at a space keeps the space
            self.assertEqual(r.refine("Hello world")[0], "Hello world")
            fake.reply = lambda t: t.replace(" ", "")          # used by `wide` below (gluing Latin words)
            wide = self.server.Refiner(dict(cfg["refiner"], chunk_chars=200), cfg)
            self.assertEqual(wide.refine("Hello world again")[1]["fallback"], "llm changed the text")
            fake.loaded = ()                                   # never asks llama-swap for a load
            n = len(fake.calls)
            text, info = r.refine("先这样，然后那样。")
            self.assertEqual((text, info["method"], info["fallback"], len(fake.calls)),
                             ("先这样，然后那样。", "rules", "llm not loaded (chat)", n))
        finally:
            fake.close()

    def test_llm_zero_shot_partial_and_failure_stop(self):
        fake = FakeLLM(lambda t: t)
        try:
            cfg = self.cfg(model="chat", url=fake.url, chunk_chars=4, parallel=1)
            r = self.server.Refiner(cfg["refiner"], cfg)
            self.assertEqual(r.refine("一二三。")[1]["method"], "rules")      # default rules: no call
            self.assertEqual(len(fake.calls), 0)
            text, info = r.refine("一二三。四五六。", "llm")
            self.assertEqual((text, info["method"], info["chunks"]), ("一二三。四五六。", "llm", 2))
            self.assertEqual([m["role"] for m in fake.calls[0]["messages"]], ["system", "user"])
            fake.reply = lambda t: t if t.startswith("一") else t + "呀"      # one chunk fails, one is kept
            info = r.refine("一二三。四五六。", "llm")[1]
            self.assertEqual((info["method"], info["fallback_chunks"]), ("llm", 1))
            fake.fail, n = True, len(fake.calls)                            # HTTP error: later chunks skipped
            text, info = r.refine("一二三。四五六。七八九。", "llm")
            self.assertEqual((text, info["method"], info["fallback_chunks"], len(fake.calls) - n),
                             ("一二三。四五六。七八九。", "rules", 3, 1))
            self.assertIn("llm request failed", info["fallback"])
        finally:
            fake.close()

    def test_deadline_and_api_key_file(self):
        import time
        fake = FakeLLM(lambda t: t)
        try:
            key = Path(self.dir.name) / "key"
            key.write_text("sekrit\n")
            cfg = self.cfg(model="chat", url=fake.url, api_key_file=str(key), timeout_s=5, deadline_s=1.0,
                           chunk_chars=4, parallel=2)
            r = self.server.Refiner(cfg["refiner"], cfg)
            r.refine("一二三。", "llm")
            self.assertTrue(all(h.get("Authorization") == "Bearer sekrit" for h in fake.headers))
            fake.delay = 3.0
            t0 = time.time()
            text, info = r.refine("一二三。四五六。七八九。", "llm")
            self.assertLess(time.time() - t0, 2.9)
            self.assertEqual((text, info["method"], info["fallback_chunks"]), ("一二三。四五六。七八九。", "rules", 3))
        finally:
            fake.close()

    def test_http_refine(self):
        import http.client
        import threading
        s = self.server
        fake = FakeLLM(lambda t: t)
        cfg = self.cfg(model="chat", url=fake.url)
        cfg["inline_tags"] = "drop"
        e = engine(s, config=cfg)
        e.refiner, e.ready, e.sr = s.Refiner(cfg["refiner"], cfg), True, 24000
        httpd = s.Server(("127.0.0.1", 0), s.Handler)
        httpd.engine, httpd.model_id = e, "voice-model"
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            def call(method, path, body=None):
                c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
                c.request(method, path, json.dumps(body) if body is not None else None,
                          {"Content-Type": "application/json"})
                r = c.getresponse()
                try:
                    return r.status, json.loads(r.read())
                finally:
                    c.close()
            status, out = call("POST", "/v1/audio/speech",
                               {"model": "voice-model", "input": "narr：好啦[breath]晚安", "refine_only": True})
            self.assertEqual(status, 200)
            self.assertEqual((out["object"], out["refined"], out["method"]),
                             ("audio.speech.refined", "narr，好啦[breath]晚安", "rules"))
            self.assertIn("note", out)
            self.assertEqual(call("POST", "/v1/audio/speech", {"input": "x", "refine_only": True,
                                                               "refine_method": "gpt"})[0], 400)
            self.assertEqual(call("POST", "/v1/audio/speech", {"input": " ", "refine_only": True})[0], 400)
            for flag in ("refine_only", "refine"):                           # only JSON booleans
                for bad in ("false", 1, 0):
                    self.assertEqual(call("POST", "/v1/audio/speech", {"input": "x", flag: bad})[0], 400)
            spoken = []                                                      # refine: true -> refined text is synthesized
            orig = s.Handler._speech
            s.Handler._speech = lambda h, opts, fmt, sse: (spoken.append(opts), h._send(200, "application/json", {}))
            try:
                fake.reply = lambda t: t.replace("天气不错", "天气不错，")
                self.assertEqual(call("POST", "/v1/audio/speech", {"input": "今天天气不错我们走吧", "refine": True,
                                                                   "refine_method": "llm"})[0], 200)
                self.assertEqual(len(fake.calls), 1)
                self.assertIn("今天天气不错，我们走吧", json.dumps(spoken[0], ensure_ascii=False))
            finally:
                s.Handler._speech = orig
                fake.calls.clear()
            e.ready = False                                                  # refine: true checks readiness first
            self.assertEqual(call("POST", "/v1/audio/speech", {"input": "你好", "refine": True,
                                                               "refine_method": "llm"})[0], 503)
            self.assertEqual(fake.calls, [])
            status, out = call("GET", "/v1/audio/voices")
            self.assertEqual(out["refine"], {"default": "rules", "breath": False, "methods": ["rules", "llm"]})
            self.assertEqual(call("POST", "/v1/audio/speech", {"input": "x", "refine_only": True,   # tags dropped
                                                               "refine_breath": True})[0], 400)
            self.assertEqual(call("POST", "/v1/audio/speech", {"input": "x", "refine_only": True,
                                                               "refine_breath": "yes"})[0], 400)
            self.assertEqual(call("POST", "/v1/audio/speech", {"input": "x", "refine_breath": True})[0], 400)
            e.single = dict(cfg, inline_tags="canonical")
            status, out = call("POST", "/v1/audio/speech", {"input": "一二三四五六七八九十，一二三四五六七八九十，好。",
                                                            "refine_only": True, "refine_breath": True})
            self.assertEqual((status, out["refined"], out["breaths_added"]),
                             (200, "一二三四五六七八九十，一二三四五六七八九十[breath]，好。", 1))
            e.single, e.refiner = None, None                                 # multi-voice models: 400
            self.assertEqual(call("POST", "/v1/audio/speech", {"input": "x", "refine_only": True})[0], 400)
        finally:
            httpd.shutdown()
            httpd.server_close()
            fake.close()


class BreathTests(unittest.TestCase):
    def setUp(self):
        self.server = load_server()

    def test_insert_breaths(self):
        ins = self.server.insert_breaths
        ten = "一二三四五六七八九十"
        self.assertEqual(ins(f"{ten}，{ten}，{ten}，{ten}。", 20),
                         (f"{ten}，{ten}[breath]，{ten}，{ten}。", 1))            # resets, 2nd chance at 40 = end
        self.assertEqual(ins(f"{ten}，{ten}，{ten}，{ten}，好。", 20)[1], 2)
        self.assertEqual(ins(f"{ten}{ten}，", 20), (f"{ten}{ten}，", 0))          # nothing spoken after the mark
        self.assertEqual(ins(f"{ten}，{ten}[laugh]，好", 20), (f"{ten}，{ten}[laugh]，好", 0))  # a tag is there
        self.assertEqual(ins(f"{ten}，{ten}，，好", 20), (f"{ten}，{ten}[breath]，，好", 1))
        self.assertEqual(ins(f"{ten}[breath]{ten}，好", 20), (f"{ten}[breath]{ten}，好", 0))   # existing breath counts
        self.assertEqual(ins("hello world foo bar，好", 4), ("hello world foo bar[breath]，好", 1))  # Latin words
        text = f"{ten}，{ten}，{ten}，{ten}，{ten}，好。"
        out, n = ins(text, 20)
        self.assertEqual(out.replace("[breath]", ""), text)
        self.assertEqual(n, out.count("[breath]"))

    def test_refiner_breath_option_and_llm_check(self):
        s = self.server
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        v = Path(d.name) / "v.json"
        ten = "一二三四五六七八九十"
        v.write_text(json.dumps({"voice": "V", "speaker": "narrator", "punctuation": "prosodic", "inline_tags": "drop",
                                 "refiner": {"breath": True}}))
        with self.assertRaises(ValueError):                                  # breath with dropped tags
            s.load_voice_config(str(v))
        for bad in ({"breath": "yes"}, {"breath_min_units": 0}):
            v.write_text(json.dumps({"voice": "V", "speaker": "narrator", "refiner": bad}))
            with self.assertRaises(ValueError):
                s.load_voice_config(str(v))
        fake = FakeLLM(lambda t: t.replace("十一", "十，一"))
        self.addCleanup(fake.close)
        v.write_text(json.dumps({"voice": "V", "speaker": "narrator", "punctuation": "prosodic",
                                 "inline_tags": "canonical", "refiner": {"model": "chat", "url": fake.url}}))
        cfg = s.load_voice_config(str(v))
        self.assertFalse(cfg["refiner"]["breath"])                           # off by default
        r = s.Refiner(cfg["refiner"], cfg)
        raw = f"{ten}{ten}{ten}{ten}。"
        self.assertEqual(r.refine(raw, "llm")[0], f"{ten}，{ten}，{ten}，{ten}。")
        text, info = r.refine(raw, "llm", True)
        self.assertEqual((text, info["method"], info["breaths_added"]),
                         (f"{ten}，{ten}[breath]，{ten}，{ten}。", "llm", 1))
        self.assertNotIn("breath", fake.calls[-1]["messages"][0]["content"].replace("[breath]", ""))
        fake.reply = lambda t: t.replace("十一", "十[breath]，一")                # the LLM may not add tags itself
        text, info = r.refine(raw, "llm", True)
        self.assertEqual((text, info["fallback"]), (raw, "llm changed the text"))
        on = s.Refiner(dict(cfg["refiner"], breath=True), cfg)                 # config default on, request off
        self.assertEqual(on.refine(f"{ten}，{ten}，好", "rules")[1]["breaths_added"], 1)
        self.assertNotIn("breaths_added", on.refine(f"{ten}，{ten}，好", "rules", False)[1])


class RefinerModelSelectionTests(unittest.TestCase):
    """2026-12-13: refiner.model named an on-demand chat model that was later archived, so refine_method=llm quietly
    answered with the rules. The refiner calls only the model voice.json names, and only while llama-swap lists it
    ready (it never asks for a load); the fallback reason names the model so a stale config is visible."""
    RESIDENT, OTHER = "qwen4-35b-a3b", "qwen3.8-flash-next"

    def setUp(self):
        self.server = load_server()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.key = Path(self.dir.name) / "key"
        self.key.write_text("k\n")

    def voice(self, url, model=RESIDENT, **extra):
        v = Path(self.dir.name) / "voice.json"
        v.write_text(json.dumps({"voice": "V", "speaker": "narrator", "punctuation": "prosodic", "inline_tags": "drop",
                                 "refiner": {"default": "rules", "model": model, "api_key_file": str(self.key),
                                             "url": url, **extra}}))
        return self.server.load_voice_config(str(v))

    def fake(self, loaded, reply=lambda t: t.replace("不错", "不错，")):
        f = FakeLLM(reply, loaded=loaded)
        self.addCleanup(f.close)
        return f

    def test_unit_model_from_voice_json_and_ready_check(self):
        import time
        fake = self.fake(("embeddinggemma-2", self.RESIDENT))
        cfg = self.voice(fake.url)
        self.assertEqual(cfg["refiner"]["model"], self.RESIDENT)
        r = self.server.Refiner(cfg["refiner"], cfg)
        self.assertEqual(r.methods, ["rules", "llm"])
        dl = time.time() + 5
        self.assertIsNone(r._llm_unavailable(dl))                            # named model listed ready: use it
        fake.loaded = ("embeddinggemma-2", self.OTHER)                       # another chat model ready: not ours
        self.assertEqual(r._llm_unavailable(dl), f"llm not loaded ({self.RESIDENT})")
        fake.loaded = ()
        self.assertEqual(r._llm_unavailable(dl), f"llm not loaded ({self.RESIDENT})")
        stale = self.server.Refiner(self.voice(fake.url, model=self.OTHER)["refiner"], cfg)
        fake.loaded = ("embeddinggemma-2", self.RESIDENT)                    # the bug: a config naming a gone model
        self.assertEqual(stale._llm_unavailable(dl), f"llm not loaded ({self.OTHER})")
        self.assertEqual([h for h in fake.headers if "Authorization" not in h], [])
        self.assertEqual(fake.calls, [])                                     # status checks only, no chat call

    def test_unit_starting_model_is_not_ready(self):
        import http.server
        import threading
        import time

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps({"running": [{"model": RefinerModelSelectionTests.RESIDENT,
                                                "state": "starting"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        cfg = self.voice(f"http://127.0.0.1:{httpd.server_address[1]}")
        r = self.server.Refiner(cfg["refiner"], cfg)
        self.assertEqual(r._llm_unavailable(time.time() + 5), f"llm not loaded ({self.RESIDENT})")

    def test_fallback_when_named_model_absent(self):
        fake = self.fake(("embeddinggemma-2", self.OTHER))
        cfg = self.voice(fake.url)
        text, info = self.server.Refiner(cfg["refiner"], cfg).refine("今天天气不错我们走吧", "llm")
        self.assertEqual((text, info["method"], info["fallback"]),
                         ("今天天气不错我们走吧", "rules", f"llm not loaded ({self.RESIDENT})"))
        self.assertEqual(fake.calls, [])

    def test_scenario_http_refine_llm_with_resident_model(self):
        import http.client
        import threading
        s = self.server
        fake = self.fake(("embeddinggemma-2", self.RESIDENT))
        cfg = self.voice(fake.url)
        e = engine(s, config=cfg)
        e.refiner, e.ready, e.sr = s.Refiner(cfg["refiner"], cfg), True, 24000
        httpd = s.Server(("127.0.0.1", 0), s.Handler)
        httpd.engine, httpd.model_id = e, "voice-model"
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def call(body):
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            c.request("POST", "/v1/audio/speech", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            try:
                return r.status, json.loads(r.read())
            finally:
                c.close()
        status, out = call({"model": "voice-model", "input": "今天天气不错我们走吧", "refine_only": True,
                            "refine_method": "llm"})
        self.assertEqual((status, out["method"], out["fallback"], out["refined"]),
                         (200, "llm", None, "今天天气不错，我们走吧"))
        req = fake.calls[-1]
        self.assertEqual((req["model"], req["temperature"], req["chat_template_kwargs"]), (self.RESIDENT, 0,
                                                                                         {"enable_thinking": False}))
        self.assertTrue(all(h.get("Authorization") == "Bearer k" for h in fake.headers))
        spoken, orig = [], s.Handler._speech                                # refine: true synthesizes the LLM text
        s.Handler._speech = lambda h, opts, fmt, sse: (spoken.append(opts), h._send(200, "application/json", {}))
        try:
            self.assertEqual(call({"input": "今天天气不错我们走吧", "refine": True, "refine_method": "llm"})[0], 200)
        finally:
            s.Handler._speech = orig
        self.assertIn("今天天气不错，我们走吧", json.dumps(spoken[0], ensure_ascii=False))
        fake.loaded, n = ("embeddinggemma-2",), len(fake.calls)               # resident swapped out: rules, no load
        status, out = call({"input": "今天天气不错我们走吧", "refine_only": True, "refine_method": "llm"})
        self.assertEqual((out["method"], out["fallback"], len(fake.calls)),
                         ("rules", f"llm not loaded ({self.RESIDENT})", n))

    def test_deployed_voice_configs_name_a_resident_model(self):
        # Every --voice-config a llama-swap entry passes (private fragments; none in a public checkout) whose refiner
        # has an LLM must name a model llama-swap preloads: the refiner never loads one, so an on-demand or retired
        # model would make refine_method=llm fall back to the rules without an error.
        conf = Path(__file__).resolve().parents[1] / "platform/llama-swap"
        m = re.search(r"preload:\s*\n((?:[ \t]+-[^\n]*\n)+)", (conf / "config.yaml").read_text())
        preload = set(re.findall(r'-\s*"?([\w.\-]+)"?', m.group(1))) if m else set()
        models = os.environ.get("LLM_MODELS") or str(Path.home() / "models")
        checked, bad = 0, []
        for f in sorted((conf / "conf.d").glob("*.yaml")):
            for path in re.findall(r"--voice-config (\$\{env\.LLM_MODELS\}/\S+\.json)", f.read_text()):
                p = Path(path.replace("${env.LLM_MODELS}", models))
                if not p.is_file():
                    continue
                refiner = (json.loads(p.read_text(encoding="utf-8")).get("refiner") or {})
                if isinstance(refiner, dict) and refiner.get("model"):
                    checked += 1
                    if refiner["model"] not in preload:
                        bad.append(f"{p}: {refiner['model']}")
        if not checked:
            self.skipTest("no deployed voice config with an LLM refiner")
        self.assertTrue(preload)
        self.assertEqual(bad, [])


class MultiVoiceUnchangedTests(unittest.TestCase):
    def test_custom_voice_and_top_p(self):
        server = load_server()
        e = engine(server)
        opts = server.Engine.options(e, {"input": "hello", "voice": "alloy", "top_p": 0.8})
        self.assertEqual((opts["voice"], opts["top_p"], opts["language"]), ("vivian", 0.8, "auto"))
        with self.assertRaises(server.BadRequest):
            server.Engine.options(e, {"input": "hello", "voice": "nobody"})

    def test_openai_names_other_kinds(self):
        server = load_server()
        self.assertEqual(server.OPENAI_VOICES["coral"], "vivian")
        e = engine(server)                                          # custom_voice: mapped onto presets
        self.assertEqual(e.options({"input": "hi", "voice": "coral"})["voice"], "vivian")
        with self.assertRaises(server.BadRequest):                  # "onyx" -> uncle_fu, not a speaker here
            e.options({"input": "hi", "voice": "onyx"})
        d = engine(server, kind="fish_drama3")                      # Drama 3: OpenAI names = model's choice
        d.prompts = {}
        opts = d.options({"input": "hi", "voice": "alloy"})
        self.assertIsNone(opts["ref_audio"])
        with self.assertRaises(server.BadRequest):
            d.options({"input": "hi", "voice": "bogus"})
        c = engine(server, kind="cosyvoice3")                       # CosyVoice3: OpenAI names = first voice
        c.speakers, c.prompts = ["zh"], {"zh": ("audio", "text")}
        self.assertEqual(c.options({"input": "hi", "voice": "alloy"})["ref_audio"], "audio")


if __name__ == "__main__":
    unittest.main()


class NormalizeIntegrationTests(unittest.TestCase):
    """textnorm in single-voice mode: default on, `normalize: false` per request / in the config, refine shows the
    spoken form with hints, synthesis never passes hint markup to the model."""

    def setUp(self):
        self.server = load_server()
        self.dir = tempfile.TemporaryDirectory()
        self.voice = Path(self.dir.name) / "v.json"

    def tearDown(self):
        self.dir.cleanup()

    def cfg(self, **extra):
        self.voice.write_text(json.dumps({"voice": "V", "speaker": "narrator", "punctuation": "prosodic",
                                          "inline_tags": "canonical", "max_chars": 80, **extra}, ensure_ascii=False))
        return self.server.load_voice_config(str(self.voice))

    def pieces(self, cfg, **req):
        return engine(self.server, config=cfg).options({"input": "x", **req})["pieces"]

    def test_default_on_and_request_off(self):
        cfg = self.cfg()
        self.assertTrue(cfg["normalize"])
        text = "别为了凑数，共 8 个文件，用 LoRA 跑 12–20 条，见 /a/b_c.txt。"
        joined = "".join(self.pieces(cfg, input=text))
        self.assertIn("位了", joined)
        self.assertIn("八个文件", joined)
        self.assertIn("十二到二十条", joined)
        self.assertIn("斜杠a斜杠b下划线c点T X T", joined)
        self.assertNotIn("{", joined)
        raw = "".join(self.pieces(cfg, input=text, normalize=False))
        self.assertIn("为了", raw)
        self.assertIn("8 个", raw)
        with self.assertRaises(self.server.BadRequest):
            self.pieces(cfg, input=text, normalize="no")

    def test_config_off(self):
        cfg = self.cfg(normalize=False)
        self.assertIsNone(cfg["normalize"])
        self.assertIn("8 个", "".join(self.pieces(cfg, input="共 8 个文件。")))
        with self.assertRaises(ValueError):
            self.cfg(normalize={"urls": "bogus"})

    def test_hints_never_spoken_and_tags_kept(self):
        cfg = self.cfg()
        joined = "".join(self.pieces(cfg, input="好啦，[breath]为{wéi}了 Qwen{kwen} 和 zh{Z H}，行{háng}。"))
        self.assertNotIn("{", joined)
        self.assertNotIn("wéi", joined)
        self.assertIn("维了", joined)
        self.assertIn("[breath]", joined)

    def test_refine_shows_spoken_form_and_is_stable(self):
        cfg = self.cfg()
        r = self.server.Refiner(self.server.parse_refiner(True), cfg)
        refined, info = r.refine("别为了凑数，共 8 个文件：1 段原声。")
        self.assertEqual(refined, "别为{wèi}了凑数，共八个文件，一段原声。")
        self.assertTrue(info.get("normalized"))
        again, _ = r.refine(refined)                           # refined (and edited) text passes through unchanged
        self.assertEqual(again, refined)
        edited = refined.replace("为{wèi}", "为{wéi}")          # a user edit of the hint is kept
        self.assertEqual(r.refine(edited)[0], edited)
        plain, info = r.refine("共 8 个文件", normalize=False)
        self.assertEqual(plain, "共 8 个文件")
        self.assertNotIn("normalized", info)
        # synthesis of the refined text = synthesis of the raw text
        self.assertEqual(self.pieces(cfg, input=refined), self.pieces(cfg, input="别为了凑数，共 8 个文件：1 段原声。"))

    def test_text_core_protects_hints(self):
        core = self.server.text_core
        self.assertEqual(core("为{wèi}了，好"), core("为{wèi}了好。"))
        self.assertNotEqual(core("为{wèi}了"), core("为wèi了"))
        self.assertNotEqual(core("为{wèi}了"), core("为了"))

    def test_debug_input_log(self):
        cfg = self.cfg()
        log = Path(self.dir.name) / "in.log"
        self.server.DEBUG_INPUT_LOG = str(log)
        self.pieces(cfg, input="共 8 个")                        # file absent: nothing written
        self.assertFalse(log.exists())
        log.touch()
        self.pieces(cfg, input="共 8 个")
        row = json.loads(log.read_text().splitlines()[0])
        self.assertEqual((row["input"], row["model_input"]), ("共 8 个", "共八个"))
        self.server.DEBUG_INPUT_LOG = ""

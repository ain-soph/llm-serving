import importlib.util
import json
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
        for voice in ("alloy", "vivian", "narrator", "Narrator one"):
            with self.assertRaises(self.server.BadRequest):
                self.engine.options({"input": "hello", "voice": voice})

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


class MultiVoiceUnchangedTests(unittest.TestCase):
    def test_custom_voice_and_top_p(self):
        server = load_server()
        e = engine(server)
        opts = server.Engine.options(e, {"input": "hello", "voice": "alloy", "top_p": 0.8})
        self.assertEqual((opts["voice"], opts["top_p"], opts["language"]), ("vivian", 0.8, "auto"))
        with self.assertRaises(server.BadRequest):
            server.Engine.options(e, {"input": "hello", "voice": "nobody"})


if __name__ == "__main__":
    unittest.main()

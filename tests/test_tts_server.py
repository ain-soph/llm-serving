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

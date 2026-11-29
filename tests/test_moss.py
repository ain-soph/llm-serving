import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


SERVER = Path(__file__).resolve().parents[1] / "services/audio/moss/server.py"


class FakeTokenizer:
    def convert_tokens_to_ids(self, tag):
        return {"<think>": 1, "</think>": 2}[tag]

    def decode(self, tokens, **kwargs):
        return "".join({3: "Plan", 4: "Answer"}[token] for token in tokens)


def load_server():
    spec = importlib.util.spec_from_file_location("moss_server", SERVER)
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    return server


class MossOptionsTests(unittest.TestCase):
    def test_defaults_match_the_original_greedy_request(self):
        server = load_server()
        self.assertEqual(server.generation_options({}), {
            "max_tokens": None, "temperature": 0, "top_p": 1, "min_p": 0, "repetition_penalty": None,
            "top_k": 0, "repetition_context_size": 0,
        })

    def test_only_mathematical_domains_are_checked(self):
        server = load_server()
        options = server.generation_options({"max_tokens": 30000, "temperature": 5.0, "top_k": 40,
                                             "min_p": 0.05, "repetition_penalty": 1.1})
        self.assertEqual((options["max_tokens"], options["temperature"], options["repetition_context_size"]),
                         (30000, 5.0, 20))
        for bad in ({"max_tokens": 0}, {"temperature": -1}, {"top_p": 0}, {"top_p": 1.5}, {"top_k": -1},
                    {"repetition_penalty": 0}, {"temperature": float("nan")}, {"max_tokens": True}):
            with self.assertRaises(server.BadRequest):
                server.generation_options(bad)

    def test_audio_bound_follows_the_context(self):
        server = load_server()
        self.assertEqual(server.CONTEXT, 40960)
        self.assertEqual(server.max_audio_samples(), 3277 * 16000)


class MossTokenEventsTests(unittest.TestCase):
    def test_reasoning_and_answer_preserve_incremental_text(self):
        server = load_server()
        model = SimpleNamespace(
            _ensure_processor=lambda: SimpleNamespace(tokenizer=FakeTokenizer()),
            _generate_tokens=lambda *args, **kwargs: iter([1, 3, 2, 4, 0]),
            config=SimpleNamespace(eos_token_id=0),
        )
        self.assertEqual(list(server.token_events(model, (None, None, None), {})), [
            {"reasoning_content": "Plan"},
            {"content": "Answer"},
            ("stop", 4),
        ])


if __name__ == "__main__":
    unittest.main()

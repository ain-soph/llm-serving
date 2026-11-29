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
        options = server.generation_options({})
        self.assertEqual({k: v for k, v in options.items() if k != "penalties"}, {
            "max_tokens": None, "temperature": 0, "top_p": 1, "min_p": 0, "top_k": 0, "n": 1, "seed": None,
        })
        self.assertEqual(server.make_logits_processors(**options["penalties"]), [])

    def test_only_mathematical_domains_are_checked(self):
        server = load_server()
        options = server.generation_options({"max_tokens": 30000, "temperature": 5.0, "top_k": 40,
                                             "min_p": 0.05, "repetition_penalty": 1.1})
        self.assertEqual((options["max_tokens"], options["temperature"], options["top_k"]), (30000, 5.0, 40))
        options = server.generation_options({"n": 4, "seed": 3, "presence_penalty": -3.5, "logit_bias": {"42": -100}})
        self.assertEqual((options["n"], options["seed"], options["penalties"]["logit_bias"]), (4, 3, {42: -100.0}))
        self.assertEqual(len(server.make_logits_processors(**options["penalties"])), 2)
        for bad in ({"max_tokens": 0}, {"temperature": -1}, {"top_p": 0}, {"top_p": 1.5}, {"top_k": -1},
                    {"repetition_penalty": 0}, {"temperature": float("nan")}, {"max_tokens": True}, {"n": 0},
                    {"seed": 1.5}, {"logit_bias": {"x": 1}}, {"logit_bias": {"-1": 1}}):
            with self.assertRaises(server.BadRequest):
                server.generation_options(bad)

    def test_audio_bound_follows_the_context(self):
        server = load_server()
        self.assertEqual(server.CONTEXT, 40960)
        self.assertEqual(server.max_audio_samples(), 3277 * 16000)


class MossChoiceTextTests(unittest.TestCase):
    def test_reasoning_and_answer_preserve_incremental_text(self):
        server = load_server()
        server.StreamingDetokenizer = FakeDetokenizer
        text = server.ChoiceText(FakeTokenizer())
        deltas = [d for token, finish in ((1, None), (3, None), (2, None), (4, None), (None, "stop"))
                  for d in text.feed(token, finish)]
        self.assertEqual(deltas, [{"reasoning_content": "Plan"}, {"content": "Answer"}])
        self.assertEqual((text.reason, text.count), ("stop", 4))


class FakeDetokenizer:
    def __init__(self, tokenizer, **kwargs):
        self.tokenizer, self.tokens, self.last_segment = tokenizer, [], ""

    def add_token(self, token):
        self.tokens.append(token)

    def finalize(self):
        self.last_segment = self.tokenizer.decode(self.tokens)
        self.tokens = []

    def reset(self):
        self.tokens, self.last_segment = [], ""


if __name__ == "__main__":
    unittest.main()

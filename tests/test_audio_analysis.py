import base64
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SERVER = Path(__file__).resolve().parents[1] / "services/audio/analysis/server.py"


def load_server():
    spec = importlib.util.spec_from_file_location("audio_analysis_server", SERVER)
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    return server


class AudioAnalysisRequestTests(unittest.TestCase):
    def setUp(self):
        self.s = load_server()

    def test_multipart_keeps_every_file_and_repeated_fields(self):
        body = (b"--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nAAAA\r\n"
                b"--B\r\nContent-Disposition: form-data; name=\"text\"\r\n\r\n\xe4\xbd\xa0\xe5\xa5\xbd\r\n"
                b"--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"b.wav\"\r\n\r\nBB\r\n"
                b"--B\r\nContent-Disposition: form-data; name=\"text\"\r\n\r\nhello\r\n--B--\r\n")
        with tempfile.TemporaryDirectory() as d:
            fields, files = self.s.parse_multipart([body[:7], body[7:50], body[50:]], "multipart/form-data; boundary=B", d)
            self.assertEqual([Path(f).read_bytes() for f in files], [b"AAAA", b"BB"])
        self.assertEqual(fields["text"], ["你好", "hello"])

    def test_segments_are_clamped_and_validated(self):
        p = self.s.Params({"segments": json.dumps([[0, 2], {"start": 1, "end": 99, "text": "x"}])})
        p.multipart = True
        self.assertEqual(self.s.spans(p, 1, [10.0]), [(0, 0.0, 2.0, {}), (0, 1.0, 10.0, {"text": "x"})])
        for bad in ([[5, 5]], [{"file": 3, "start": 0, "end": 1}], "x", [[1]]):
            with self.assertRaises(self.s.BadRequest):
                self.s.spans(self.s.Params({"segments": bad}), 1, [10.0])

    def test_windows_stay_inside_each_span(self):
        p = self.s.Params({"window": 1.5, "hop": 0.5})
        w = self.s.windows(p, [(0, 0.0, 3.0, {}), (0, 5.0, 6.0, {})])
        self.assertEqual([(a, b) for _, a, b, _ in w], [(0.0, 1.5), (0.5, 2.0), (1.0, 2.5), (1.5, 3.0), (5.0, 6.0)])
        with self.assertRaises(self.s.BadRequest):
            self.s.windows(self.s.Params({"hop": 1}), [(0, 0.0, 3.0, {})])

    def test_windows_have_equal_sample_counts_and_numbers_are_finite(self):
        x = np.arange(16000 * 10, dtype=np.float32)
        w = self.s.windows(self.s.Params({"window": 1.5, "hop": 0.1}), [(0, 0.0, 10.0, {})])
        self.assertEqual({len(self.s.cut(x, a, b)) for _, a, b, _ in w}, {24000})
        for bad in ("nan", "inf", "x"):
            with self.assertRaises(self.s.BadRequest):
                self.s.Params({"window": bad}).num("window", None, float, lo=0.01)

    def test_float_arrays_are_exact_float32(self):
        a = np.array([0.1, 1 / 3, 1e-8, 123456.789], dtype=np.float32)
        out = json.loads(self.s.dumps({"x": self.s.Arr(a), "y": self.s.Arr(a[None]), "z": "\u0000kept"}))
        self.assertTrue(np.array_equal(np.array(out["x"], dtype=np.float32), a))
        self.assertTrue(np.array_equal(np.array(out["y"], dtype=np.float32), a[None]))
        self.assertEqual(out["z"], "\u0000kept")
        b = json.loads(self.s.dumps({"x": self.s.Arr(a, b64=True)}))["x"]
        self.assertTrue(np.array_equal(np.frombuffer(base64.b64decode(b), "<f4"), a))

    def test_every_endpoint_has_a_task_and_a_default_model(self):
        self.assertEqual(set(self.s.TASKS), set(self.s.ENDPOINTS))
        self.assertEqual(self.s.ENDPOINTS["speaker-embeddings"][0], "redimnet2-plus")
        self.assertEqual(set(self.s.loaders("/nonexistent", {m: "cpu" for m in self.s.MODELS})), set(self.s.MODELS))

    def test_json_audio_never_opens_paths(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.s.audio_from_json("data:audio/wav;base64," + base64.b64encode(b"RIFF").decode(), d, 0)
            self.assertEqual(Path(p).read_bytes(), b"RIFF")
            with self.assertRaises(self.s.BadRequest):
                self.s.audio_from_json({"path": "/etc/passwd"}, d, 1)


if __name__ == "__main__":
    unittest.main()

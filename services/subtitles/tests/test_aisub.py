"""Unit tests for the subtitle pipeline's text handling (no model calls)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aisub import textproc as T  # noqa: E402
from aisub.llm import parse_numbered, strip_fence  # noqa: E402
from aisub.translate import translate_lines  # noqa: E402


class LRC(unittest.TestCase):
    def test_minute_carry(self):
        self.assertEqual(T.lrc_ts(59.999), "[01:00.00]")
        self.assertEqual(T.lrc_ts(119.994), "[01:59.99]")
        self.assertEqual(T.lrc_ts(3600 + 62.5), "[61:02.50]")
        self.assertEqual(T.lrc_ts(0), "[00:00.00]")

    def test_roundtrip_and_checks(self):
        lines = [(0.0, 1.0, "あ"), (59.996, 61.2, "い"), (61.2, 70.0, "う"), (4000.123, 4001.0, "え")]
        text = T.write_lrc(lines, {"re": "x"})
        self.assertEqual(T.check_lrc(text, lines), [])
        self.assertIn("[00:01.00]…", text)        # 1.0 -> 59.996: gap mark
        self.assertNotIn("[01:01.20]…", text)     # no gap between い and う
        self.assertTrue(T.check_lrc(text.replace("[00:01.00]…", "[00:01.00]"), lines))   # empty line refused
        bad = text.replace("[01:00.00]い", "[00:60.00]い")
        self.assertTrue(T.check_lrc(bad, lines))
        back = text.replace("[66:40.12]え", "[00:01.00]え")
        self.assertTrue(any("back" in e for e in T.check_lrc(back)))

    def test_srt_parse(self):
        s = "1\n00:00:01,000 --> 00:00:02,500\nこんにちは\n\n2\n00:00:03,000 --> 00:00:03,000\n\n\n3\n00:01:00,000 --> 00:01:01,000\n二行\n目\n"
        c = T.parse_srt(s)
        self.assertEqual(c, [(1.0, 2.5, "こんにちは"), (60.0, 61.0, "二行 目")])


class Filters(unittest.TestCase):
    def test_whisper_loop(self):
        cues = [(0, 2, "ちょっとちょっとちょっとちょっとちょっと"), (3, 4, "可愛い"), (5, 6, "ご視聴ありがとうございました"),
                (7, 8, "うん"), (8, 9, "うん"), (9, 10, "うん"), (11, 15, "すごいすごいすごいすごいすごいすごいね、大きくなってる")]
        f = T.filter_whisper(cues)
        kept = [c[2] for c in f.kept]
        self.assertEqual(kept, ["可愛い", "うん", "うん", "すごいすごいすごいね、大きくなってる"])
        self.assertEqual(len(f.dropped), 3)

    def test_units_gap(self):
        a = [(0, 2, "おはよう"), (10, 12, "ね")]
        b = [(0, 2, "おはよう"), (5, 7, "今日はいい天気だね"), (20, 22, "ご視聴")]
        c = [(5.2, 6.8, "今日はいい天気だね")]
        u = T.build_units(a, b, c, gap_mode="both")
        self.assertEqual([x.origin for x in u], ["A", "BC", "A"])
        self.assertEqual(len(T.build_units(a, b, c, gap_mode="none")), 2)
        self.assertEqual(len(T.build_units(a, b, [], gap_mode="both")), 2)


class Merge(unittest.TestCase):
    def test_echoed_time_removed(self):
        from aisub.merge import merge_units

        class Fake:
            def complete(self, messages, **kw):
                return "```\n[1] 12.0-13.5 淫語、エッチな言葉\n[2]\n```"
        u = T.build_units([(12.0, 13.5, "棟語、エッチな言葉")], [], [], gap_mode="none")
        u.append(T.Unit(20.0, 21.0, "", origin="BC"))
        self.assertEqual(merge_units(Fake(), u, [], [], log=lambda m: None), [])
        self.assertEqual([x.text for x in u], ["淫語、エッチな言葉", ""])


class Numbered(unittest.TestCase):
    def test_fence(self):
        out = "好的\n```text\n[1] 你好\n[2] 嗯\n继续\n```\n"
        self.assertEqual(parse_numbered(out), {1: "你好", 2: "嗯 继续"})
        self.assertEqual(strip_fence("[1] a"), "[1] a")

    def test_translate_retry_and_split(self):
        class Fake:
            calls = 0

            def complete(self, messages, **kw):
                Fake.calls += 1
                p = messages[-1]["content"].split("需要翻译")[1].split("下文")[0]
                nums = [int(x.split("]")[0]) for x in p.split("[")[1:]]
                if Fake.calls == 1:
                    return "```\n" + "\n".join(f"[{n}] 中{n}" for n in nums[:-1]) + "\n```"
                return "```\n" + "\n".join(f"[{n}] 中{n}" for n in nums) + "\n```"
        zh, failed = translate_lines(Fake(), "sys", [f"日{i}" for i in range(10)], log=lambda m: None, size=6)
        self.assertEqual(failed, [])
        self.assertEqual(zh, [f"中{i + 1}" for i in range(10)])


class Primary(unittest.TestCase):
    def test_clean_cues(self):
        cues = [(1.0, 2.0, "。"), (3.0, 3.0, "ちゅ"), (3.0, 4.5, "ねえ"), (10.0, 9.0, "最後")]
        self.assertEqual(T.clean_cues(cues), [(3.0, 3.5, "ちゅ"), (3.01, 4.5, "ねえ"), (10.0, 11.0, "最後")])

    def test_primary_process(self):
        import tempfile
        from aisub import pipeline as P

        class Fake:
            def complete(self, messages, **kw):
                p = messages[-1]["content"].split("需要翻译")[1].split("下文")[0]
                return "```\n" + "\n".join(f"[{n}] 中{n}" for n in [int(x.split("]")[0]) for x in p.split("[")[1:]]) + "\n```"
        srt = "1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n\n2\n00:00:05,000 --> 00:00:05,000\nちゅ\n\n3\n00:00:07,000 --> 00:00:08,000\n、\n"
        with tempfile.TemporaryDirectory() as d:
            r = P.process({P.PRIMARY: srt}, rel_stem="RJ01/a", out_root=d, chat=Fake(), user_prompt="翻译")
            self.assertTrue(r["ok"])
            self.assertEqual([u["ja"] for u in r["meta"]["units"]], ["こんにちは", "ちゅ"])
            self.assertNotIn("zh", r["meta"]["units"][0])
            self.assertIn("[00:05.00]中2", r["zh_lrc"])
            # gap >= 2 s after line 1 (2.0 -> 5.0) and after the last line get a "…" line; no empty lines
            self.assertEqual(r["zh_lrc"].splitlines()[1:], ["[00:01.00]中1", "[00:02.00]…", "[00:05.00]中2", "[00:06.00]…"])
            self.assertEqual(T.parse_srt(r["zh_srt"]), [(1.0, 2.0, "中1"), (5.0, 6.0, "中2")])
            for k in ("ja_srt", "zh_srt", "json", "zh"):
                self.assertTrue(os.path.exists(r["paths"][k]))
            self.assertTrue(P.is_done(d, "RJ01/a"))
            import unicodedata
            self.assertEqual(P.final_paths(d, "つばめ/バ"), P.final_paths(d, unicodedata.normalize("NFD", "つばめ/バ")))
            self.assertTrue(P.final_paths(d, "バ")["zh"].endswith(unicodedata.normalize("NFD", "バ") + ".zh.lrc"))

    def test_unavailable_propagates(self):
        from aisub.llm import Unavailable

        class Down:
            def complete(self, messages, **kw):
                raise Unavailable("HTTP 503: all inference is paused")
        with self.assertRaises(Unavailable):
            translate_lines(Down(), "sys", ["日"], log=lambda m: None)


class Import(unittest.TestCase):
    def test_same_track(self):
        from import_kikoeru import same_track, split_stem
        code, folder, rel = split_stem("社团/c/new/[x][RJ01240272]作品/#1.倉庫で…")
        self.assertEqual((code, folder, rel), ("RJ01240272", "[x][RJ01240272]作品", "#1.倉庫で…"))
        self.assertTrue(same_track(folder, "../[x][RJ01240272]作品/#1.倉庫で….flac", rel))
        self.assertTrue(same_track(folder, "#1.倉庫で….wav", rel))
        self.assertTrue(same_track(folder, "../../../c/new/[x][RJ01240272]作品/#1.倉庫で….flac", rel))
        self.assertFalse(same_track(folder, "../../../c/new/[y][RJ01240272]別/#1.倉庫で….flac", rel))
        self.assertFalse(same_track(folder, "mp3/#1.倉庫で….mp3", rel))


class Auth(unittest.TestCase):
    """A wrong or missing gateway API key (HTTP 401) is a deployment problem: Unavailable (task back to pending), never
    a failed task or a degraded translation."""
    def test_401_is_unavailable(self):
        import http.server
        import tempfile
        import threading
        from aisub.asr import transcribe
        from aisub.llm import Chat, Unavailable

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(401); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}")

            def log_message(self, *a):
                pass
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            with self.assertRaises(Unavailable):
                Chat(url, "m", retries=1, log=lambda m: None).complete([{"role": "user", "content": "x"}])
            with tempfile.NamedTemporaryFile(suffix=".flac") as f:
                f.write(b"0" * 100); f.flush()
                with self.assertRaises(Unavailable):
                    transcribe(url, "m", f.name, log=lambda m: None)
        finally:
            srv.shutdown()


class GatewayPaused(unittest.TestCase):
    """gpu-lock since 2026-12-02: shared shares keep llama-swap running (placeholders), only an exclusive share or the
    fallback pauses it (.locks/ballast/mode = "paused"). The worker waits only in the paused case."""
    def test_modes(self):
        import tempfile
        import types
        from worker import Worker
        with tempfile.TemporaryDirectory() as d:
            w = types.SimpleNamespace(cfg={"wait_gpu_lock": True, "gpu_lock_dir": d})
            paused = lambda: Worker.gateway_paused(w)  # noqa: E731
            self.assertFalse(paused())                      # no .locks at all
            os.makedirs(f"{d}/holders"); os.makedirs(f"{d}/ballast")
            self.assertFalse(paused())                      # no holders
            open(f"{d}/holders/train", "w").write("50000")
            self.assertFalse(paused())                      # shared share, placeholder mode (no mode file)
            open(f"{d}/ballast/mode", "w").write("ballast\n")
            self.assertFalse(paused())
            open(f"{d}/ballast/mode", "w").write("paused\n")
            self.assertTrue(paused())                       # exclusive share / fallback
            w.cfg["wait_gpu_lock"] = False
            self.assertFalse(paused())
            w.cfg["wait_gpu_lock"] = True
            os.remove(f"{d}/holders/train")
            self.assertFalse(paused())                      # stale mode file without holders


if __name__ == "__main__":
    unittest.main()

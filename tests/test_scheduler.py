import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / "platform/agent-bridge/scheduler"
spec = importlib.util.spec_from_file_location("scheduler", HERE / "scheduler.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)

FAKE = '''#!/usr/bin/env python3
import sys, json, os
from pathlib import Path
a = sys.argv[1:]
if a == ["--quota"]:
    if Path("quota").read_text() == "broken":
        sys.exit(3)
    print(Path("quota").read_text())
    sys.exit()
with open("calls", "a") as f:
    print(json.dumps(a), file=f)
if "No dispatch" in str(a):
    Path("HANDOFF-scheduler.md").write_text("queued")
if a[0] == "exec":
    assert os.environ["BRIDGE_LLM_COLLAB_CODEX"].endswith("/codex-select")
    assert 'model_reasoning_effort="medium"' in a and "gpt-6.3-astra" in a
    assert "mcp_servers.llm-collab.required=true" in a
    assert any(x.startswith("mcp_servers.llm-collab.command=") for x in a)
    Path(a[a.index("-o")+1]).write_text("ok\\nATTN: main")
    print(json.dumps(dict(type="thread.started", thread_id="thread")))
    print(json.dumps(dict(type="turn.completed", usage=dict(cached_input_tokens=42))))
elif Path(sys.argv[0]).name == "claude":
    assert "LLM_CHAT_INSTANCE" not in os.environ
    assert os.environ["LLM_SCHEDULER_INSTANCE"] == Path.cwd().name
    assert a[a.index("--model")+1] == "claude-opus-5-6"
    assert a[a.index("--effort")+1] == "high"
    assert a[a.index("--output-format")+1] == "json"
    print(json.dumps(dict(result="ATTN: none", session_id="session", is_error=bool(os.getenv("OPUS_FAIL")),
                         usage=dict(cache_read_input_tokens=int(os.getenv("CACHE","33"))))))
else:
    print(json.dumps(dict(response="ATTN: none", conversation_id=Path.cwd().name,
                         usage=dict(cache_read_tokens=int(os.getenv("CACHE","10"))))))
'''


class Scheduler(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        for path in (root / "agy", root / "claude", root / "mcp", root / "release/bin/codex"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(FAKE)
            path.chmod(0o700)
        (root / "state/archive").mkdir(parents=True)
        for mock in (patch.object(s, "BRIDGE", root),
                     patch.dict(os.environ, HOME=str(root), PATH=f"{root}:{os.environ['PATH']}")):
            mock.start()
            self.addCleanup(mock.stop)
        self.d = root / ".local/state/llm-scheduler/a"
        self.other = self.d.with_name("b")
        for d in (self.d, self.other):
            self.cli("init", d.name, "--project-brief", __file__)
            self.quota(30, d=d)

    def cli(self, *args):
        return subprocess.check_output([str(HERE / "sched"), *args], text=True)

    def quota(self, agy, claude=50, codex=50, d=None):
        """Remaining percent per provider as llm-collab --quota reports it; None = unknown."""
        providers = {name: dict(remainingPercent=value, source="live" if value is not None else "none")
                     for name, value in (("antigravity", agy), ("claude", claude), ("codex", codex))}
        ((d or self.d) / "quota").write_text(json.dumps(dict(providers=providers)))

    def calls(self):
        return [json.loads(line) for line in (self.d / "calls").read_text().splitlines()]

    def test_batch(self):
        d = self.d
        (d / "watch.tsv").write_text("x\tfirst\ny\nz\nx\n")
        (self.other / "watch.tsv").write_text("private\n")
        for name in ("x", "archive/y", "z", "private"):
            (self.root / f"state/{name}.json").write_text(json.dumps(
                dict(status="running" if name == "z" else "done", updatedAt=1)))
        self.cli("send", "a", "hello")
        self.cli("send", "b", "secret")
        self.cli("send", "a", "--file", str(d / "backend"))
        self.assertEqual(list(s.events(self.other)), ["private done 1"])
        with patch.object(s, "BATCH", 0), patch.object(s.time, "sleep", side_effect=lambda _: (d / "STOP").touch()):
            s.daemon(d)
        [call] = self.calls()
        prompt = call[1]
        # Every READY carries the CPU-parallel audit (user 2026-12-20); no workspace here, so no jobs.
        for word in ("BRIEF.md", "PROJECT.md", "LEDGER.md", "READY x", "READY y", "hello", "neon", "PAR-AUDIT: NO JOBS"):
            self.assertIn(word, prompt)
        self.assertNotRegex(prompt, "READY private|secret|READY z")
        self.assertFalse(s.events(d))
        self.assertEqual(len(list((d / "inbox/done").iterdir())), 2)
        self.assertEqual(len(list((self.other / "inbox").glob("*.msg"))), 1)
        self.assertFalse(s.read(self.other / "neon.conv"))
        (self.root / "state/x.json").write_text('{"status":"done","updatedAt":2}')
        self.assertEqual(list(s.events(d)), ["x done 2"])

    def test_switch(self):
        d = self.d
        # neon ok; neon at its 20% reserve; still low; unknown source keeps astra; recovered but within
        # hysteresis (24 <= 25) keeps astra; recovered past it (26) returns to neon.
        for agy in (30, 20, 1.8, "broken", 24, 26):
            if agy == "broken":
                (d / "quota").write_text("broken")
            else:
                self.quota(agy, claude=10)
            self.assertTrue(s.deliver(d, {"key":"event payload"}, []))
        first, out, new, resume, partial, held, back, fresh = self.calls()
        self.assertIn("--conversation", out)
        self.assertNotIn("event payload", out[1])
        self.assertIn("astra-medium (astra)", out[1])
        self.assertIn("No dispatch", back[-1])
        self.assertIn("gpt-6.3-astra", new)
        self.assertNotIn("resume", new)
        self.assertEqual(resume[1:3], ["resume", "thread"])
        self.assertEqual(partial[1:3], resume[1:3])
        self.assertEqual(held[1:3], resume[1:3])
        self.assertNotIn("--conversation", fresh)
        self.assertEqual(s.read(d / "backend"), "neon")
        self.assertEqual(s.read(d / "astra.thread"), "thread")
        self.assertEqual(len(list((d / "attn").glob("*-switch"))), 2)
        self.assertIn("-switch", self.cli("watch", "a"))
        self.assertIn("-main", self.cli("watch", "a"))

    @patch.dict(os.environ, LLM_CHAT_INSTANCE="a")
    def test_opus_session_and_rollback(self):
        d = self.d
        for agy, claude in ((30, 50), (20, 50), (24, 11), (25, 10), (25, 15), (25, 16), (26, 50)):
            self.quota(agy, claude=claude)
            self.assertTrue(s.deliver(d, {}, []))
        _, out, new, resume, done, astra, held, _, returned, finish, first = self.calls()
        self.assertIn("opus-high (opus)", out[1])
        self.assertNotIn("--resume", new)
        self.assertIn('dispatchBy="scheduler"', new[1])
        self.assertEqual(resume[-2:], ["--resume", "session"])
        self.assertEqual(done[-2:], resume[-2:])
        self.assertIn("No dispatch", done[1])
        self.assertEqual(astra[0], "exec")
        self.assertEqual(held[1:3], ["resume", "thread"])
        self.assertNotIn("--resume", returned)
        self.assertEqual(finish[-2:], resume[-2:])
        self.assertNotIn("--conversation", first)
        self.assertEqual(s.read(d / "backend"), "neon")
        self.assertEqual(s.read(d / "opus.session"), "session")

    def test_opus_usage_and_error(self):
        d = self.d
        self.quota(1)
        self.assertTrue(s.deliver(d, {}, []))
        self.assertEqual(json.loads(s.read(d / "usage.json"))["cached"], 33)
        with patch.dict(os.environ, OPUS_FAIL="1"):
            self.assertFalse(s.deliver(d, {}, []))
        with patch.dict(os.environ, CACHE="1000001"):
            self.assertTrue(s.deliver(d, {}, []))
        self.assertTrue((d / "ROTATE").exists())

    def test_rotation(self):
        d = self.d
        self.assertTrue(s.deliver(d, {}, []))
        with patch.dict(os.environ, CACHE="3000011"):
            self.assertTrue(s.deliver(d, {}, []))
        self.assertTrue((d / "ROTATE").exists())
        self.assertTrue(s.deliver(d, {}, []))
        self.assertNotIn("--conversation", self.calls()[-1])
        s.write(d / "usage.json", '{"turns":24}')
        self.assertTrue(s.deliver(d, {}, []))
        self.assertTrue((d / "ROTATE").exists())

    def test_chain_reserves_and_exhaustion(self):
        d = self.d
        self.quota(15, claude=10, codex=40)
        self.assertTrue(s.deliver(d, {}, []))
        self.assertEqual(s.read(d / "backend"), "astra")
        self.assertEqual(json.loads(s.read(d / "usage.json"))["cached"], 42)
        # Every entry at or below its reserve: the last one keeps running and one alert is raised.
        self.quota(15, claude=10, codex=5)
        self.assertTrue(s.deliver(d, {}, []))
        self.assertTrue(s.deliver(d, {}, []))
        self.assertEqual(s.read(d / "backend"), "astra")
        self.assertEqual(len(list((d / "attn").glob("*-exhausted"))), 1)
        # Unknown quota counts as above the reserve; neon needs 20 + 5 to move back up.
        self.quota(None, claude=90, codex=5)
        with patch("builtins.print") as printed:
            s.quota_command(d, s.argparse.Namespace(current=None, json=True))
        out = json.loads(printed.call_args[0][0])
        self.assertEqual(out["current"], "astra")
        self.assertEqual(out["choice"], "neon")
        self.assertEqual([r["name"] for r in out["chain"]], ["neon", "opus", "astra"])
        self.assertEqual(out["chain"][0]["bar"], 25)
        self.assertIn("unknown quota", out["chain"][0]["reason"])
        self.assertFalse(out["exhausted"])

    def test_removed_scheduler_skipped_and_session_rotated(self):
        d = self.d
        s.write(d / "backend", "removed")
        s.write(d / "removed.session", "retired")
        s.write(d / "astra.thread", "stale")
        self.quota(1, claude=10)
        self.assertTrue(s.deliver(d, {}, []))
        [new] = self.calls()
        self.assertEqual(new[0], "exec")
        self.assertNotIn("resume", new)
        self.assertNotIn("retired", new)
        self.assertEqual(s.read(d / "backend"), "astra")
        self.assertIn('mcp_servers.llm-collab.env.LLM_SCHEDULER_INSTANCE="a"', new)
        self.assertIn('dispatchBy="scheduler"', new[-1])
        s.write(d / "routing.json", json.dumps({"models":{"astra-medium":{"model":"test-replacement"}}}))
        with patch.object(s, "invoke", return_value=(1, d/"failed.md", "", None)) as invoke:
            self.assertFalse(s.deliver(d, {}, []))
            self.assertEqual(invoke.call_args.args[1]["model"], "test-replacement")
            self.assertEqual(invoke.call_args.args[2], "")
        self.assertTrue(list((d/"attn").glob("*-error")))

    def test_backend_config_is_reread_every_turn(self):
        d = self.d
        out = json.loads(self.cli("backend", "a"))
        self.assertEqual(out["current"], "neon")
        self.assertEqual([(e["name"], e["reserve"]) for e in out["chain"]], [("neon", 20), ("opus", 10), ("astra", 5)])
        self.assertTrue(s.deliver(d, {}, []))
        # Raising neon's reserve above its quota moves to the next entry on the next turn, no restart.
        self.cli("backend", "a", "--reserve", "neon=40")
        self.assertTrue(s.deliver(d, {}, []))
        handoff, opus = self.calls()[-2:]
        self.assertIn("No dispatch", handoff[1])
        self.assertIn("claude-opus-5-6", opus)
        # Reordering: Astra first.
        self.cli("backend", "a", "--order", "astra,neon,opus")
        self.assertTrue(s.deliver(d, {}, []))
        self.assertEqual(self.calls()[-1][0], "exec")
        self.assertEqual(s.read(d / "astra.thread"), "thread")
        self.assertEqual([e["name"] for e in json.loads(self.cli("backend", "b"))["chain"]], ["neon", "opus", "astra"])
        with self.assertRaises(subprocess.CalledProcessError):
            self.cli("backend", "a", "--order", "nope")
        self.assertEqual(json.loads(self.cli("backend", "a"))["chain"][0]["name"], "astra")
        self.cli("backend", "a", "--reset")
        self.assertFalse((d / "config.json").exists())
        # A backend the config does not define at all hands over without being invoked.
        s.write(d / "backend", "gone")
        self.assertTrue(s.deliver(d, {}, []))
        self.assertEqual(s.read(d / "backend"), "neon")
        seen = "".join(p.read_text() for p in (d / "attn").glob("*-switch"))
        self.assertIn("gone -> neon (handoff failed, use ledger) backend 'gone' is not configured", seen)

    def test_quota_without_instance(self):
        args = s.argparse.Namespace(current="astra", json=True)
        providers = dict(antigravity=dict(remainingPercent=24), claude=dict(remainingPercent=50))
        with patch.object(s, "provider_quotas", return_value=(providers, None)), \
                patch("builtins.print") as out:
            s.quota_command(None, args)
        result = json.loads(out.call_args[0][0])
        self.assertEqual([r["name"] for r in result["chain"]], ["neon", "opus", "astra"])
        self.assertEqual((result["current"], result["choice"]), ("astra", "opus"))
        self.assertIsNone(result["chain"][2]["remainingPercent"])

    def test_parked_and_circuit_breaker(self):
        d = self.d
        blocked = lambda t: dict(outcome="blocked", summary="build slot busy", commit=None, recordedAt=t)
        (d / "watch.tsv").write_text("p\tparked\nq\tloop\nr\tdone\n")
        for name, handoffs in (("p", [dict(outcome="completed", commit="abc1234"), blocked("1")]),
                               ("q", [blocked("1"), blocked("2")]),
                               ("r", [blocked("1"), dict(outcome="completed", commit="abc1234")])):
            (self.root / f"state/{name}.json").write_text(json.dumps(dict(status="turn_limit", updatedAt=1, handoffs=handoffs)))
        ready = s.events(d)
        text = {k.split()[0]: v for k, v in ready.items()}
        self.assertIn("PARKED (blocked)", text["p"])
        self.assertNotIn("CIRCUIT BREAKER", text["p"])
        self.assertIn("CIRCUIT BREAKER: 2 blocked handoffs", text["q"])
        self.assertNotRegex(text["r"], "PARKED|CIRCUIT")
        self.assertTrue(s.deliver(d, ready, []))
        self.assertIn("CIRCUIT BREAKER", self.calls()[-1][1])
        (self.root / "state/q.json").write_text(json.dumps(dict(status="turn_limit", updatedAt=2, handoffs=[blocked("1"), blocked("2")])))
        self.assertTrue(s.deliver(d, s.events(d), []))
        self.assertEqual(len(list((d / "attn").glob("*-breaker"))), 1)

    def test_broken_config_keeps_the_batch(self):
        (self.d / "config.json").write_text("{")
        self.cli("send", "a", "keep")
        with self.assertRaises(s.ConfigError):
            s.deliver(self.d, {}, list((self.d / "inbox").glob("*.msg")))
        self.assertEqual(len(list((self.d / "inbox").glob("*.msg"))), 1)

    def test_attention(self):
        self.assertEqual(s.attention("ATTN: user\nATTN: none\n"), "none")
        self.assertEqual(s.attention("ATTN: none\nmore"), "user")
        self.assertEqual(s.attention("ATTN: main"), "main")

    def test_lock(self):
        with (self.d / "lock").open("a") as lock:
            self.assertTrue(s.acquire(lock))
            self.assertIn("running", self.cli("status", "a"))
            self.assertIn("stopped", self.cli("status", "b"))
            with self.assertRaises(SystemExit):
                s.control(self.d, "start")
        self.assertIn("stopped", self.cli("status", "a"))

    def test_failed_handoff_preserves_batch_for_incoming_provider(self):
        self.assertTrue(s.deliver(self.d, {}, []))
        self.quota(4)
        self.cli("send", "a", "important")
        messages = list((self.d / "inbox").glob("*.msg"))
        invoke = s.invoke

        def fail_outgoing(d, entry, session, prompt):
            if entry["name"] == "neon":
                self.assertNotIn("important", prompt)
                self.assertTrue(messages[0].exists())
                return 1, d / "failed.md", "", None
            return invoke(d, entry, session, prompt)

        with patch.object(s, "invoke", side_effect=fail_outgoing):
            self.assertTrue(s.deliver(self.d, {}, messages))
        self.assertIn("important", self.calls()[-1][1])
        self.assertIn("handoff failed", self.cli("watch", "a"))

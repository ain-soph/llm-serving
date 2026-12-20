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
if a[0] == "usage":
    print(Path("quota").read_text())
    sys.exit()
with open("calls", "a") as f:
    print(json.dumps(a), file=f)
if "No dispatch" in str(a):
    Path("HANDOFF-scheduler.md").write_text("queued")
if a[0] == "exec":
    assert os.environ["BRIDGE_LLM_COLLAB_CODEX"].endswith("/codex-select")
    assert 'model_reasoning_effort="high"' in a and "gpt-6.3-astra" in a
    assert "mcp_servers.llm-collab.required=true" in a
    assert any(x.startswith("mcp_servers.llm-collab.command=") for x in a)
    Path(a[a.index("-o")+1]).write_text("ok\\nATTN: main")
    print(json.dumps(dict(type="thread.started", thread_id="thread")))
    print(json.dumps(dict(type="turn.completed", usage=dict(cached_input_tokens=42))))
else:
    print(json.dumps(dict(response="ATTN: none", conversation_id=Path.cwd().name,
                         usage=dict(cache_read_tokens=int(os.getenv("CACHE","10"))))))
'''


class Scheduler(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        for path in (root / "agy", root / "release/bin/codex"):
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
            self.quota(.18, .11, d)

    def cli(self, *args):
        return subprocess.check_output([str(HERE / "sched"), *args], text=True)

    def quota(self, five, week, d=None):
        buckets = [dict(window=w, remaining_fraction=v) for w, v in (("5h", five), ("weekly", week))]
        groups = [dict(name="Claude", buckets=[dict(window="5h", remaining_fraction=0)]),
                  dict(name="Gemini models", buckets=buckets)]
        ((d or self.d) / "quota").write_text(json.dumps(dict(command=dict(data=dict(groups=groups)))))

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
        for word in ("BRIEF.md", "PROJECT.md", "LEDGER.md", "READY x", "READY y", "hello", "neon"):
            self.assertIn(word, prompt)
        self.assertNotRegex(prompt, "private|secret|READY z")
        self.assertFalse(s.events(d))
        self.assertEqual(len(list((d / "inbox/done").iterdir())), 2)
        self.assertEqual(len(list((self.other / "inbox").glob("*.msg"))), 1)
        self.assertFalse(s.read(self.other / "neon.conv"))
        (self.root / "state/x.json").write_text('{"status":"done","updatedAt":2}')
        self.assertEqual(list(s.events(d)), ["x done 2"])

    def test_switch(self):
        d = self.d
        for five, week in ((.18,.11), (.05,.11), (.18,.02), (.18,None), (.051,.021)):
            self.quota(five, week)
            self.assertTrue(s.deliver(d, {"key":"event payload"}, []))
        first, out, new, resume, partial, back, fresh = self.calls()
        self.assertIn("--conversation", out)
        self.assertNotIn("event payload", out[1])
        self.assertIn("No dispatch", back[-1])
        self.assertEqual(new[0], "exec")
        self.assertNotIn("resume", new)
        self.assertEqual(resume[:3], ["exec", "resume", "thread"])
        self.assertEqual(partial[:3], resume[:3])
        self.assertNotIn("--conversation", fresh)
        self.assertEqual(s.read(d / "backend"), "neon")
        self.assertEqual(s.read(d / "astra.thread"), "thread")
        self.assertEqual(len(list((d / "attn").glob("*-switch"))), 2)
        self.assertIn("-switch", self.cli("watch", "a"))
        self.assertIn("-main", self.cli("watch", "a"))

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

    def test_weekly(self):
        self.quota(.18, .02)
        self.assertTrue(s.deliver(self.d, {}, []))
        self.assertEqual(s.read(self.d / "backend"), "astra")
        self.assertEqual(json.loads(s.read(self.d / "usage.json"))["cached"], 42)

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
        self.quota(.04, .11)
        self.cli("send", "a", "important")
        messages = list((self.d / "inbox").glob("*.msg"))
        invoke = s.invoke

        def fail_outgoing(d, backend, session, prompt):
            if backend == "neon":
                self.assertNotIn("important", prompt)
                self.assertTrue(messages[0].exists())
                return 1, d / "failed.md", "", None
            return invoke(d, backend, session, prompt)

        with patch.object(s, "invoke", side_effect=fail_outgoing):
            self.assertTrue(s.deliver(self.d, {}, messages))
        self.assertIn("important", self.calls()[0][-1])
        self.assertIn("handoff failed", self.cli("watch", "a"))

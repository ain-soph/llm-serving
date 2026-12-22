"""Exercise role selection and ID handoff offline. Never dispatch real providers."""
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / "platform/agent-bridge/scheduler"
sys.path.insert(0, str(HERE))
import routing as r
import scheduler as sched


class Routes(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        for mock in (patch.object(sched, "ROOT", root), patch.object(sched, "BRIDGE", root / "bridge"),
                     patch.dict(os.environ, HOME=str(root))):
            mock.start()
            self.addCleanup(mock.stop)
        self.d = root / "a"
        sched.initialize(self.d, Path(__file__))
        self.override = self.d / "routing.json"
        self.live = {p: dict(status="ready", remainingPercent=68) for p in (*r.CLOUD, "local")}

    def select(self, role, **kwargs):
        return r.select_role(r.routes(self.d), role, self.live, **kwargs)

    def test_offline_roles(self):
        expected = {"chat":"opus-medium", "mechanical":"local", "simple":"opus-medium",
                    "implementation":"astra-medium", "research":"astra-high"}
        for role, key in expected.items():
            self.assertEqual(self.select(role)["selected"], [key])
        local = self.select("mechanical")
        self.assertEqual(local["standby"], "sonnet-medium")
        self.assertEqual(local["arguments"]["agents"], ["local","claude"])
        self.assertEqual(local["arguments"]["writer"], "local")
        self.assertEqual(local["arguments"]["models"]["claude"], "claude-sonnet-5-5")
        self.assertEqual(self.select("simple")["arguments"]["reasoningEffort"], {"claude":"medium"})
        self.assertEqual(self.select("discussion")["arguments"]["agents"], ["codex","claude","antigravity"])
        self.assertNotIn("writer", self.select("discussion")["arguments"])
        self.assertFalse(self.select("implementation")["arguments"]["allowClaudeFable"])

    def test_astra_effort_by_role(self):
        for role in ("chat", "implementation", "review", "research", "discussion", "simple"):
            with self.subTest(role=role):
                self.live["claude"]["status"] = "ready"
                if role in ("chat", "simple"):
                    self.live["claude"]["status"] = "handoff"
                args = self.select(role, **({"author":"claude"} if role == "review" else {}))["arguments"]
                self.assertEqual(args["models"]["codex"], "gpt-6.3-astra")
                expected = "high" if role in ("research", "discussion") else "medium"
                self.assertEqual(args["reasoningEffort"]["codex"], expected)

    def test_opus_version_and_effort_by_role(self):
        for role in ("chat", "simple", "implementation", "research", "review", "discussion"):
            with self.subTest(role=role):
                if role in ("implementation", "research"):
                    self.live["codex"]["status"] = self.live["antigravity"]["status"] = "handoff"
                else:
                    self.live["codex"]["status"] = self.live["antigravity"]["status"] = "ready"
                args = self.select(role, author="antigravity" if role == "review" else None)["arguments"]
                self.assertEqual(args["models"]["claude"], "claude-opus-5-6")
                expected = "medium" if role in ("chat", "simple") else "high"
                self.assertEqual(args["reasoningEffort"]["claude"], expected)
        self.assertEqual(self.select("review", author="claude")["selected"], ["astra-medium"])
        self.override.write_text(json.dumps({"disabled":["claude"]}))
        self.assertEqual(self.select("chat")["selected"], ["astra-medium"])
        self.assertEqual(list(sched.entries(sched.config(self.d))), ["neon", "astra"])

    def test_local_constraints(self):
        self.assertEqual(self.select("mechanical",local_block="exclusive")["selected"], ["sonnet-medium"])
        self.live["local"].update(status="unavailable", reasons=["busy"])
        result = self.select("mechanical")
        self.assertEqual(result["chain"][0]["reason"], "busy")
        self.assertEqual(result["arguments"]["writer"], "claude")
        self.live["local"].update(status="ready", residentModels=["other"])
        self.assertEqual(self.select("mechanical")["selected"], ["sonnet-medium"])
        del self.live["local"]
        self.assertEqual(self.select("mechanical")["selected"], ["sonnet-medium"])

    def test_review_is_independent(self):
        with self.assertRaises(r.ConfigError):
            self.select("review")
        self.assertEqual(self.select("review", author="codex")["selected"], ["opus-high"])
        self.live["claude"]["status"] = "handoff"
        self.assertEqual(self.select("review", author="codex")["selected"], ["neon-high"])
        self.live["antigravity"]["remainingPercent"] = 20
        self.assertIn("blocked", self.select("review", author="codex"))
        self.assertEqual(self.select("discussion")["selected"], ["astra-high","neon-high"])

    def test_unavailable(self):
        self.live["codex"]["status"] = "handoff"
        self.assertEqual(self.select("chat")["selected"], ["opus-medium"])
        self.assertEqual(self.select("implementation")["selected"], ["opus-high"])
        self.live["antigravity"]["status"] = "handoff"
        self.assertIn("blocked", self.select("discussion"))
        self.live["claude"]["status"] = "handoff"
        self.assertIn("blocked", self.select("chat"))
        self.assertIn("blocked", self.select("implementation"))
        self.assertNotIn("standby", self.select("mechanical"))

    def test_config_reload_and_isolation(self):
        self.override.write_text(json.dumps({"executors":{"simple":{"priority":["astra-medium","opus-medium"],
                                        "reserve":{"astra-medium":67}}},"models":{"astra-medium":{"model":"other"}}}))
        self.assertEqual(self.select("simple")["arguments"]["models"], {"codex":"other"})
        self.live["codex"]["remainingPercent"] = 67
        self.assertEqual(self.select("simple")["selected"], ["opus-medium"])
        self.assertEqual(r.routes()["models"]["astra-medium"]["model"], "gpt-6.3-astra")
        self.override.write_text(json.dumps({"disabled":["claude"],"discussion":{"minimumParticipants":3}}))
        self.assertIn("blocked", self.select("discussion"))
        self.assertEqual(self.select("simple")["selected"], ["astra-medium"])
        self.override.write_text(json.dumps({"discussion":{"participants":["astra-high","astra-medium","opus-high"]}}))
        self.assertEqual(self.select("discussion")["selected"], ["astra-high","opus-high"])
        self.override.write_text(json.dumps({"models":{"opus-high":{"model":"claude-fable-next"}}}))
        self.assertNotIn("opus-high", self.select("discussion")["selected"])

    def test_invalid_never_reverts_to_broker_defaults(self):
        for override in ({"chat":{"priority":["sonnet-medium"]}},
                         {"schedulers":[dict(name="oops", profile="sonnet-medium", reserve=10)]},
                         {"executors":{"research":{"priority":["local"]}}},
                         {"executors":{"simple":{"priority":["nonexistent"]}}},
                         {"executors":{"review":{"reserve":{"neon-high":101}}}},
                         {"models":{"astra-medium":{"effort":"max"}}},
                         {"discussion":{"minimumParticipants":1}},
                         {"schedulers":[]}, {"typo":{}}, {"hysteresis":False}):
            self.override.write_text(json.dumps(override))
            with self.subTest(override=override), self.assertRaises(r.ConfigError):
                sched.config(self.d)
        for text in ("{", '{"disabled":[],"disabled":[]}'):
            self.override.write_text(text)
            with self.assertRaises(r.ConfigError):
                self.select("simple")
        with self.assertRaises(r.ConfigError):
            sched.instance("../a")

    def test_status_and_daemon_agree(self):
        request = {"instance":"a","observations":{"quotas":[dict(q,provider=p) for p,q in self.live.items()]}}
        for current, neon, opus, astra, expected in (
                ("neon", 20, 11, 50, "opus"), ("opus", 25, 11, 50, "opus"),
                ("opus", 1, 10, 19, "astra"), ("astra", 25, 15, 50, "astra"),
                ("astra", 25, 15.1, 50, "opus"), ("astra", 25.1, 80, 19, "neon"),
                ("neon", 1, 10, 5, "astra")):
            request.update(currentScheduler=current)
            for row in request["observations"]["quotas"]:
                row["remainingPercent"] = {"codex":astra,"antigravity":neon,"claude":opus}.get(row["provider"], 80)
            result = sched.resolve(request)
            self.assertEqual(result["schedulerName"], expected)
            self.assertEqual(result["schedulerExhausted"], astra == 5)
            self.assertEqual(result["coordinatorPriority"], ["claude", "codex"])
            self.assertEqual(result["coordinatorCandidate"], "claude")
            if expected == "opus":
                self.assertEqual(result["scheduler"]["models"], {"claude":"claude-opus-5-6"})
                self.assertEqual(result["scheduler"]["reasoningEffort"], {"claude":"high"})
        self.override.write_text(json.dumps({"schedulers":[dict(name="other",profile="astra-medium",reserve=0)]}))
        self.assertEqual(sched.resolve(request)["schedulerName"], "other")
        self.assertEqual(sched.config(self.d)["schedulers"][0]["effort"], "medium")
        self.assertEqual(sched.resolve(dict(request, instance=None))["schedulerName"], "astra")

    def test_transfer_once(self):
        bid = "bridge-12345678-1234-1234-1234-123456789abc"
        (sched.BRIDGE / "state").mkdir(parents=True)
        (sched.BRIDGE / "state" / (bid+".json")).write_text("{}")
        sched.escalate(self.d, bid, "keep checkout")
        msg, = list((self.d / "inbox").glob("*.msg"))
        self.assertIn(bid, msg.read_text())
        self.assertIn("keep checkout", msg.read_text())
        self.assertFalse(sched.read(self.d / "watch.tsv"))
        other = self.d.with_name("b")
        sched.initialize(other,Path(__file__))
        for d in (self.d,other):
            with self.assertRaises(r.ConfigError):
                sched.escalate(d,bid,"duplicate")
        for who, window in (("chat","a"),("scheduler","b")):
            with self.assertRaises(r.ConfigError):
                sched.resolve(dict(instance=window, checkOwner=bid, dispatchBy=who))
        with self.assertRaisesRegex(r.ConfigError,"stopped"):
            sched.resolve(dict(instance="a",checkOwner=bid,dispatchBy="scheduler"))
        with (self.d / "lock").open("a") as lock:
            self.assertTrue(sched.acquire(lock))
            self.assertEqual(sched.resolve(dict(instance="a",checkOwner=bid,dispatchBy="scheduler"))["owner"],"a")
            (self.d / "STOP").touch()
            with self.assertRaisesRegex(r.ConfigError,"stopped"):
                sched.resolve(dict(instance="a",checkOwner=bid,dispatchBy="scheduler"))

    def test_cli_offline(self):
        out = subprocess.check_output([str(HERE/"sched"),"route","review","--author","codex","--offline"])
        self.assertEqual(json.loads(out)["selected"],["opus-high"])

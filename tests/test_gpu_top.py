"""gpu-top and gpu-lock on isolated state directories, with llama-swap disabled for lock tests."""
import contextlib
import importlib.machinery
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "bin/gpu-top"
LOCK_SCRIPT = ROOT / "bin/gpu-lock"
# the installed script runs under the system Python (3.9 on macOS): test it there when present
PY = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
POOL = 10000


def load(path, name):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


gt = load(SCRIPT, "gpu_top")


def tree(d):
    """Names, sizes, mtimes and contents of everything under d (to prove nothing was written)."""
    out = {}
    for p in sorted(Path(d).rglob("*")):
        st = p.stat()
        out[str(p.relative_to(d))] = (p.is_dir(), st.st_mtime_ns, None if p.is_dir() else p.read_bytes())
    return out


class GpuTopTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="gpu-top.")
        self.home = Path(self._tmp.name)
        bin_ = self.home / "llm-serving/bin"
        bin_.mkdir(parents=True)
        (bin_ / "gpu-pool").write_text(f"#!/bin/sh\necho {POOL}\n")
        (bin_ / "gpu-pool").chmod(0o755)
        self.locks = self.home / "llm-serving/.locks"
        for sub in ("holders", "queue", "turns", "forced"):
            (self.locks / sub).mkdir(parents=True)
        self.procs = []
        self.now = time.time()
        self._pool = gt.GPU_POOL
        gt.GPU_POOL = bin_ / "gpu-pool"

    def tearDown(self):
        gt.GPU_POOL = self._pool
        for p in self.procs:
            with contextlib.suppress(ProcessLookupError):
                p.kill()
            p.wait()
        self._tmp.cleanup()

    # ---- helpers
    def spawn(self, *argv):
        p = subprocess.Popen(list(argv) or ["/bin/sleep", "60"])
        self.procs.append(p)
        return p

    def dead_pid(self):
        p = subprocess.Popen(["/usr/bin/true"])
        p.wait()
        return p.pid

    def holder(self, name, mb, shell=None, agent=None, age=60, beat=10, raw=None):
        since = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.now - age))
        text = raw if raw is not None else f"{mb} since {since}\nchain: {shell or ''}\nagent: {agent or ''}\n"
        p = self.locks / "holders" / name
        p.write_text(text)
        os.utime(p, (self.now - beat, self.now - beat))
        return p

    def ticket(self, name, mb, waited=60, poll=5):
        p = self.locks / "queue" / f"{int(self.now - waited)}-{name}"
        p.write_text(f"{mb}\n")
        os.utime(p, (self.now - poll, self.now - poll))
        return p

    def run_top(self, *args):
        env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(self.home), "GPU_LOCK_DIR": str(self.locks),
               "GPU_LOCK_FAKE_WIRED": "5000"}
        return subprocess.run([PY, "-I", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=60)

    def run_lock(self, *args):
        return subprocess.run([str(LOCK_SCRIPT), *args], env=self.lock_env(), capture_output=True, text=True, timeout=15)

    def lock_env(self, **extra):
        env = dict(os.environ, HOME=str(self.home), GPU_LOCK_DIR=str(self.locks), GPU_LOCK_NOSWAP="1",
                   GPU_LOCK_FAKE_WIRED="5000", GPU_LOCK_INFLIGHT_CMD="", GPU_LOCK_TEST_POLL_S="0.1")
        env.update(extra)
        return env

    def wait_for(self, predicate, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        self.fail("condition did not become true")

    def snap(self):
        return gt.build(self.locks, swap=False, now=self.now)

    # ---- tests
    def test_holders_queue_and_prediction(self):
        live = self.spawn()
        self.holder("alive_h", 4000, shell=live.pid, agent=f"{live.pid} sleep", age=125)
        self.holder("dead_h", 2000, shell=self.dead_pid(), agent=f"{self.dead_pid()} claude")
        self.holder("old_h", 3000, beat=gt.STALE + 400)            # stale: dropped by gpu-lock's next prune
        self.ticket("big", 5000, waited=600)                       # does not fit; may be passed (< 20 min)
        self.ticket("small", 3000, waited=599)                     # fits: ready
        self.ticket("small2", 2000, waited=598)                    # small takes the room first
        self.ticket("gone", 1000, waited=597, poll=gt.TICKET_STALE + 60)
        s = self.snap()
        self.assertTrue(s["state"]["consistent"])
        self.assertEqual((s["pool_mb"], s["reserved_mb"], s["free_mb"], s["stale_reserved_mb"]),
                         (POOL, 6000, 4000, 3000))
        h = {x["name"]: x for x in s["holders"]}
        self.assertTrue(h["alive_h"]["alive"])
        self.assertIn("sleep", h["alive_h"]["command"])
        self.assertAlmostEqual(h["alive_h"]["held_s"], 125, delta=1)
        self.assertFalse(h["dead_h"]["alive"])
        self.assertTrue(h["old_h"]["stale"])
        q = {x["name"]: x for x in s["queue"]}
        self.assertEqual([x["name"] for x in s["queue"]], ["big", "small", "small2", "gone"])
        self.assertEqual({n: x["status"] for n, x in q.items()},
                         {"big": "waiting", "small": "ready", "small2": "waiting", "gone": "stale"})
        self.assertIn("needs 2000 MB, 1000 MB free", q["small2"]["reason"])
        self.assertAlmostEqual(q["big"]["waited_s"], 600, delta=1)
        text = "\n".join(t for t, _ in gt.render(s, 160))
        for needle in ("pool 10000 MB", "free 4000 MB", "HOLDERS (3)", "QUEUE (4)", "DEAD", "stale", "ready: fits"):
            self.assertIn(needle, text)

    def test_queue_rules_mirror_gpu_lock(self):
        now = 10_000
        # nobody passes a request that waited longer than BACKFILL_MAX
        q = [(now - gt.BACKFILL_MAX - 5, "big", 9000), (now - 10, "small", 1000)]
        ok, why, _ = gt.may_take("small", POOL, {"h": 5000}, q, {}, now)
        self.assertFalse(ok)
        self.assertIn("nobody may pass big", why)
        q = [(now - gt.BACKFILL_MAX, "big", 9000), (now - 10, "small", 1000)]
        self.assertEqual(gt.may_take("big", POOL, {"h": 5000}, q, {}, now)[2], 1)
        self.assertTrue(gt.may_take("small", POOL, {"h": 5000}, q, {}, now)[0])
        self.assertEqual(gt.may_take("big", POOL, {"h": 5000}, q, {}, now + 1)[2], 0)
        self.assertFalse(gt.may_take("small", POOL, {"h": 5000}, q, {}, now + 1)[0])
        # a waiter whose turn lapsed (TURN_MAX) no longer keeps its room
        q = [(now - 50, "a", 3000), (now - 40, "b", 3000)]
        self.assertFalse(gt.may_take("b", POOL, {"h": 5000}, q, {"a": now - 10}, now)[0])
        self.assertTrue(gt.may_take("b", POOL, {"h": 5000}, q, {"a": now - gt.TURN_MAX - 5}, now)[0])
        # a growing holder: its own share counts as room
        self.assertTrue(gt.may_take("h", POOL, {"h": 5000}, [(now, "h", POOL)], {}, now)[0])
        self.assertFalse(gt.may_take("h", POOL, {"h": 5000, "x": 1}, [(now, "h", POOL)], {}, now)[0])

    def test_backfill_diagnostic_and_countdown(self):
        self.holder("h", 3000)
        big = self.ticket("big", 9000, waited=120)
        self.assertEqual(self.snap()["queue"][0]["backfill_protect_in_s"], gt.BACKFILL_MAX - 120 + 1)
        text = "\n".join(t for t, _ in gt.render(self.snap(), 80))
        self.assertIn("Backfill protection for big: in", text)
        self.assertEqual(self.run_lock("try", "small", "1000").returncode, 0)
        self.assertEqual(self.run_lock("release", "small").returncode, 0)
        big.rename(self.locks / "queue" / f"{int(self.now) - gt.BACKFILL_MAX - 10}-big")
        blocked = self.run_lock("try", "small", "1000")
        self.assertEqual(blocked.returncode, 1, blocked.stderr)
        self.assertIn("backfill blocked by big (waiting > 20 min; needs 2000 MB more)", blocked.stdout)
        snapshot = self.snap()
        self.assertEqual(snapshot["queue"][0]["backfill_protect_in_s"], 0)
        self.assertIn("Backfill protection for big: active", "\n".join(t for t, _ in gt.render(snapshot, 80)))

    def test_declared_estimate_survives_retry_grant_and_heartbeat(self):
        self.assertEqual(self.run_lock("acquire", "h", "5000", "--eta-min", "20").returncode, 0)
        h = self.snap()["holders"][0]
        self.assertAlmostEqual(h["estimated_remaining_s"], 1200, delta=3)
        original = h["estimated_release_epoch_s"]

        for args in (("try", "w", "9000", "--eta-min", "15"), ("try", "w", "9000")):
            self.assertEqual(self.run_lock(*args).returncode, 1)
            self.assertEqual(self.snap()["queue"][0]["estimated_duration_s"], 900)
        self.assertEqual(self.run_lock("try", "h", "6000").returncode, 0)
        self.assertEqual(self.snap()["holders"][0]["estimated_release_epoch_s"], original)
        self.assertEqual(self.run_lock("heartbeat", "h", "--eta-min", "5").returncode, 0)
        updated = self.snap()["holders"][0]["estimated_release_epoch_s"]
        self.assertAlmostEqual(updated - int(time.time()), 300, delta=3)
        self.assertEqual(self.run_lock("heartbeat", "h").returncode, 0)
        self.assertEqual(self.snap()["holders"][0]["estimated_release_epoch_s"], updated)
        self.assertEqual(self.run_lock("release", "h").returncode, 0)
        self.assertEqual(self.run_lock("try", "w", "9000").returncode, 0)
        granted = self.snap()["holders"][0]
        self.assertAlmostEqual(granted["estimated_release_epoch_s"] - int(time.time()), 900, delta=3)
        snap = gt.build(self.locks, swap=False, now=granted["estimated_release_epoch_s"] + 60)
        self.assertEqual(snap["holders"][0]["estimated_remaining_s"], -60)
        self.assertIn("+1m00s", "\n".join(t for t, _ in gt.render(snap, 80)))

    def test_estimate_with_implicit_exclusive_and_invalid_input(self):
        for args in (("--eta-min",), ("--eta-min", "0"), ("--eta-min", "1.5"), ("--eta-min", "1000000")):
            self.assertEqual(self.run_lock("try", "h", *args).returncode, 2)
        self.assertEqual(self.snap()["holders"], [])
        self.assertEqual(self.snap()["queue"], [])
        self.assertEqual(self.run_lock("try", "h", "--eta-min", "08").returncode, 0)
        holder = self.snap()["holders"][0]
        self.assertTrue(holder["exclusive"])
        self.assertAlmostEqual(holder["estimated_remaining_s"], 480, delta=3)

    def test_priority_and_spending_accumulated_age(self):
        # Tickets that reached high on their own (a, b, c long ago, d recently) keep their level as the others get their
        # turns; a granted through aging spends the one level it used only on later arrivals of its class still below
        # it (e). The fresh high ticket waits only for those that arrived before it. (Before 2026-12-05 the cohort lost
        # its whole wait, so urgent went before b and c; on 2026-12-05 d was also charged for arriving after a had aged.)
        a = self.ticket("a", 2000, waited=36002)
        b = self.ticket("b", 2000, waited=36001)
        c = self.ticket("c", 2000, waited=36000)
        d = self.ticket("d", 2000, waited=2400)
        self.ticket("e", 2000, waited=1000)
        urgent = self.ticket("urgent", 9000, waited=60)
        urgent.write_text("9000\npriority: high\n")
        b_poll, d_poll = b.stat().st_mtime, d.stat().st_mtime
        before = self.snap()["queue"]
        self.assertEqual([(q["name"], q["effective_priority"]) for q in before],
                         [("a", "high"), ("b", "high"), ("c", "high"), ("d", "high"), ("urgent", "high"),
                          ("e", "normal")])
        result = self.run_lock("try", "a", "2000")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(a.exists())
        self.assertTrue(b.exists() and c.exists())
        self.assertNotIn("age_since", b.read_text() + c.read_text())
        self.assertAlmostEqual(b.stat().st_mtime, b_poll, delta=0.01)
        self.assertAlmostEqual(d.stat().st_mtime, d_poll, delta=0.01)
        after = gt.build(self.locks, swap=False)["queue"]
        self.assertEqual([(q["name"], q["effective_priority"]) for q in after],
                         [("b", "high"), ("c", "high"), ("d", "high"), ("urgent", "high"), ("e", "normal")])
        self.assertNotIn("age_since", d.read_text())
        self.assertAlmostEqual(after[2]["priority_credit_s"], 2400, delta=15)
        self.assertLess(after[4]["priority_credit_s"], 5)          # floor zero
        self.assertGreater(after[4]["priority_next_in_s"], gt.PRIORITY_AGE - 5)
        # the earlier arrivals drain, then urgent: only tickets that arrived before it can stay ahead of a fresh high one
        for name in ("b", "c", "d"):
            self.assertEqual(self.run_lock("try", name, "2000").returncode, 0, name)
        self.assertEqual([q["name"] for q in gt.build(self.locks, swap=False)["queue"]], ["urgent", "e"])
        now = int(self.now)
        for passed, expected in ((0, "low"), (1, "normal"), (2, "high")):
            self.assertEqual(gt.ticket_priority(now - passed * gt.PRIORITY_AGE, "8000\npriority: low\n", now, 0)
                             ["effective_priority"], expected)

    def test_aging_is_per_ticket_and_not_reset_by_unrelated_grants(self):
        # 2026-12-05: every grant of a normal ticket that had waited 30+ min reset the credit of the whole queue
        # (one shared BOOST clock), so low tickets never reached high while normal tickets kept arriving.
        l1 = self.ticket("l1", 2000, waited=3000)
        l2 = self.ticket("l2", 2000, waited=2990)
        n1 = self.ticket("n1", 2000, waited=2700)
        n2 = self.ticket("n2", 2000, waited=2400)
        for t in (l1, l2):
            t.write_text("2000\npriority: low\n")
        self.assertEqual([(q["name"], q["effective_priority"]) for q in self.snap()["queue"]],
                         [("n1", "high"), ("n2", "high"), ("l1", "normal"), ("l2", "normal")])
        result = self.run_lock("try", "n1", "2000")            # first in line at its own level: not through aging
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        after = {q["name"]: q for q in gt.build(self.locks, swap=False)["queue"]}
        self.assertEqual({n: q["effective_priority"] for n, q in after.items()},
                         {"n2": "high", "l1": "normal", "l2": "normal"})
        for name, waited in (("l1", 3000), ("l2", 2990), ("n2", 2400)):
            self.assertAlmostEqual(after[name]["priority_credit_s"], waited, delta=15, msg=name)
        later = gt.build(self.locks, swap=False, now=self.now + 700)["queue"]
        self.assertEqual([(q["name"], q["effective_priority"]) for q in later],
                         [("l1", "high"), ("l2", "high"), ("n2", "high")])

    def test_aged_grant_spends_used_levels_on_its_own_class_only(self):
        l1 = self.ticket("l1", 2000, waited=4300)
        l2 = self.ticket("l2", 2000, waited=4200)
        l3 = self.ticket("l3", 2000, waited=600)
        n2 = self.ticket("n2", 2000, waited=2400)
        self.ticket("n3", 2000, waited=300)
        for t in (l1, l2, l3):
            t.write_text("2000\npriority: low\n")
        self.assertEqual([(q["name"], q["effective_priority"]) for q in self.snap()["queue"]],
                         [("l1", "high"), ("l2", "high"), ("n2", "high"), ("n3", "normal"), ("l3", "low")])
        n2_poll = n2.stat().st_mtime
        result = self.run_lock("try", "l1", "2000")            # passes n2 and n3 only through aging
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        after = {q["name"]: q for q in gt.build(self.locks, swap=False)["queue"]}
        self.assertEqual({n: q["effective_priority"] for n, q in after.items()},
                         {"l2": "high", "n2": "high", "n3": "normal", "l3": "low"})
        self.assertAlmostEqual(after["l2"]["priority_credit_s"], 4200, delta=15)   # its cohort keeps its level
        self.assertLess(after["l3"]["priority_credit_s"], 5)    # a later one of its class pays 2 levels, floor zero
        self.assertAlmostEqual(after["n2"]["priority_credit_s"], 2400, delta=15)
        self.assertAlmostEqual(after["n3"]["priority_credit_s"], 300, delta=15)
        self.assertAlmostEqual(n2.stat().st_mtime, n2_poll, delta=0.01)
        self.assertNotIn("age_since", n2.read_text())

    def test_aged_grant_never_charges_earlier_or_self_aged_peers(self):
        # 2026-12-06: vc22_seg (low, arrived 00:05:14) reached high by itself at 01:05:14 but was charged two levels at
        # 01:05:37 because it had arrived after the granted low reached high; at 01:18:08 a later low passed it and
        # charged it again (now below that one's level), so the oldest low kept losing its credit to newer ones.
        x = self.ticket("x", 2000, waited=7300)                   # high since 3700 s ago
        t = self.ticket("t", 2000, waited=3650)                   # arrived after x reached high, high by itself
        e = self.ticket("e", 2000, waited=9000)                   # oldest, but already charged once: low now
        late = self.ticket("late", 2000, waited=1000)
        self.ticket("n", 2000, waited=100)
        for f in (x, t, late):
            f.write_text("2000\npriority: low\n")
        e.write_text(f"2000\npriority: low\nage_since: {int(self.now) - 700}\n")
        self.assertEqual([(q["name"], q["effective_priority"]) for q in self.snap()["queue"]],
                         [("x", "high"), ("t", "high"), ("n", "normal"), ("e", "low"), ("late", "low")])
        result = self.run_lock("try", "x", "2000")               # passes n (and e) through aging
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        after = {q["name"]: q for q in gt.build(self.locks, swap=False)["queue"]}
        self.assertAlmostEqual(after["t"]["priority_credit_s"], 3650, delta=15)   # earned its level itself
        self.assertAlmostEqual(after["e"]["priority_credit_s"], 700, delta=15)    # arrived before x: never charged
        self.assertLess(after["late"]["priority_credit_s"], 5)                    # later and below: pays 2 levels

    def test_aged_low_cohort_drains_before_later_exclusive_normals(self):
        # 2026-12-05: six low 16 GB shares aged to high together; with steady exclusive normal arrivals every grant of
        # one of them used to send the other five back to low, so they drained one per hour.
        pool = 100000
        (self.home / "llm-serving/bin/gpu-pool").write_text(f"#!/bin/sh\necho {pool}\n")
        lows = [self.ticket(f"low{i}", 16000, waited=7300 - i) for i in range(6)]   # high since ~1 h
        for t in lows:
            t.write_text("16000\npriority: low\n")
        self.ticket("n1", pool, waited=3000)     # exclusive normals that arrived after the lows had aged: high too
        self.ticket("n2", pool, waited=1900)
        self.assertEqual([q["name"] for q in self.snap()["queue"]], [f"low{i}" for i in range(6)] + ["n1", "n2"])
        for i in range(6):
            self.ticket(f"fresh{i}", pool, waited=0)       # another exclusive normal keeps arriving
            result = self.run_lock("try", f"low{i}", "16000")
            self.assertEqual(result.returncode, 0, f"low{i}: " + result.stdout + result.stderr)
            self.assertEqual(self.run_lock("try", "n1", "all").returncode, 1)
            rest = gt.build(self.locks, swap=False)["queue"]
            self.assertEqual([q["name"] for q in rest][:5 - i], [f"low{j}" for j in range(i + 1, 6)])
            self.assertTrue(all(q["effective_priority"] == "high" for q in rest[:5 - i]))
        self.assertEqual(len(self.snap()["holders"]), 6)
        self.assertEqual([q["name"] for q in self.snap()["queue"]][:2], ["n1", "n2"])

    def test_managed_slices_yield_to_another_actual_grant(self):
        started = self.home / "slices-started"
        finish_first = self.home / "finish-first"
        job = ('printf "%s\\n" "$GPU_LOCK_SLICE" >> "$1"; '
               'if [[ "$GPU_LOCK_SLICE" == 1 ]]; then while [[ ! -f "$2" ]]; do sleep 0.05; done; fi')
        runner = subprocess.Popen([str(LOCK_SCRIPT), "run", "a", "8000", "--priority", "high", "--slices", "2",
                                   "--", "/bin/zsh", "-c", job, "job", str(started), str(finish_first)],
                                  env=self.lock_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.procs.append(runner)
        self.wait_for(started.exists)
        self.assertEqual(self.snap()["holders"][0]["slice"], 1)
        self.assertEqual(self.run_lock("try", "a", "8000").returncode, 5)
        self.ticket("b", 1000, waited=60)
        finish_first.touch()
        self.wait_for(lambda: any(q["name"] == "a" and q["yielding"] for q in self.snap()["queue"]))
        self.assertEqual(started.read_text().splitlines(), ["1"])
        self.assertEqual(self.run_lock("try", "b", "1000").returncode, 0)
        self.assertEqual(runner.wait(timeout=10), 0)
        self.assertEqual(started.read_text().splitlines(), ["1", "2"])
        self.assertEqual([h["name"] for h in self.snap()["holders"]], ["b"])
        self.assertFalse(self.snap()["queue"])

    def test_managed_deadline_kills_ignoring_worker_group(self):
        worker_pid = self.home / "worker-pid"
        command = 'trap "" TERM; echo $$ > "$1"; /bin/sleep 30 & wait'
        start = time.monotonic()
        result = subprocess.run([str(LOCK_SCRIPT), "run", "lease", "8000", "--", "/bin/zsh", "-c",
                                 command, "job", str(worker_pid)],
                                env=self.lock_env(GPU_LOCK_TEST_LEASE_S="3"), capture_output=True, text=True,
                                timeout=10)
        self.assertEqual(result.returncode, 124, result.stdout + result.stderr)
        self.assertIn("lease deadline", result.stderr)
        self.assertLess(time.monotonic() - start, 8)
        self.assertFalse(self.snap()["holders"])
        with self.assertRaises(ProcessLookupError):
            os.killpg(int(worker_pid.read_text()), 0)

    def test_guard_cleans_up_if_runner_is_killed(self):
        marker = self.home / "orphan-pgid"
        commands = 'echo $$ > "$1"; /bin/sleep 30'
        runner = subprocess.Popen([str(LOCK_SCRIPT), "run", "orphan", "8000",
                                   "--", "/bin/zsh", "-c", commands, "job", str(marker)],
                                  env=self.lock_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.procs.append(runner)
        self.wait_for(lambda: marker.exists() and marker.stat().st_size)
        pgid = int(marker.read_text())
        runner.kill()
        runner.wait(timeout=10)
        self.wait_for(lambda: not (self.locks / "holders/orphan").exists())
        with self.assertRaises(ProcessLookupError):
            os.killpg(pgid, 0)

    def test_deadlocks_flagged(self):
        a, b = self.spawn(), self.spawn()
        self.holder("x", 5000, shell=a.pid)
        self.holder("y", 5000, shell=b.pid)
        self.ticket("x", 8000)                                     # both want to grow into each other
        self.ticket("y", 8000)
        s = self.snap()
        self.assertEqual({q["name"]: q["status"] for q in s["queue"]}, {"x": "deadlock", "y": "deadlock"})
        self.assertEqual({q["name"]: q["grow_from"] for q in s["queue"]}, {"x": 5000, "y": 5000})

    def test_waiting_process_and_self_wait_deadlock(self):
        fake = self.home / "fakebin/gpu-lock"                      # a stand-in that only sleeps
        fake.parent.mkdir()
        fake.write_text("#!/bin/sh\nsleep 30\n")
        fake.chmod(0o755)
        shell = self.spawn("/bin/sh", "-c", f"{fake} acquire w 8000; true")   # `; true` keeps sh as the parent
        self.holder("h", 5000, shell=shell.pid)                    # the same script already holds 5000
        self.ticket("w", 8000)
        for _ in range(100):
            waiting = gt.waiting_procs(gt.processes()).get("w")
            if waiting:
                break
            time.sleep(0.05)
        self.assertTrue(waiting)
        q = self.snap()["queue"][0]
        self.assertEqual(q["pids"], waiting)
        self.assertEqual(q["status"], "deadlock")
        self.assertIn("exit 4", q["reason"])

    def test_read_only_and_busy_mutex(self):
        live = self.spawn()
        self.holder("h", 4000, shell=live.pid)
        self.ticket("w", 7000)
        (self.locks / "turns/w").write_text(f"{int(self.now)}\n")
        before = tree(self.locks)
        r = self.run_top("--json", "--no-swap")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(json.loads(r.stdout)["state"]["consistent"])
        self.run_top("--once", "--no-swap")
        self.assertEqual(tree(self.locks), before)
        # gpu-lock holds its mutex: shown as busy, without waiting for it or touching it
        (self.locks / "mutex").mkdir()
        before = tree(self.locks)
        t0 = time.time()
        r = self.run_top("--json", "--no-swap")
        self.assertLess(time.time() - t0, 10)
        s = json.loads(r.stdout)
        self.assertTrue(s["state"]["busy"])
        self.assertLessEqual(s["state"]["mutex_age_s"], 5)
        self.assertEqual([h["name"] for h in s["holders"]], ["h"])   # last read still shown
        self.assertEqual(tree(self.locks), before)
        self.assertIn("STATE BUSY", self.run_top("--once", "--no-swap").stdout)

    def test_half_written_and_vanishing_files(self):
        self.holder("h", 0, raw="")                                # caught between truncate and write
        self.ticket("w", 1000).write_text("")
        s = self.snap()
        self.assertTrue(s["state"]["busy"])                        # retried, still partial: not a consistent read
        self.assertTrue(s["holders"][0]["partial"])
        self.assertEqual(s["holders"][0]["mb"], POOL)               # gpu-lock's mb_of: no number = the whole pool
        self.assertTrue(s["queue"][0]["partial"])
        # concurrent rewrites, creations and deletions never break a read
        stop = threading.Event()

        def churn():
            i = 0
            while not stop.is_set():
                i += 1
                p = self.locks / "holders" / f"c{i % 3}"
                with open(p, "w") as f:
                    f.write("2000 since 2026-11-21 10:00:00\n")
                    f.flush()
                    f.write("chain: 1\nagent: 1 x\n")
                t = self.locks / "queue" / f"{1000 + i % 5}-q{i % 5}"
                t.write_text("1500\n")
                if i % 2:
                    with contextlib.suppress(FileNotFoundError):
                        os.remove(p)
                        os.remove(t)

        th = threading.Thread(target=churn)
        th.start()
        try:
            for _ in range(25):
                s = gt.build(self.locks, swap=False)
                for h in s["holders"]:
                    self.assertIn(h["mb"], (2000, POOL))
                for q in s["queue"]:
                    self.assertIn(q["mb"], (1500, 1000, POOL))
        finally:
            stop.set()
            th.join()

    def test_text_mode_pipe_and_missing_dir(self):
        self.holder("h", POOL, shell=self.dead_pid())
        r = self.run_top("--no-swap")                              # stdout is a pipe: prints once and exits
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("HOLDERS (1)", r.stdout)
        self.assertRegex(r.stdout, r"h\s+all\s")
        self.assertIn("leaked share", r.stdout)
        self.assertIn("memory (measured, not reservations): wired 5000 MB", r.stdout)
        os.rename(self.locks, self.home / "gone")
        r = self.run_top("--json", "--no-swap")
        self.assertEqual(r.returncode, 1)
        self.assertIn("error", json.loads(r.stdout))
        self.assertEqual(self.run_top("-d", "0").returncode, 2)

    def test_llama_swap_events_and_client_rule(self):
        def msg(t, data):
            return b"data:" + json.dumps({"type": t, "data": json.dumps(data)}).encode() + b"\n\n"
        reqs = [{"model": "m1", "req_path": "/v1/chat/completions", "elapsed_ms": 4200, "remote_ip": "127.0.0.1",
                 "req_headers": {"X-Forwarded-For": "9.9.9.9, 127.0.0.1", "Authorization": "Bearer xyz"}},
                {"model": "m2", "req_path": "/v1/embeddings", "elapsed_ms": 10, "remote_ip": "127.0.0.1"}]
        buf = (b"HTTP/1.1 200 OK\r\n\r\nevent:message\n" + msg("modelStatus", [{"id": "a", "state": "ready"},
                                                                              {"id": "b", "state": "stopped"}])
               + msg("pauseChanged", {"paused": True}) + msg("inflight", {"operation": "snapshot", "requests": reqs})
               + b"data:{not json\n")
        got = gt.parse_events(buf)
        self.assertEqual(got["models"], [{"id": "a", "state": "ready"}])
        self.assertTrue(got["paused"])
        self.assertEqual([(r["model"], r["remote"], r["elapsed_s"]) for r in got["inflight"]],
                         [("m1", True, 4), ("m2", False, 0)])
        self.assertNotIn("xyz", json.dumps(got))                   # request headers are never passed on
        self.assertEqual(gt.parse_events(b"HTTP/1.1 200 OK\r\n\r\n" + msg("pauseChanged", {"paused": False})),
                         {"paused": False})
        inflight = load(ROOT / "bin/lsw-inflight", "lsw_inflight")
        self.assertEqual(gt.LOCAL, inflight.LOCAL)
        for r in reqs + [{"remote_ip": "1.1.1.1"}, {"req_headers": {"X-Real-Ip": "8.8.4.4"}}, {}]:
            self.assertEqual(gt.client(r), inflight.client(r))

    # ---- users' requests are never cut off by agent work (2026-12-04)
    def users(self, *reqs, models=None):
        """A llama-swap snapshot for bin/lsw-inflight --snapshot-file; returns the GPU_LOCK_INFLIGHT_CMD using it."""
        f = self.home / "snapshot.json"
        f.write_text(json.dumps({"requests": list(reqs), "models": models}))
        return f"{ROOT / 'bin/lsw-inflight'} --snapshot-file {f}"

    @staticmethod
    def req(rid, nbytes, elapsed_s, model="qwen4", ip="9.9.9.9"):
        return {"id": str(rid), "timestamp": f"t{rid}", "model": model, "req_path": "/v1/chat/completions",
                "remote_ip": "127.0.0.1", "req_headers": {"X-Forwarded-For": ip}, "resp_bytes": nbytes,
                "elapsed_ms": elapsed_s * 1000}

    def run_users_lock(self, cmd, *args, **env):
        return subprocess.run([str(LOCK_SCRIPT), *args], env=self.lock_env(GPU_LOCK_INFLIGHT_CMD=cmd, **env),
                              capture_output=True, text=True, timeout=30)

    def test_exclusive_waits_for_a_streaming_user_answer_without_time_limit(self):
        ready = [{"id": "qwen4", "state": "ready"}]
        cmd = self.users(self.req(1, 52000, 1500), models=ready)          # a 25-minute thinking answer, streaming
        (self.locks / "drain-since").write_text(str(int(time.time()) - 3600))   # the old limit (120 s) long passed
        for nbytes in (52000, 60000, 61000):
            cmd = self.users(self.req(1, nbytes, 1500), models=ready)
            r = self.run_users_lock(cmd, "try", "x")
            self.assertEqual(r.returncode, 1, r.stdout)
            self.assertIn("waiting for 1 user request(s) on llama-swap [qwen4]", r.stdout)
            self.assertNotIn("would pause", r.stdout)
            self.assertFalse((self.locks / "holders/x").exists())
        r = self.run_users_lock(self.users(self.req(2, 0, 30, ip="127.0.0.1"), models=ready), "try", "x")
        self.assertEqual(r.returncode, 0, r.stdout)                        # the answer ended (agents' own: no wait)
        self.assertIn("(test) would pause llama-swap", r.stdout)
        self.assertFalse((self.locks / "user-cutoffs.log").exists())
        self.assertFalse((self.locks / "drain-since").exists())

    def test_acquire_keeps_queueing_while_a_user_streams_then_gets_the_gap(self):
        ready = [{"id": "qwen4", "state": "ready"}]
        cmd = self.users(self.req(1, 100, 60), models=ready)
        p = subprocess.Popen([str(LOCK_SCRIPT), "acquire", "x"], stdout=subprocess.PIPE, text=True,
                             env=self.lock_env(GPU_LOCK_INFLIGHT_CMD=cmd))
        self.procs.append(p)
        self.wait_for(lambda: list((self.locks / "queue").glob("*-x")))
        time.sleep(1)
        self.assertIsNone(p.poll())                                        # still waiting, nothing granted
        self.assertFalse((self.locks / "holders/x").exists())
        self.users(models=ready)                                           # the answer has finished
        out, _ = p.communicate(timeout=20)                                 # next poll (5 s while users stream)
        self.assertEqual(p.returncode, 0, out)
        self.assertIn("waiting for 1 user request(s)", out)
        self.assertIn("(test) would pause llama-swap", out)

    def test_stuck_user_request_safety_valve_is_logged(self):
        ready = [{"id": "qwen4", "state": "ready"}]
        state = self.locks / "user-requests.json"
        state.write_text(json.dumps({"1@t1": [500, time.time() - 4000]}))   # no new bytes for 66 min
        cmd = self.users(self.req(1, 500, 5000), models=ready)
        r = self.run_users_lock(cmd, "try", "x")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("safety valve", r.stdout)
        self.assertIn("stuck: qwen4", r.stdout)
        self.assertIn("no response bytes for 67 min", (self.locks / "user-cutoffs.log").read_text())
        self.run_lock("release", "x")
        state.write_text(json.dumps({"1@t1": [500, time.time() - 4000]}))
        r = self.run_users_lock(cmd, "try", "y", GPU_LOCK_USER_STALL_S="0")   # 0 = never treat a stall as stuck
        self.assertEqual(r.returncode, 1, r.stdout)
        r = self.run_users_lock(cmd, "try", "y", GPU_LOCK_USER_STALL_S="0", GPU_LOCK_USER_MAX_S="3600")
        self.assertEqual(r.returncode, 0, r.stdout)                        # optional hard ceiling
        self.assertIn("ceiling 60 min", r.stdout)

    def test_user_request_queued_for_an_unloaded_model_does_not_deadlock(self):
        # e.g. it waits for room a growing holder's placeholders keep, while that holder waits to pause
        cmd = self.users(self.req(1, 0, 400, model="big"), models=[{"id": "small", "state": "ready"}])
        r = self.run_users_lock(cmd, "try", "x")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("queued: big", r.stdout)
        # the same request while its model loads (or is in prefill) is waited for
        self.run_lock("release", "x")
        cmd = self.users(self.req(1, 0, 400, model="big"), models=[{"id": "big", "state": "starting"}])
        self.assertEqual(self.run_users_lock(cmd, "try", "x").returncode, 1)

    def lsw_apply_env(self):
        """A fake llama-swap install for bin/lsw-apply: config dir, launchctl/curl/llama-swap stand-ins, a process
        named llama-swap whose pid serve.sh would have recorded. Returns (env, marker of a restart)."""
        lsw = self.home / "llm-serving/platform/llama-swap"
        (lsw / "conf.d").mkdir(parents=True)
        (lsw / "config.yaml").write_text("models: {}\nx: ${env.LLM_MODELS}\n")
        (lsw / "conf.d/a.yaml").write_text("models: {}\n")
        (lsw / ".api_key").write_text("k\n")
        (lsw / "env.sh").write_text(f"export LSW_GPU_POOL={POOL} LLM_MODELS=/m\n")
        fb = self.home / "fakebin"
        fb.mkdir(exist_ok=True)
        restarted = self.home / "restarted"
        for name, body in {"launchctl": f'echo "$@" >> {restarted}',
                           "curl": "echo '{\"running\": [{\"model\": \"m\", \"state\": \"ready\"}]}'",
                           "llama-swap": "exit 0"}.items():
            (fb / name).write_text(f"#!/bin/sh\n{body}\n")
            (fb / name).chmod(0o755)
        self.holder("ap", POOL)
        env = self.lock_env(PATH=f"{fb}:/usr/bin:/bin:/usr/sbin:/sbin", GPU_LOCK_INFLIGHT_CMD=self.users(models=None))
        return env, restarted

    def test_lsw_apply_skips_a_no_op_restart_and_waits_for_users(self):
        env, restarted = self.lsw_apply_env()
        apply = [str(ROOT / "bin/lsw-apply")]
        h = subprocess.run(apply + ["--config-hash"], env=env, capture_output=True, text=True).stdout.strip()
        self.assertRegex(h, r"^[0-9a-f]{64}$")
        run = self.home / "run"
        run.mkdir()
        (run / "llama-swap").write_text("#!/bin/sh\nsleep 60\n")
        (run / "llama-swap").chmod(0o755)
        swap = self.spawn(str(run / "llama-swap"))                      # "the running llama-swap"
        (self.locks / "lsw-config.started").write_text(f"{h} {swap.pid} {int(time.time())}\n")
        r = subprocess.run(apply + ["ap"], env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("config unchanged", r.stdout)
        self.assertFalse(restarted.exists())
        # a changed config restarts, but only after the user's answer has ended
        (self.home / "llm-serving/platform/llama-swap/conf.d/a.yaml").write_text("models: {b: {}}\n")
        env["GPU_LOCK_INFLIGHT_CMD"] = self.users(self.req(1, 900, 700), models=[{"id": "qwen4", "state": "ready"}])
        p = subprocess.Popen(apply + ["ap"], env=env, stdout=subprocess.PIPE, text=True)
        self.procs.append(p)
        time.sleep(3)
        self.assertIsNone(p.poll())
        self.assertFalse(restarted.exists())
        self.users(models=[{"id": "qwen4", "state": "ready"}])
        out, _ = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 0, out)
        self.assertIn("waiting for 1 user request(s) on llama-swap [qwen4] to finish before restarting", out)
        self.assertIn("kickstart -k", restarted.read_text())

    # ---- resident (preloaded) models (2026-12-05): kept while users are around, unloaded for queued work after
    # GPU_LOCK_RESIDENT_IDLE_S of user idleness, reloaded when a user comes back
    def activity(self, *rows):
        """llama-swap's activity log stand-in: rows of (seconds ago, model, client ip, duration s)."""
        import sqlite3
        db = self.home / f"activity-{len(list(self.home.glob('activity-*')))}.sqlite"
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE activity (id INTEGER PRIMARY KEY, ts_created INTEGER, model_id TEXT, src TEXT, "
                    "duration_ms INTEGER)")
        for ago, model, ip, dur in rows:
            con.execute("INSERT INTO activity (ts_created, model_id, src, duration_ms) VALUES (?, ?, ?, ?)",
                        (int(time.time() - ago), model, f"xff:{ip}", dur * 1000))
        con.commit()
        con.close()
        return str(db)

    def resident_lock(self, **env):
        """gpu-lock with a resident model res of 5000 MB in the 10000 MB pool (shared shares beside it: 5000)."""
        base = dict(GPU_LOCK_PRELOAD="res:5000", GPU_LOCK_NO_WATCH="1", **env)
        return lambda *a, **e: subprocess.run([str(LOCK_SCRIPT), *a], env=self.lock_env(**dict(base, **e)),
                                              capture_output=True, text=True, timeout=30)

    def test_shared_shares_leave_room_for_the_resident_model_while_users_are_around(self):
        caps = self.home / "caps"                                          # lsw-capacities stand-in
        caps.write_text("#!/bin/sh\necho '" + json.dumps({"pool": POOL, "preload": ["res", "emb"], "models": {
            "res": {"gpu": 5000, "evict_cost": 100}, "emb": {"gpu": None, "evict_cost": 0}}}) + "'\n")
        caps.chmod(0o755)
        busy = self.activity((120, "res", "9.9.9.9", 30), (5, "res", "127.0.0.1", 1))   # a user until 90 s ago
        lock = lambda *a, **e: subprocess.run([str(LOCK_SCRIPT), *a], env=self.lock_env(**dict(  # noqa: E731
            dict(GPU_LOCK_CAPACITIES_CMD=str(caps), GPU_LOCK_ACTIVITY_DB=busy, GPU_LOCK_NO_WATCH="1"), **e)),
            capture_output=True, text=True, timeout=30)
        self.assertEqual(lock("try", "a", "3000").returncode, 0)
        r = lock("try", "b", "2500")                                       # 3000 + 2500 -> 6000 MB of placeholders
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("leave room for the resident model(s) res", r.stdout)
        self.assertIn("a user used them 1 min ago", r.stdout)
        self.assertEqual(lock("cancel", "b").returncode, 0)
        self.assertEqual(lock("try", "b", "2000").returncode, 0)          # exactly 5000: fits
        r = lock("try", "c", "6000", "--fit-resident")                    # never fits beside it, caller prefers exit 4
        self.assertEqual(r.returncode, 4, r.stdout)
        self.assertIn("at most 5000 MB", r.stdout)
        self.assertEqual(list((self.locks / "queue").glob("*-c")), [])
        r = lock("try", "c", "20000")                                      # more than the whole pool: fail fast
        self.assertEqual(r.returncode, 2, r.stdout)
        self.assertIn("more than the whole pool", r.stdout)
        r = lock("try", "a", "4000")                                       # growing past the limit waits
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertEqual(lock("cancel", "a").returncode, 0)
        self.assertFalse((self.locks / "resident.log").exists())          # nothing evicted
        for n in ("a", "b"):
            lock("release", n)
        self.assertEqual(lock("try", "v", "3000", "--via-swap").returncode, 0)   # llama-swap's own model counts too
        r = lock("try", "w", "3000", "--via-swap")                         # 2026-12-05: 27000 + 11000 --via-swap
        self.assertEqual(r.returncode, 1, r.stdout)                        # evicted Qwen4; now it waits
        self.assertIn("leave room for the resident model(s) res", r.stdout)
        lock("cancel", "w")
        lock("release", "v")
        self.assertEqual(lock("try", "x").returncode, 0)                  # exclusive may unload it

    def test_idle_eviction_only_after_the_grace_period_and_never_while_a_user_streams(self):
        idle = self.activity((3600, "res", "9.9.9.9", 30), (10, "res", "127.0.0.1", 5))   # agents' use does not count
        lock = self.resident_lock(GPU_LOCK_ACTIVITY_DB=idle)
        self.assertEqual(lock("try", "a", "3000").returncode, 0)
        cmd = self.users(self.req(1, 100, 30, model="other"), models=[{"id": "other", "state": "ready"}])
        r = lock("try", "b", "4000", GPU_LOCK_INFLIGHT_CMD=cmd)          # a user streams (any model): no eviction
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("1 user request(s) in flight [other]", r.stdout)
        r = lock("try", "b", "4000", GPU_LOCK_RESIDENT_IDLE_S="7200")     # within a longer grace: no eviction
        self.assertEqual(r.returncode, 1, r.stdout)
        r = lock("try", "b", "4000")                                       # idle 59 min > 10 min: both run together
        self.assertEqual(r.returncode, 0, r.stdout)
        log = (self.locks / "resident.log").read_text()
        self.assertIn("idle eviction: b granted 4000 MB; resident model(s) res may be unloaded (no user request for 59 min)", log)
        self.assertTrue((self.locks / "resident-evicted").exists())

    def test_uses_resident_share_pins_the_resident_model_and_blocks_exclusive(self):
        # local-worker on the resident model (2026-12-13): a 1 MB --uses-resident share; agents' requests are local, so
        # without it a queued share could evict the resident between two of the worker's requests (users "idle")
        idle = self.activity((3600, "res", "9.9.9.9", 30), (5, "res", "127.0.0.1", 5))
        lock = self.resident_lock(GPU_LOCK_ACTIVITY_DB=idle)
        r = lock("try", "w", "1", "--uses-resident")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        held = (self.locks / "holders" / "w").read_text()
        self.assertIn("uses_resident: yes", held)
        self.assertIn("ballast: no", held)                                 # implies --via-swap: no placeholder
        r = lock("try", "big", "6000")                                     # users idle, but w works on res
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("w work(s) on them (--uses-resident)", r.stdout)
        r = lock("try", "x")                                               # exclusive (would pause llama-swap) waits
        self.assertEqual(r.returncode, 1, r.stdout)
        lock("cancel", "x")
        self.assertEqual(lock("try", "small", "4000").returncode, 0)       # beside res: 4000 + 1 + 5000 <= 10000
        lock("release", "small")
        self.assertFalse((self.locks / "resident.log").exists())          # nothing evicted while w held
        lock("release", "w")
        r = lock("try", "big", "6000")                                     # w gone: idle eviction as before
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("idle eviction: big granted 6000 MB", (self.locks / "resident.log").read_text())
        r = lock("try", "w2", "1", "--uses-resident")                      # res does not fit beside big: wait
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("w2 work(s) on them", r.stdout)
        r = lock("try", "c", "3000")                                       # a queued w2 stops further evictions
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("w2 work(s) on them (--uses-resident)", r.stdout)
        lock("cancel", "c")
        lock("release", "big")
        self.assertEqual(lock("try", "w2", "1", "--uses-resident").returncode, 0)
        r = lock("try", "y", "all", "--uses-resident")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)

    def test_oversized_share_is_not_starved_and_does_not_block_others(self):
        # user: "if a request needs more than the resident model leaves, does it deadlock?"
        busy = self.activity((120, "res", "9.9.9.9", 30))
        lock = self.resident_lock(GPU_LOCK_ACTIVITY_DB=busy)
        self.ticket("big", 6000, waited=3000)                              # queued long ago (past backfill protection)
        r = lock("try", "big", "6000")
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("can only fit with the resident model(s) res unloaded", r.stdout)
        r = lock("try", "small", "5000")                                   # it neither keeps room nor blocks backfill
        self.assertEqual(r.returncode, 0, r.stdout)
        lock = self.resident_lock(GPU_LOCK_ACTIVITY_DB=self.activity((3600, "res", "9.9.9.9", 30)))   # users idle
        r = lock("try", "big", "6000")                                     # eligible now; 5000 free: waits for memory
        self.assertEqual(r.returncode, 1, r.stdout)
        r = lock("try", "late", "1000")                                    # an ordinary request again: it drains holders
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("backfill blocked by big", r.stdout)
        lock("cancel", "late")
        lock("release", "small")
        r = lock("try", "big", "6000")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("idle eviction: big granted 6000 MB", (self.locks / "resident.log").read_text())

    def test_returning_user_gets_holders_to_yield_and_the_model_back(self):
        marker = self.home / "warm.log"
        warm = self.home / "warm"
        warm.write_text(f"#!/bin/sh\necho \"$@\" >> {marker}\n")
        warm.chmod(0o755)
        idle = self.activity((3600, "res", "9.9.9.9", 30))
        lock = self.resident_lock(GPU_LOCK_ACTIVITY_DB=idle, GPU_LOCK_WARM_CMD=str(warm), GPU_LOCK_TEST_SWAP_MODELS="",
                                  GPU_LOCK_TEST_OTHER_CAP="0")
        loaded = dict(GPU_LOCK_TEST_SWAP_MODELS="res:ready")
        self.assertEqual(lock("try", "a", "3000", "--priority", "low", **loaded).returncode, 0)
        self.assertEqual(lock("try", "b", "3000", "--priority", "low", **loaded).returncode, 0)    # idle eviction
        self.assertEqual(lock("try", "h", "1000", "--priority", "high", **loaded).returncode, 0)
        lock("status")                                                     # res is out now; 7000 held: does not fit
        self.assertFalse(marker.exists())
        # the user sends a message to res: llama-swap queues it (placeholders are never evicted) until there is room
        user = self.users(self.req(7, 0, 40, model="res"), models=[{"id": "res", "state": "stopped"}])
        r = lock("status", GPU_LOCK_INFLIGHT_CMD=user)
        self.assertEqual(sorted(p.name for p in (self.locks / "yield").iterdir()), ["a", "b"])   # not the high one
        self.assertIn("user is back (1 request(s) waiting for [res]); asked to yield: a b",
                      (self.locks / "resident.log").read_text())
        r = lock("heartbeat", "a", GPU_LOCK_INFLIGHT_CMD=user)
        self.assertIn("YIELD requested for a", r.stderr)
        r = lock("try", "c", "1000", GPU_LOCK_INFLIGHT_CMD=user)          # no new share beyond the resident's room
        self.assertEqual(r.returncode, 1, r.stdout)
        lock("cancel", "c")
        lock("release", "a", GPU_LOCK_INFLIGHT_CMD=user)                   # 4000 left: res fits now
        self.wait_for(marker.exists)
        self.assertIn("/upstream/res/", marker.read_text())
        self.assertFalse((self.locks / "yield/a").exists())
        lock("status", GPU_LOCK_TEST_SWAP_MODELS="res:ready")             # back: the user's wait is logged
        log = (self.locks / "resident.log").read_text()
        self.assertRegex(log, r"resident model\(s\) back \(repair\); the returning user waited (4\d|5\d) s")
        self.assertFalse((self.locks / "resident-evicted").exists())
        self.assertEqual(list((self.locks / "yield").iterdir()), [])       # requests withdrawn

    def test_no_placeholder_gap_while_a_user_waits_for_a_model_that_does_not_fit(self):
        # 2026-12-05 01:12 drill: the gap of a placeholder change let the user's Qwen4 load beside 43000 MB of jobs
        lock = self.resident_lock()
        queued = lambda m: self.users(self.req(7, 0, 40, model=m), models=[{"id": m, "state": "stopped"}])  # noqa: E731
        self.assertEqual(lock("_no_gap", "6000").returncode, 1)                                # nobody waits
        self.assertEqual(lock("_no_gap", "6000", GPU_LOCK_INFLIGHT_CMD=queued("res")).returncode, 0)  # res: 5000 + 6000
        self.assertEqual(lock("_no_gap", "5000", GPU_LOCK_INFLIGHT_CMD=queued("res")).returncode, 1)  # fits beside: its room
        self.assertEqual(lock("_no_gap", "1000", GPU_LOCK_INFLIGHT_CMD=queued("other")).returncode, 0)  # not resident
        self.assertEqual(lock("try", "v", "1000", "--via-swap").returncode, 0)                 # --via-swap counts too
        self.assertEqual(lock("_no_gap", "5000", GPU_LOCK_INFLIGHT_CMD=queued("res")).returncode, 0)
        self.assertEqual(lock("_no_gap", "4000", GPU_LOCK_INFLIGHT_CMD=queued("res")).returncode, 1)

    def test_resident_is_back_when_ready_not_when_starting_and_is_watched_while_out(self):
        marker = self.home / "warm.log"
        warm = self.home / "warm"
        warm.write_text(f"#!/bin/sh\necho \"$@\" >> {marker}\n")
        warm.chmod(0o755)
        busy = self.activity((60, "res", "9.9.9.9", 10))
        lock = self.resident_lock(GPU_LOCK_ACTIVITY_DB=busy, GPU_LOCK_WARM_CMD=str(warm), GPU_LOCK_TEST_OTHER_CAP="0")
        self.assertEqual(lock("try", "a", "6000", "--priority", "low", GPU_LOCK_TEST_SWAP_MODELS="",
                              GPU_LOCK_ACTIVITY_DB=self.activity((3600, "res", "9.9.9.9", 10))).returncode, 0)
        (self.locks / "resident-evicted").unlink()       # as if llama-swap put it out again after a user's answer
        lock("status", GPU_LOCK_TEST_SWAP_MODELS="")      # out while a share is held: watched again
        self.assertTrue((self.locks / "resident-evicted").exists())
        self.assertIn("out while shares are held", (self.locks / "resident.log").read_text())
        user = self.users(self.req(7, 0, 40, model="res"), models=[{"id": "res", "state": "stopped"}])
        lock("status", GPU_LOCK_TEST_SWAP_MODELS="", GPU_LOCK_INFLIGHT_CMD=user)
        self.assertTrue((self.locks / "yield/a").exists())
        lock("status", GPU_LOCK_TEST_SWAP_MODELS="res:starting")     # loading: the room is there, not back yet
        self.assertFalse((self.locks / "yield/a").exists())
        self.assertNotIn("model(s) back", (self.locks / "resident.log").read_text())
        self.assertTrue((self.locks / "resident-evicted").exists())
        lock("status", GPU_LOCK_TEST_SWAP_MODELS="res:ready")
        self.assertRegex((self.locks / "resident.log").read_text(), r"resident model\(s\) back \(repair\); the returning user waited 4\d s")
        self.assertFalse((self.locks / "resident-evicted").exists())

    def test_user_waiting_for_the_resident_model_goes_before_a_queued_exclusive(self):
        marker = self.home / "warm.log"
        warm = self.home / "warm"
        warm.write_text(f"#!/bin/sh\necho \"$@\" >> {marker}\n")
        warm.chmod(0o755)
        lock = self.resident_lock(GPU_LOCK_WARM_CMD=str(warm), GPU_LOCK_TEST_SWAP_MODELS="", GPU_LOCK_TEST_OTHER_CAP="0",
                                  GPU_LOCK_ACTIVITY_DB=self.activity((60, "res", "9.9.9.9", 10)))
        self.ticket("x", POOL)                                             # an exclusive request waits
        lock("status")                                                     # nobody waits for res: it may pause soon
        self.assertFalse(marker.exists())
        other = self.users(self.req(7, 0, 40, model="other"), models=[{"id": "other", "state": "stopped"}])
        lock("status", GPU_LOCK_INFLIGHT_CMD=other)                        # a user waits, but not for res
        self.assertFalse(marker.exists())
        user = self.users(self.req(8, 0, 40, model="res"), models=[{"id": "res", "state": "stopped"}])
        lock("status", GPU_LOCK_INFLIGHT_CMD=user)                         # a user waits for res: load it
        self.wait_for(marker.exists)
        self.assertIn("/upstream/res/", marker.read_text())

    def test_resident_reload_order_has_no_circular_wait(self):
        marker = self.home / "warm.log"
        warm = self.home / "warm"
        warm.write_text(f"#!/bin/sh\necho \"$@\" >> {marker}\n")
        warm.chmod(0o755)
        busy = self.activity((60, "res", "9.9.9.9", 10))
        idle = self.activity((3600, "res", "9.9.9.9", 10))
        lock = self.resident_lock(GPU_LOCK_WARM_CMD=str(warm), GPU_LOCK_TEST_SWAP_MODELS="", GPU_LOCK_TEST_OTHER_CAP="0")
        self.ticket("big", 6000)
        lock("status", GPU_LOCK_ACTIVITY_DB=idle)                          # users idle and work queued: it may use the room
        self.assertFalse(marker.exists())
        lock("status", GPU_LOCK_ACTIVITY_DB=busy)                          # the waiting share never holds the reload up
        self.wait_for(marker.exists)
        marker.unlink()
        self.wait_for(lambda: subprocess.run(["/bin/kill", "-0", (self.locks / "resident-warm.pid").read_text().strip()],
                                             capture_output=True).returncode != 0)
        r = lock("try", "big", "6000", GPU_LOCK_ACTIVITY_DB=idle)
        self.assertEqual(r.returncode, 0, r.stdout)
        lock("status", GPU_LOCK_ACTIVITY_DB=idle)                          # held: no room for res
        self.assertFalse(marker.exists())
        lock("release", "big", GPU_LOCK_ACTIVITY_DB=idle)                  # released: loaded again right away
        self.wait_for(marker.exists)
        self.assertIn("after big released its share", (self.locks / "resident.log").read_text())

    def test_run_jobs_get_a_yield_file_and_low_priority_slices_are_short(self):
        out = self.home / "env.txt"
        r = subprocess.run([str(LOCK_SCRIPT), "run", "j", "1000", "--priority", "low", "--", "/bin/sh", "-c",
                            f'echo "$GPU_LOCK_YIELD_FILE $GPU_LOCK_DEADLINE_EPOCH_S" > {out}'],
                           env=self.lock_env(), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        path, deadline = out.read_text().split()
        self.assertEqual(path, str(self.locks / "yield/j"))
        self.assertLessEqual(int(deadline) - time.time(), 15 * 60 + 5)     # 15-minute slices for low priority

    def test_run_fit_resident_refuses_and_status_shows_the_resident_headroom(self):
        # local-worker's gpu-share broker: `gpu-lock run ... --fit-resident` exits 4 (nothing queued) for a share that
        # can never fit beside the resident model, and `status` prints the headroom it computes its cap from
        env = self.lock_env(GPU_LOCK_PRELOAD="res:5000", GPU_LOCK_ACTIVITY_DB=str(self.home / "none.sqlite"))
        ran = self.home / "ran"
        r = subprocess.run([str(LOCK_SCRIPT), "run", "big", "6000", "--fit-resident", "--", "/usr/bin/touch", str(ran)],
                           env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertIn("REFUSED (--fit-resident)", r.stdout)
        self.assertFalse(ran.exists())
        self.assertEqual(list((self.locks / "queue").iterdir()), [])
        r = subprocess.run([str(LOCK_SCRIPT), "run", "small", "4000", "--fit-resident", "--", "/usr/bin/touch", str(ran)],
                           env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(ran.exists())
        self.assertEqual(list((self.locks / "holders").iterdir()), [])
        out = subprocess.run([str(LOCK_SCRIPT), "status"], env=env, capture_output=True, text=True, timeout=30).stdout
        self.assertIn(f"resident: res 5000 MB; shared shares beside them at most {POOL - 5000} MB in all", out)
        out = subprocess.run([str(LOCK_SCRIPT), "status"], env=self.lock_env(GPU_LOCK_PRELOAD=""),
                             capture_output=True, text=True, timeout=30).stdout
        self.assertNotIn("resident:", out)

    def test_resident_model_is_loaded_again_after_a_release(self):
        marker = self.home / "warm.log"
        warm = self.home / "warm"
        warm.write_text(f"#!/bin/sh\necho \"$@\" >> {marker}\nsleep 5\n")
        warm.chmod(0o755)
        env = dict(GPU_LOCK_PRELOAD="res:5000 emb:0", GPU_LOCK_WARM_CMD=str(warm), GPU_LOCK_TEST_SWAP_MODELS="other:ready",
                   GPU_LOCK_TEST_OTHER_CAP="1000")
        lock = lambda *a, **e: subprocess.run([str(LOCK_SCRIPT), *a], env=self.lock_env(**dict(env, **e)),  # noqa: E731
                                              capture_output=True, text=True, timeout=30)
        self.assertEqual(lock("try", "a", "6000", GPU_LOCK_TEST_SWAP_MODELS="res:ready").returncode, 0)  # users idle
        lock("status")                                                     # res is out; 6000 + 5000 > 10000: no load
        self.assertFalse(marker.exists())
        r = lock("release", "a")
        self.wait_for(marker.exists)
        self.assertIn("/upstream/res/", marker.read_text())
        self.assertIn("loading resident res again (after a released its share", (self.locks / "resident.log").read_text())
        self.assertIn("loading the resident model res", r.stderr)
        lock("status")                                                     # a load in progress: not started twice
        self.assertEqual(len(marker.read_text().splitlines()), 1)
        self.wait_for(lambda: subprocess.run(["/bin/kill", "-0", (self.locks / "resident-warm.pid").read_text().strip()],
                                             capture_output=True).returncode != 0, timeout=15)
        lock("status", GPU_LOCK_TEST_SWAP_MODELS="res:ready other:ready")  # loaded: nothing to do
        self.ticket("ex", POOL)                                            # an exclusive request waits: no load
        lock("status")
        self.assertEqual(len(marker.read_text().splitlines()), 1)

    def test_capacities_report_the_preload_list(self):
        live = Path.home() / "llm-serving"
        if not (live / ".venv/bin/python").exists():
            self.skipTest("needs the deployment's .venv (PyYAML)")
        d = self.home / "cfg"
        (d / "conf.d").mkdir(parents=True)
        (d / "config.yaml").write_text("models:\n  big: {cmd: x, capacities: {gpu: 51000}}\n"
                                       "hooks:\n  on_startup:\n    preload: [big, emb]\n")
        (d / "conf.d/e.yaml").write_text("models:\n  emb: {cmd: x}\n")
        out = subprocess.run([str(ROOT / "bin/lsw-capacities"), "--config", str(d / "config.yaml"), "--config-dir",
                              str(d / "conf.d")], env=dict(os.environ, LLM_SERVING=str(live), GPU_LOCK_DIR=str(self.locks)),
                             capture_output=True, text=True, timeout=60)
        got = json.loads(out.stdout)
        self.assertEqual(got["preload"], ["big", "emb"])
        self.assertEqual(got["models"]["big"]["gpu"], 51000)

    def test_inflight_progress_rules(self):
        inf = load(ROOT / "bin/lsw-inflight", "lsw_inflight")
        models = {"m": "ready"}
        r = self.req(1, 0, 600, model="m")
        rows, st = inf.classify([r], models, {}, 10000.0, 1800, 0)           # 10 min prefill, no bytes yet
        self.assertEqual(rows[0][1], "active")
        self.assertEqual(st["1@t1"], [0, 9400.0])
        rows, st = inf.classify([dict(r, resp_bytes=10)], models, st, 12000.0, 1800, 0)
        self.assertEqual(rows[0][1], "active")                               # bytes grew: stall clock restarts
        self.assertEqual(st["1@t1"], [10, 12000.0])
        rows, _ = inf.classify([dict(r, resp_bytes=10)], models, st, 13700.0, 1800, 0)
        self.assertEqual(rows[0][1], "active")                               # 28 min without output: still waited for
        rows, _ = inf.classify([dict(r, resp_bytes=10)], models, st, 13800.0, 1800, 0)
        self.assertEqual(rows[0][1], "stuck")
        rows, _ = inf.classify([dict(r, remote_ip="127.0.0.1", req_headers={})], models, {}, 0.0, 1800, 0)
        self.assertEqual(rows, [])                                           # this machine's requests: not users
        rows, _ = inf.classify([self.req(2, 0, 9999, model="x")], None, {}, 0.0, 0, 0)
        self.assertEqual(rows[0][1], "active")                               # model states unknown: never "queued"

    def test_python_script_inside_a_holding_script_is_refused(self):
        # 2026-12-04: bin/regress (Python) run from a session script holding an exclusive share waited for itself
        script = self.home / "session.zsh"
        script.write_text(f"#!/bin/zsh\n{LOCK_SCRIPT} try outer\n"
                          f"/usr/bin/python3 -c 'import subprocess,sys; "
                          f"sys.exit(subprocess.run([\"{LOCK_SCRIPT}\", \"try\", \"inner\"]).returncode)'\n"
                          "echo rc=$?\n")
        script.chmod(0o755)
        r = subprocess.run([str(script)], env=self.lock_env(), capture_output=True, text=True, timeout=30)
        self.assertIn("REFUSED (deadlock)", r.stdout)
        self.assertIn("rc=4", r.stdout)

    def test_constants_match_gpu_lock(self):
        src = (ROOT / "bin/gpu-lock").read_text()
        for name in ("BASE_TOL", "STALE", "TICKET_STALE", "BACKFILL_MAX", "TURN_MAX", "PRIORITY_AGE"):
            self.assertEqual(int(re.search(rf"^{name}=(\d+)", src, re.M).group(1)), getattr(gt, name), name)
        self.assertEqual(int(re.search(r"\|\| POOL=(\d+)", src).group(1)), gt.DEFAULT_POOL)
        self.assertIn("> 30 ))", src)                              # its stale-mutex age
        self.assertEqual(gt.MUTEX_STALE, 30)


if __name__ == "__main__":
    unittest.main()

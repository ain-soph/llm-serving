"""Unit tests for bin/lsw-ballast (gpu-lock's llama-swap placeholders): slot decomposition, make-room choice and the
order of a placeholder change. No llama-swap needed: the API calls are replaced by a fake. The end-to-end suite against
a scratch llama-swap is described in reports/gpu-lock-budget-admission.md (T-A)."""
import importlib.machinery
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_loader = importlib.machinery.SourceFileLoader("lsw_ballast", str(ROOT / "bin/lsw-ballast"))
_spec = importlib.util.spec_from_loader("lsw_ballast", _loader)
lb = importlib.util.module_from_spec(_spec)
_loader.exec_module(lb)
POOL = 82032


class Fake:
    """llama-swap stand-in: loaded models, holds that 'connect' immediately, a log of actions."""

    def __init__(self, loaded=None, caps=None):
        self.loaded = dict(loaded or {})
        self.caps = caps or {}
        self.log = []
        self.holds = {}

    def install(self, test):
        names = ("running", "paused", "capacities", "unload", "start_hold", "stop_hold", "held", "live", "hold_pid")
        saved = {n: getattr(lb, n) for n in names}
        test.addCleanup(lambda: [setattr(lb, n, f) for n, f in saved.items()])
        lb.running = lambda: dict(self.loaded)
        lb.paused = lambda: False
        lb.capacities = lambda: self.caps
        lb.unload = self.unload
        lb.start_hold = self.start_hold
        lb.stop_hold = self.stop_hold
        lb.held = lambda: dict(self.holds)
        lb.live = lambda size: size in self.holds
        lb.hold_pid = lambda size: self.holds.get(size)

    def unload(self, model):
        self.log.append(f"unload {model}")
        self.loaded.pop(model, None)

    def start_hold(self, size):
        self.log.append(f"+{size}")
        self.holds[size] = 1000 + size
        self.loaded[f"{lb.PREFIX}{size}"] = "ready"

    def stop_hold(self, size, pid):
        self.log.append(f"-{size}")
        self.holds.pop(size, None)


class BallastTests(unittest.TestCase):
    def test_decompose(self):
        cases = {0: [], 1: [1000], 1000: [1000], 1001: [2000], 5000: [4000, 1000], 34000: [32000, 2000],
                 63000: [32000, 16000, 8000, 4000, 2000, 1000], 70000: [64000, 4000, 2000],
                 POOL: [64000, 16000, 2000], 200000: [64000, 16000, 2000]}
        for mb, want in cases.items():
            self.assertEqual(lb.decompose(mb, POOL), want, mb)
            self.assertLessEqual(sum(lb.decompose(mb, POOL)), POOL)

    def test_make_room_picks_cheapest_sufficient_set(self):
        caps = {"flash": {"gpu": 69500, "evict_cost": 100}, "asr": {"gpu": 6000, "evict_cost": 10},
                "img": {"gpu": 10000, "evict_cost": 0}, "emb": {"gpu": None, "evict_cost": 0}}
        fake = Fake({"flash": "ready", "asr": "ready", "emb": "ready"}, caps)
        fake.install(self)
        out = lb.make_room(20000, POOL)            # 75500 + 20000 > pool: only flash frees enough
        self.assertEqual(out["unloaded"], ["flash"])
        fake = Fake({"img": "ready", "asr": "ready", "flash": "ready"}, caps)
        fake.install(self)
        out = lb.make_room(4000, POOL)             # 85500 + 4000: img (cost 0) is enough
        self.assertEqual(out["unloaded"], ["img"])

    def test_make_room_never_unloads_a_model_serving_users(self):
        # 2026-12-04: gpu-lock passes the models with users' answers in flight as --keep
        caps = {"flash": {"gpu": 64000, "evict_cost": 100}, "asr": {"gpu": 8000, "evict_cost": 10},
                "img": {"gpu": 10000, "evict_cost": 0}}
        fake = Fake({"img": "ready", "asr": "ready", "flash": "ready"}, caps)
        fake.install(self)
        out = lb.make_room(8000, POOL, keep=("img",))      # 82000 + 8000: img (cost 0) would do; asr instead
        self.assertEqual((out["unloaded"], out["blocked"]), (["asr"], []))
        fake = Fake({"flash": "ready", "asr": "ready"}, caps)
        fake.install(self)
        out = lb.make_room(20000, POOL, keep=("flash",))   # only flash frees enough: unload nothing, wait for its users
        self.assertEqual((out["unloaded"], out["blocked"]), ([], ["flash"]))
        self.assertEqual(fake.log, [])
        self.assertIn("b_blocked=flash", lb.shell(out))

    def test_sync_loads_before_unloading(self):
        fake = Fake()
        fake.install(self)
        with tempfile.TemporaryDirectory() as d:
            lb.STATE_DIR = d
            lb.sync(34000, POOL, 0)
            self.assertEqual(sorted(fake.holds), [2000, 32000])
            fake.log.clear()
            lb.sync(20000, POOL, 0)                # 32+2 -> 16+4: drop 2 (32 still >= 20), add 16 and 4, then drop 32
            acts = [a for a in fake.log if not a.startswith("unload")]
            self.assertEqual(acts, ["-2000", "+16000", "+4000", "-32000"])
            self.assertEqual(sorted(fake.holds), [4000, 16000])

    def test_sync_near_the_pool_frees_first(self):
        fake = Fake()
        fake.install(self)
        with tempfile.TemporaryDirectory() as d:
            lb.STATE_DIR = d
            lb.sync(64000, POOL, 0)
            fake.log.clear()
            out = lb.sync(63000, POOL, 0)          # 64 + 32 > pool: adds what fits, frees 64, then the rest
            self.assertEqual(sorted(fake.holds), [1000, 2000, 4000, 8000, 16000, 32000])
            self.assertLess(fake.log.index("+16000"), fake.log.index("-64000"))
            self.assertLess(fake.log.index("-64000"), fake.log.index("+32000"))
            self.assertTrue(out["ready"])


    def test_sync_no_hole_keeps_old_slots_while_a_request_waits(self):
        # 2026-12-05 01:12 drill: 70000 -> 43000 freed the 64000 slot before the 32000 hold was in, and the returning
        # user's Qwen4 request (queued in llama-swap) loaded into that gap beside 43000 MB of jobs
        fake = Fake()
        fake.install(self)
        with tempfile.TemporaryDirectory() as d:
            lb.STATE_DIR = d
            lb.sync(70000, POOL, 0)
            fake.log.clear()
            out = lb.sync(43000, POOL, 0, no_hole=True)   # 64+4+2 -> 32+8+2+1 needs the gap: only 4 goes, 64+2 stay
            self.assertEqual(sorted(fake.holds), [2000, 64000])
            self.assertEqual([a for a in fake.log if a[0] in "+-"], ["-4000"])
            self.assertFalse(out["ready"])
            self.assertIn("kept (no gap while a request waits)", out["actions"])
            self.assertGreaterEqual(sum(fake.holds), 43000)
            fake.log.clear()
            lb.sync(5000, POOL, 0, no_hole=True)           # 4+1 fits beside: the change needs no gap, so it is made
            self.assertEqual(sorted(fake.holds), [1000, 4000])
            self.assertLess(fake.log.index("+1000"), fake.log.index("-64000"))
            fake.log.clear()
            lb.sync(0, POOL, 0, no_hole=True)              # releasing everything never needs a gap
            self.assertEqual(fake.holds, {})
            lb.sync(70000, POOL, 0)
            out = lb.sync(43000, POOL, 0)                  # without a waiting request: as before
            self.assertEqual(sorted(fake.holds), [1000, 2000, 8000, 32000])
            self.assertTrue(out["ready"])


if __name__ == "__main__":
    unittest.main()

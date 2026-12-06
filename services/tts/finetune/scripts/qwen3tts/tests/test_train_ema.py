"""Synthetic CPU tests for the EMA / yield-file / in-place resume additions to qwen3tts/train.py (L22, 2026-12-05)."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import train  # noqa: E402
from test_train import MockProcessor, MockQwen3TTSModel, make_mock_config, make_synthetic_rows, \
    write_synthetic_init_dir  # noqa: E402


class TestEmaYieldInplace(unittest.TestCase):
    def setUp(self):
        self.cfg = make_mock_config()
        self.proc = MockProcessor()
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.t = t
        self.init_dir = t / "init"
        write_synthetic_init_dir(self.init_dir, self.cfg)
        rows = make_synthetic_rows(t, [4, 6, 8, 5, 7, 9, 10], nick_flags=[False, True, False, False, False, False, False])
        (t / "val").mkdir()
        val = make_synthetic_rows(t / "val", [5, 7])
        self.train_jsonl = t / "train.jsonl"
        self.val_jsonl = t / "val.jsonl"
        self.train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        self.val_jsonl.write_text("\n".join(json.dumps(r) for r in val) + "\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, name, extra, *, epochs="3", lr="1e-3", env=None):
        out = self.t / name
        log = self.t / f"{name}.jsonl"

        def fake(*args, **kwargs):
            torch.manual_seed(7)
            return types.SimpleNamespace(model=MockQwen3TTSModel(with_speaker_encoder=True), processor=self.proc)

        with mock.patch.object(train.Qwen3TTSModel, "from_pretrained", side_effect=fake), \
             mock.patch.object(train.AutoConfig, "from_pretrained", return_value=self.cfg), \
             mock.patch.dict("os.environ", env or {}, clear=False):
            rc = train.main([
                "--init-model", str(self.init_dir), "--train-jsonl", str(self.train_jsonl),
                "--val-jsonl", str(self.val_jsonl), "--out", str(out), "--log", str(log), "--device", "cpu",
                "--precision", "fp32", "--batch", "2", "--accum", "2", "--epochs", epochs, "--warmup", "1",
                "--cosine-min", "0.1", "--lr", lr, "--nick-oversample", "2", "--seed", "3", "--yield-file", "",
                *extra])
        ev = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()] if log.exists() else []
        return rc, out, ev

    @staticmethod
    def steps(ev):
        return [(e["step"], e["lr"], e["loss"], e["grad_norm"]) for e in ev if "step" in e and "lr" in e]

    @staticmethod
    def same_sd(a_dir, b_dir):
        a = load_file(str(a_dir / "model.safetensors"))
        b = load_file(str(b_dir / "model.safetensors"))
        return sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)

    def test_ema_does_not_feed_back(self):
        """Raw trajectory (step logs, raw checkpoints) is bit-identical with and without --ema-decay."""
        rc0, o0, e0 = self.run_main("noema", ["--save-epochs", "1,3"])
        rc1, o1, e1 = self.run_main("ema", ["--save-epochs", "1,3", "--ema-decay", "0.9"])
        self.assertEqual((rc0, rc1), (train.EXIT_COMPLETE, train.EXIT_COMPLETE))
        self.assertEqual(self.steps(e0), self.steps(e1))
        for ep in (1, 3):
            self.assertTrue(self.same_sd(o0 / f"checkpoint-epoch-{ep}", o1 / f"checkpoint-epoch-{ep}"))
            self.assertTrue((o1 / f"checkpoint-epoch-{ep}-ema" / "model.safetensors").is_file())
            self.assertTrue((o1 / f"checkpoint-epoch-{ep}-ema" / "config.json").is_file())
            self.assertFalse((o0 / f"checkpoint-epoch-{ep}-ema").exists())
            self.assertFalse(self.same_sd(o1 / f"checkpoint-epoch-{ep}", o1 / f"checkpoint-epoch-{ep}-ema"))
        self.assertEqual([e["epoch"] for e in e1 if e.get("event") == "save_ema"], [1, 3])

    def test_ema_math(self):
        """EMA after 2 steps == d*(d*p0 + (1-d)*p1) + (1-d)*p2, p0 = init (lr 0 run), p1/p2 = raw params."""
        d = 0.75
        base = ["--accum", "1", "--save-final"]
        _, o0, _ = self.run_main("p0", base + ["--max-steps", "1"], lr="0")
        _, o1, _ = self.run_main("p1", base + ["--max-steps", "1"])
        _, o2, _ = self.run_main("p2", base + ["--max-steps", "2", "--ema-decay", str(d)])
        ep = "checkpoint-epoch-1"
        p0 = load_file(str(o0 / ep / "model.safetensors"))
        p1 = load_file(str(o1 / ep / "model.safetensors"))
        p2 = load_file(str(o2 / ep / "model.safetensors"))
        em = load_file(str(o2 / f"{ep}-ema" / "model.safetensors"))
        # bf16 saves: compare in fp32 with a bf16-rounding tolerance
        changed = 0
        for k in p2:
            ref = d * (d * p0[k].float() + (1 - d) * p1[k].float()) + (1 - d) * p2[k].float()
            tol = 3 * 2.0 ** -8 * ref.abs().max().clamp_min(1e-6)
            self.assertLessEqual(float((em[k].float() - ref).abs().max()), float(tol), k)
            changed += int(not torch.equal(p0[k], p2[k]))
        self.assertGreater(changed, 0)

    def test_yield_file_resume_inplace_equals_full_run(self):
        """A yield-file exit mid-epoch + in-place resume reproduces the uninterrupted run (raw + EMA, logs)."""
        args = ["--save-epochs", "2,3", "--ema-decay", "0.9"]
        rcf, of, ef = self.run_main("full", args + ["--resume", str(self.t / "full" / "resume")])
        self.assertEqual(rcf, train.EXIT_COMPLETE)
        yf = self.t / "yield.flag"
        yf.write_text("x")
        res = self.t / "y" / "resume"
        rc1, oy, ey1 = self.run_main("y", args + ["--resume", str(res), "--resume-inplace", "--yield-file", str(yf)])
        self.assertEqual(rc1, train.EXIT_DEADLINE)
        self.assertEqual([e["reason"] for e in ey1 if e.get("event") == "deadline_exit"], ["yield_file"])
        self.assertTrue((res / "state.pt").is_file())
        self.assertFalse((res / "INCOMPLETE").exists())
        self.assertIn("ema", torch.load(res / "state.pt", map_location="cpu", weights_only=True))
        yf.unlink()
        rc2, oy, ey = self.run_main("y", args + ["--resume", str(res), "--resume-inplace", "--yield-file", str(yf)])
        self.assertEqual(rc2, train.EXIT_COMPLETE)
        self.assertEqual(self.steps(ef), self.steps(ey))
        for ep in ("checkpoint-epoch-2", "checkpoint-epoch-3", "checkpoint-epoch-2-ema", "checkpoint-epoch-3-ema"):
            self.assertTrue(self.same_sd(of / ep, oy / ep), ep)

    def test_resume_at_yield_only(self):
        """--resume-at-yield-only: no epoch-boundary resume writes; a yield + resume still reproduces the full run."""
        args = ["--save-epochs", "2,3", "--ema-decay", "0.9"]
        rcf, of, ef = self.run_main("full", args + ["--resume", str(self.t / "full" / "resume")])
        self.assertEqual(rcf, train.EXIT_COMPLETE)
        self.assertGreaterEqual(sum(e.get("event") == "resume_save" for e in ef), 2)   # default: every epoch boundary
        rc0, o0, e0 = self.run_main("yo", args + ["--resume", str(self.t / "yo" / "resume"), "--resume-inplace", "--resume-at-yield-only"])
        self.assertEqual(rc0, train.EXIT_COMPLETE)
        self.assertEqual(sum(e.get("event") == "resume_save" for e in e0), 0)
        self.assertEqual(self.steps(ef), self.steps(e0))
        yf = self.t / "yield.flag"
        yf.write_text("x")
        res = self.t / "y" / "resume"
        ya = args + ["--resume", str(res), "--resume-inplace", "--resume-at-yield-only", "--yield-file", str(yf)]
        rc1, oy, ey1 = self.run_main("y", ya)
        self.assertEqual(rc1, train.EXIT_DEADLINE)
        self.assertTrue((res / "state.pt").is_file())
        yf.unlink()
        (res / "state.pt").rename(res / "state.parked")   # wrapper parks it elsewhere and brings it back
        (res / "state.parked").rename(res / "state.pt")
        rc2, oy, ey = self.run_main("y", ya)
        self.assertEqual(rc2, train.EXIT_COMPLETE)
        self.assertEqual(self.steps(ef), self.steps(ey))
        for ep in ("checkpoint-epoch-2", "checkpoint-epoch-3", "checkpoint-epoch-2-ema", "checkpoint-epoch-3-ema"):
            self.assertTrue(self.same_sd(of / ep, oy / ep), ep)

    def test_load_resume_state_returns_no_tensors(self):
        """L22b: the caller must not keep the ~25 GB CPU resume state alive; only scalar bookkeeping comes back."""
        dev = torch.device("cpu")
        m = torch.nn.Linear(4, 3)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        m(torch.randn(2, 4)).sum().backward()
        opt.step()
        sched.step()
        ema = {n: p.detach().clone() for n, p in m.named_parameters()}
        res = self.t / "lr" / "resume"
        train.save_resume_state(res, m, opt, sched, dev, epoch=1, batch_pos=2, val_done=False, save_done=True, done=False,
                                step=7, last_val_s=1.5, last_save_s=2.5, peak_drv=9, ema=ema)
        w0 = {n: p.detach().clone() for n, p in m.named_parameters()}
        with torch.no_grad():
            for p in m.parameters():
                p.zero_()
        ema2 = {n: torch.zeros_like(t) for n, t in ema.items()}
        meta = train.load_resume_state(res, m, opt, sched, dev, ema=ema2)
        self.assertEqual(meta["step"], 7)
        self.assertEqual((meta["epoch"], meta["batch_pos"], meta["save_done"], meta["peak_drv"]), (1, 2, True, 9))
        self.assertFalse(any(isinstance(v, (torch.Tensor, dict)) for v in meta.values()), sorted(meta))
        for n, p in m.named_parameters():
            self.assertTrue(torch.equal(p, w0[n]), n)
            self.assertTrue(torch.equal(ema2[n], ema[n]), n)

    def test_incomplete_marker_refused_and_missing_ema_refused(self):
        res = self.t / "r" / "resume"
        res.mkdir(parents=True)
        (res / "INCOMPLETE").write_text("x")
        with self.assertRaises(RuntimeError):
            self.run_main("r", ["--resume", str(res), "--ema-decay", "0.9"])
        # resume state written without EMA, then resumed with --ema-decay -> refused
        yf = self.t / "yield2.flag"
        yf.write_text("x")
        res2 = self.t / "s" / "resume"
        rc, _, _ = self.run_main("s", ["--resume", str(res2), "--yield-file", str(yf)])
        self.assertEqual(rc, train.EXIT_DEADLINE)
        with self.assertRaises(KeyError):
            self.run_main("s", ["--resume", str(res2), "--ema-decay", "0.9"])

    def test_bad_args(self):
        with self.assertRaises(SystemExit):
            self.run_main("b1", ["--ema-decay", "1.0"])
        with self.assertRaises(SystemExit):
            self.run_main("b2", ["--ema-decay", "0.9", "--lora-r", "4"])


if __name__ == "__main__":
    unittest.main()


class TestPcLaneOptions(TestEmaYieldInplace):
    """--micro-split, --optim-offload-mb (SplitAdamW), --ema-device cpu (L22 PC lane). On the CPU device every path
    must reproduce the default run (offload: bit-identical, same single-tensor AdamW on the CPU)."""

    def test_offload_bit_identical_and_resume(self):
        base = ["--save-epochs", "2,3", "--ema-decay", "0.9"]
        _, o0, e0 = self.run_main("ref", base)
        _, o1, e1 = self.run_main("offall", base + ["--optim-offload-mb", "1e9", "--ema-device", "cpu"])
        _, o2, e2 = self.run_main("offpart", base + ["--optim-offload-mb", "0.2"])
        st = [e for e in e2 if e.get("event") == "start"][0]
        self.assertGreater(st["optim_offload_params"], 0)
        self.assertEqual(self.steps(e0), self.steps(e1))
        self.assertEqual(self.steps(e0), self.steps(e2))
        for ep in ("checkpoint-epoch-3", "checkpoint-epoch-3-ema"):
            self.assertTrue(self.same_sd(o0 / ep, o1 / ep), ep)
            self.assertTrue(self.same_sd(o0 / ep, o2 / ep), ep)
        # yield + in-place resume with SplitAdamW == uninterrupted
        yf = self.t / "y3.flag"
        yf.write_text("x")
        res = self.t / "offy" / "resume"
        extra = base + ["--optim-offload-mb", "0.2", "--resume", str(res), "--resume-inplace", "--yield-file", str(yf)]
        rc1, _, _ = self.run_main("offy", extra)
        self.assertEqual(rc1, train.EXIT_DEADLINE)
        yf.unlink()
        rc2, o3, e3 = self.run_main("offy", extra)
        self.assertEqual(rc2, train.EXIT_COMPLETE)
        self.assertEqual(self.steps(e0), self.steps(e3))
        for ep in ("checkpoint-epoch-3", "checkpoint-epoch-3-ema"):
            self.assertTrue(self.same_sd(o0 / ep, o3 / ep), ep)

    def test_micro_split_matches(self):
        _, o0, e0 = self.run_main("ms1", ["--save-epochs", "3"])
        _, o1, e1 = self.run_main("ms2", ["--save-epochs", "3", "--micro-split", "2"])
        s0, s1 = self.steps(e0), self.steps(e1)
        self.assertEqual(len(s0), len(s1))
        for a, b in zip(s0, s1):
            self.assertEqual(a[:2], b[:2])
            self.assertAlmostEqual(a[2], b[2], delta=1e-5 * max(1.0, abs(a[2])))
        a = load_file(str(o0 / "checkpoint-epoch-3" / "model.safetensors"))
        b = load_file(str(o1 / "checkpoint-epoch-3" / "model.safetensors"))
        for k in a:
            self.assertTrue(torch.allclose(a[k].float(), b[k].float(), rtol=1e-2, atol=1e-3), k)

    def test_split_micro_helper(self):
        self.assertEqual(train.split_micro([1, 2, 3, 4, 5, 6, 7, 8], 4), [[1, 2], [3, 4], [5, 6], [7, 8]])
        self.assertEqual(train.split_micro([1, 2, 3], 2), [[1, 2], [3]])
        self.assertEqual(train.split_micro([1], 4), [[1]])

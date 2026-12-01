"""Synthetic CPU-only unit tests for services/tts/finetune/scripts/voxcpm2/train.py."""
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train  # noqa: E402


class TinyVoxCPMModel(nn.Module):
    def __init__(self, lora_config=None):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.audio_vae = nn.Linear(4, 4)
        self.lora_config = lora_config


def fake_upstream_save(model, optimizer, scheduler, save_dir: Path, step: int, pretrained_path=None, hf_model_id="", distribute=False):
    """Mimic upstream save_checkpoint including shutil.rmtree(latest) + shutil.copytree(folder, latest)."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    folder = save_dir / f"step_{step:07d}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.safetensors").write_bytes(b"weights")
    torch.save(optimizer.state_dict(), folder / "optimizer.pth")
    torch.save(scheduler.state_dict(), folder / "scheduler.pth")
    (folder / "training_state.json").write_text(json.dumps({"step": int(step)}), encoding="utf-8")

    latest = save_dir / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(folder, latest)


class TestVoxCPM2Wrapper(unittest.TestCase):
    def test_symlink_latest_prune_step0_and_old_optimizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_dir = Path(tmp) / "ckpts"
            save_dir.mkdir(parents=True)
            # Pre-seed a legacy non-symlink `latest` directory and a stale step_0000000 folder
            legacy_latest = save_dir / "latest"
            legacy_latest.mkdir()
            (legacy_latest / "stale.txt").write_text("old", encoding="utf-8")
            (save_dir / "step_0000000").mkdir()
            (save_dir / "step_0000000" / "model.safetensors").write_bytes(b"stale")

            model = TinyVoxCPMModel()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
            wrapped = train.make_save_checkpoint(fake_upstream_save, keep_last=0)

            wrapped(model, opt, sched, save_dir, 0)
            self.assertFalse((save_dir / "step_0000000").exists())
            self.assertFalse((save_dir / "step_0").exists())

            for step in (10, 20, 30):
                wrapped(model, opt, sched, save_dir, step)

            latest = save_dir / "latest"
            self.assertTrue(latest.is_symlink())
            self.assertEqual(os.readlink(latest), "step_0000030")
            self.assertEqual(latest.resolve(), (save_dir / "step_0000030").resolve())

            for old_step in ("step_0000010", "step_0000020"):
                d = save_dir / old_step
                self.assertTrue((d / "model.safetensors").is_file())
                self.assertFalse((d / "optimizer.pth").exists())
                self.assertFalse((d / "scheduler.pth").exists())

            newest = save_dir / "step_0000030"
            self.assertTrue((newest / "model.safetensors").is_file())
            self.assertTrue((newest / "optimizer.pth").is_file())
            self.assertTrue((newest / "scheduler.pth").is_file())
            self.assertTrue((newest / "training_state.json").is_file())

            # Test --keep-last 2 prunes step_0000010 while keeping weights-only step_0000020 and full step_0000030.
            wrapped_kl = train.make_save_checkpoint(fake_upstream_save, keep_last=2)
            wrapped_kl(model, opt, sched, save_dir, 40)
            self.assertEqual(os.readlink(latest), "step_0000040")
            self.assertFalse((save_dir / "step_0000010").exists())
            self.assertFalse((save_dir / "step_0000020").exists())
            self.assertTrue((save_dir / "step_0000030" / "model.safetensors").is_file())
            self.assertFalse((save_dir / "step_0000030" / "optimizer.pth").exists())
            self.assertTrue((save_dir / "step_0000040" / "optimizer.pth").is_file())

    def test_resume_through_symlink_with_real_upstream_save_load(self):
        upstream_mod = train.load_upstream_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pretrained_dir = tmp_path / "pretrained"
            pretrained_dir.mkdir()
            (pretrained_dir / "config.json").write_text(json.dumps({"architecture": "voxcpm2"}), encoding="utf-8")
            (pretrained_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

            save_dir = tmp_path / "ckpts"
            torch.manual_seed(0)
            model = TinyVoxCPMModel()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.9 ** s)

            # Take real steps so optimizer & scheduler have non-trivial state
            for _ in range(3):
                opt.zero_grad()
                model.proj(torch.ones(2, 4)).sum().backward()
                opt.step()
                sched.step()

            wrapped_save = train.make_save_checkpoint(upstream_mod.save_checkpoint, keep_last=0)
            wrapped_save(model, opt, sched, save_dir, 0, pretrained_path=str(pretrained_dir))
            wrapped_save(model, opt, sched, save_dir, 5, pretrained_path=str(pretrained_dir))
            wrapped_save(model, opt, sched, save_dir, 10, pretrained_path=str(pretrained_dir))

            self.assertFalse((save_dir / "step_0000000").exists())
            self.assertTrue((save_dir / "latest").is_symlink())
            self.assertEqual(os.readlink(save_dir / "latest"), "step_0000010")
            self.assertFalse((save_dir / "step_0000005" / "optimizer.pth").exists())
            self.assertFalse((save_dir / "step_0000005" / "scheduler.pth").exists())
            self.assertTrue((save_dir / "step_0000010" / "optimizer.pth").is_file())
            self.assertTrue((save_dir / "step_0000010" / "scheduler.pth").is_file())

            # Fresh model/opt/sched resumes through the `latest` symlink via real upstream load_checkpoint
            fresh_model = TinyVoxCPMModel()
            fresh_opt = torch.optim.AdamW(fresh_model.parameters(), lr=1e-2)
            fresh_sched = torch.optim.lr_scheduler.LambdaLR(fresh_opt, lambda s: 0.9 ** s)
            resumed_step = upstream_mod.load_checkpoint(fresh_model, fresh_opt, fresh_sched, save_dir, rank=0)

            self.assertEqual(resumed_step, 10)
            self.assertTrue(torch.equal(fresh_model.proj.weight, model.proj.weight))
            self.assertTrue(torch.equal(fresh_model.proj.bias, model.proj.bias))
            self.assertAlmostEqual(fresh_sched.get_last_lr()[0], sched.get_last_lr()[0], places=12)

    def test_deadline_exit_0_resume_and_completion_exit_10(self):
        upstream_mod = train.load_upstream_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pretrained_dir = tmp_path / "pretrained"
            pretrained_dir.mkdir()
            (pretrained_dir / "config.json").write_text(json.dumps({"architecture": "voxcpm2"}), encoding="utf-8")
            save_dir = tmp_path / "ckpts"

            calls = {"train_runs": 0, "steps_executed": []}

            def _mock_train(save_path: str, num_iters: int, save_interval: int = 2):
                calls["train_runs"] += 1
                sdir = Path(save_path)
                model = TinyVoxCPMModel()
                opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
                sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
                start = fake_mod.load_checkpoint(model, opt, sched, sdir, rank=0)
                for step in range(start, num_iters):
                    calls["steps_executed"].append(step)
                    opt.zero_grad()
                    model.proj(torch.ones(2, 4)).sum().backward()
                    opt.step()
                    sched.step()
                    if step % save_interval == 0 or step == num_iters - 1:
                        fake_mod.save_checkpoint(model, opt, sched, sdir, step, str(pretrained_dir))
                fake_mod.save_checkpoint(model, opt, sched, sdir, num_iters, str(pretrained_dir))

            fake_mod = types.SimpleNamespace(
                save_checkpoint=upstream_mod.save_checkpoint,
                load_checkpoint=upstream_mod.load_checkpoint,
                validate=lambda *a, **kw: None,
                resolve_model_path=lambda p: p,
                train=lambda: _mock_train(str(save_dir), num_iters=5, save_interval=2),
            )

            # Slice 1: deadline expires right after 2nd step (step=1 -> next_step=2)
            ticks = {"n": 0}

            def _fake_now():
                ticks["n"] += 1
                return 1000.0 if ticks["n"] <= 1 else 1250.0

            env = {**os.environ, "GPU_LOCK_DEADLINE_EPOCH_S": "1500"}
            with mock.patch.dict(os.environ, env, clear=False), \
                 mock.patch.object(train, "_now", side_effect=_fake_now):
                rc1 = train.run_wrapped(
                    fake_mod,
                    save_path=save_dir,
                    num_iters=5,
                    pretrained_path=str(pretrained_dir),
                    deadline_margin_s=300.0,
                )
            self.assertEqual(rc1, train.EXIT_DEADLINE)
            self.assertEqual(calls["steps_executed"], [0, 1])
            self.assertTrue((save_dir / "latest").is_symlink())
            self.assertEqual(os.readlink(save_dir / "latest"), "step_0000002")

            # Slice 2: resume without deadline -> runs steps 2, 3, 4 and exits 10
            clean_env = {k: v for k, v in os.environ.items() if k != "GPU_LOCK_DEADLINE_EPOCH_S"}
            with mock.patch.dict(os.environ, clean_env, clear=True):
                rc2 = train.run_wrapped(
                    fake_mod,
                    save_path=save_dir,
                    num_iters=5,
                    pretrained_path=str(pretrained_dir),
                )
            self.assertEqual(rc2, train.EXIT_COMPLETE)
            self.assertEqual(calls["steps_executed"], [0, 1, 2, 3, 4])
            self.assertEqual(os.readlink(save_dir / "latest"), "step_0000005")
            self.assertFalse((save_dir / "step_0000002" / "optimizer.pth").exists())
            self.assertTrue((save_dir / "step_0000005" / "optimizer.pth").is_file())

            # Slice 3: already finished -> exits 10 immediately without invoking train()
            rc3 = train.run_wrapped(
                fake_mod,
                save_path=save_dir,
                num_iters=5,
                pretrained_path=str(pretrained_dir),
            )
            self.assertEqual(rc3, train.EXIT_COMPLETE)
            self.assertEqual(calls["train_runs"], 2)

    def test_main_parses_wrapper_flags_and_delegates_to_upstream(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            save_dir = tmp_path / "ckpts"
            calls = []
            upstream_mod = train.load_upstream_module()
            fake_mod = types.SimpleNamespace(
                save_checkpoint=upstream_mod.save_checkpoint,
                load_checkpoint=upstream_mod.load_checkpoint,
                validate=upstream_mod.validate,
                resolve_model_path=upstream_mod.resolve_model_path,
                train=lambda **kwargs: calls.append(kwargs),
            )
            with mock.patch.object(train, "load_upstream_module", return_value=fake_mod):
                rc = train.main([
                    "--keep-last", "2",
                    "--deadline-margin-s", "120",
                    "--save_path", str(save_dir),
                    "--num_iters", "3",
                ])
            self.assertEqual(rc, train.EXIT_COMPLETE)
            self.assertEqual(calls, [{}])

            cfg_path = tmp_path / "conf.yaml"
            cfg_path.write_text(f"save_path: {save_dir}\nnum_iters: 4\n", encoding="utf-8")
            with mock.patch.object(train, "load_upstream_module", return_value=fake_mod):
                rc_yaml = train.main([
                    "--keep-last", "1",
                    "--config_path", str(cfg_path),
                ])
            self.assertEqual(rc_yaml, train.EXIT_COMPLETE)
            self.assertEqual(calls, [{}, {"save_path": str(save_dir), "num_iters": 4}])


if __name__ == "__main__":
    unittest.main()

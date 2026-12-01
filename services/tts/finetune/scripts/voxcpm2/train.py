#!/usr/bin/env python3
"""VoxCPM2 fine-tune save and slice-deadline wrapper around upstream train_voxcpm_finetune.py.

Replaces upstream save_checkpoint without modifying the upstream clone:
  - `latest` is an atomic relative symlink to the newest `step_XXXXXXX` folder (no copytree, no doubled disk);
  - `step_0` / `step_0000000` is never kept;
  - `optimizer.pth` and `scheduler.pth` are pruned from every non-latest step folder;
  - optional `--keep-last K` retains only the newest K step folders (weights only on non-latest);
  - handles legacy `latest` directories cleanly without calling shutil.rmtree on symlinks;
  - obeys GPU_LOCK_DEADLINE_EPOCH_S: saves `latest` and exits 0 before deadline - margin; exits 10 when done.
"""
import argparse
import contextlib
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

EXIT_DEADLINE = 0
EXIT_COMPLETE = 10
_STEP_RE = re.compile(r"^step_(\d+)$")


def _now() -> float:
    return time.time()


def upstream_root() -> Path:
    return Path(os.environ.get("VOXCPM_UPSTREAM", Path(__file__).resolve().parents[2] / "upstream-voxcpm"))


def load_upstream_module(root: Path | None = None):
    """Load upstream scripts/train_voxcpm_finetune.py without altering upstream files."""
    resolved = Path(root) if root is not None else upstream_root()
    src_dir = str(resolved / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    script_path = resolved / "scripts" / "train_voxcpm_finetune.py"
    spec = importlib.util.spec_from_file_location("train_voxcpm_finetune", str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load upstream VoxCPM trainer at {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _list_step_dirs(save_dir: Path) -> list[tuple[int, Path]]:
    out: list[tuple[int, Path]] = []
    if not save_dir.is_dir():
        return out
    for entry in save_dir.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            continue
        match = _STEP_RE.match(entry.name)
        if match:
            out.append((int(match.group(1)), entry))
    out.sort(key=lambda item: item[0])
    return out


def _update_latest_symlink(save_dir: Path, target_name: str):
    latest = save_dir / "latest"
    tmp_link = save_dir / f".latest.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        os.symlink(target_name, tmp_link)
        if latest.is_dir() and not latest.is_symlink():
            shutil.rmtree(latest)
        os.replace(tmp_link, latest)
    finally:
        if tmp_link.is_symlink() or tmp_link.exists():
            tmp_link.unlink()


def prune_checkpoints(save_dir: Path, latest_name: str | None, keep_last: int = 0):
    """Delete step_0, remove optimizer/scheduler from non-latest folders, and enforce --keep-last."""
    for step_num, folder in _list_step_dirs(save_dir):
        if step_num == 0:
            shutil.rmtree(folder)
            continue
        if folder.name != latest_name:
            for fname in ("optimizer.pth", "scheduler.pth"):
                fpath = folder / fname
                if fpath.is_symlink() or fpath.exists():
                    fpath.unlink()

    if keep_last > 0:
        remaining = _list_step_dirs(save_dir)
        keep_names = {folder.name for _, folder in remaining[-keep_last:]}
        if latest_name:
            keep_names.add(latest_name)
        for _, folder in remaining:
            if folder.name not in keep_names:
                shutil.rmtree(folder)


@contextlib.contextmanager
def _suppress_latest_copy(save_dir: Path):
    """Prevent upstream save_checkpoint from rmtree/copytree on `latest` while preserving all other shutil calls."""
    latest = save_dir / "latest"
    real_rmtree = shutil.rmtree
    real_copytree = shutil.copytree

    def _is_latest(path) -> bool:
        try:
            cand = Path(path)
        except TypeError:
            return False
        if cand == latest:
            return True
        return cand.name == latest.name and cand.parent.resolve() == latest.parent.resolve()

    def _safe_rmtree(path, *args, **kwargs):
        if _is_latest(path):
            return None
        return real_rmtree(path, *args, **kwargs)

    def _safe_copytree(src, dst, *args, **kwargs):
        if _is_latest(dst):
            return dst
        return real_copytree(src, dst, *args, **kwargs)

    shutil.rmtree = _safe_rmtree
    shutil.copytree = _safe_copytree
    try:
        yield
    finally:
        shutil.rmtree = real_rmtree
        shutil.copytree = real_copytree


def make_save_checkpoint(orig_save_checkpoint, *, keep_last: int = 0):
    """Wrap upstream save_checkpoint to skip step_0, symlink `latest`, and prune old optimizer state."""

    def wrapped_save_checkpoint(
        model,
        optimizer,
        scheduler,
        save_dir: Path,
        step: int,
        pretrained_path: str = None,
        hf_model_id: str = "",
        distribute: bool = False,
    ):
        save_path = Path(save_dir)
        step_i = int(step)
        if step_i == 0:
            if save_path.exists():
                prune_checkpoints(save_path, latest_name=None, keep_last=keep_last)
            return

        with _suppress_latest_copy(save_path):
            orig_save_checkpoint(
                model,
                optimizer,
                scheduler,
                save_path,
                step_i,
                pretrained_path,
                hf_model_id,
                distribute,
            )

        tag = f"step_{step_i:07d}"
        if (save_path / tag).is_dir():
            _update_latest_symlink(save_path, tag)
            prune_checkpoints(save_path, latest_name=tag, keep_last=keep_last)

    return wrapped_save_checkpoint


def is_finished(save_dir: Path, num_iters: int) -> bool:
    state_path = Path(save_dir) / "latest" / "training_state.json"
    if not state_path.is_file():
        return False
    data = json.loads(state_path.read_text(encoding="utf-8"))
    return int(data.get("step", 0)) >= int(num_iters)


class _DeadlineReached(Exception):
    def __init__(self, step: int, reason: str):
        super().__init__(f"Deadline reached at step {step} ({reason})")
        self.step = int(step)
        self.reason = reason


def run_wrapped(
    upstream_mod,
    *,
    save_path: str | Path,
    num_iters: int,
    pretrained_path: str = "",
    hf_model_id: str = "",
    distribute: bool = False,
    keep_last: int = 0,
    deadline_margin_s: float = 300.0,
    run_train_fn=None,
) -> int:
    """Execute upstream trainer with patched save_checkpoint and slice deadline contract."""
    save_dir = Path(save_path)
    if is_finished(save_dir, num_iters):
        print(
            json.dumps({"event": "already_finished", "save_dir": str(save_dir), "num_iters": int(num_iters)}),
            flush=True,
        )
        return EXIT_COMPLETE

    deadline_raw = os.environ.get("GPU_LOCK_DEADLINE_EPOCH_S", "").strip()
    deadline_s = float(deadline_raw) if deadline_raw else None

    ctx = {
        "model": None,
        "optimizer": None,
        "scheduler": None,
        "orig_sched_cls": None,
        "save_dir": save_dir,
        "rank": 0,
        "next_step": 0,
        "pretrained_path": pretrained_path,
        "last_val_s": 0.0,
    }

    orig_save = upstream_mod.save_checkpoint
    orig_load = upstream_mod.load_checkpoint
    orig_validate = getattr(upstream_mod, "validate", None)
    orig_resolve = getattr(upstream_mod, "resolve_model_path", None)

    patched_save = make_save_checkpoint(orig_save, keep_last=keep_last)

    def _patched_resolve(path_or_id):
        resolved = orig_resolve(path_or_id)
        ctx["pretrained_path"] = resolved
        return resolved

    def _patched_load(model, optimizer, scheduler, sdir: Path, rank: int = 0):
        start_step = int(orig_load(model, optimizer, scheduler, sdir, rank=rank))
        ctx["model"] = model
        ctx["optimizer"] = optimizer
        ctx["scheduler"] = scheduler
        ctx["save_dir"] = Path(sdir)
        ctx["rank"] = int(rank)
        ctx["next_step"] = start_step

        if deadline_s is not None and scheduler is not None and hasattr(scheduler, "step"):
            orig_cls = type(scheduler)
            ctx["orig_sched_cls"] = orig_cls

            class _HookedScheduler(orig_cls):
                def step(self_sched, *args, **kwargs):
                    res = orig_cls.step(self_sched, *args, **kwargs)
                    ctx["next_step"] += 1
                    if ctx["next_step"] < int(num_iters) and (deadline_s - _now()) < deadline_margin_s:
                        if ctx["rank"] == 0:
                            patched_save(
                                ctx["model"],
                                ctx["optimizer"],
                                ctx["scheduler"],
                                ctx["save_dir"],
                                ctx["next_step"],
                                ctx["pretrained_path"],
                                hf_model_id,
                                distribute,
                            )
                        raise _DeadlineReached(ctx["next_step"], "step_boundary")
                    return res

            scheduler.__class__ = _HookedScheduler

        return start_step

    def _patched_validate(*args, **kwargs):
        if deadline_s is not None and ctx["next_step"] < int(num_iters):
            rem = deadline_s - _now()
            if rem < deadline_margin_s + ctx["last_val_s"]:
                if ctx["rank"] == 0 and ctx["model"] is not None and ctx["next_step"] > 0:
                    patched_save(
                        ctx["model"],
                        ctx["optimizer"],
                        ctx["scheduler"],
                        ctx["save_dir"],
                        ctx["next_step"],
                        ctx["pretrained_path"],
                        hf_model_id,
                        distribute,
                    )
                raise _DeadlineReached(ctx["next_step"], "before_val")
        t0 = _now()
        res = orig_validate(*args, **kwargs)
        ctx["last_val_s"] = _now() - t0
        return res

    upstream_mod.save_checkpoint = patched_save
    upstream_mod.load_checkpoint = _patched_load
    if orig_validate is not None:
        upstream_mod.validate = _patched_validate
    if orig_resolve is not None:
        upstream_mod.resolve_model_path = _patched_resolve

    try:
        try:
            if run_train_fn is None:
                upstream_mod.train()
            else:
                run_train_fn()
        except _DeadlineReached as exc:
            print(
                json.dumps({
                    "event": "deadline_exit",
                    "reason": exc.reason,
                    "step": exc.step,
                    "save_dir": str(ctx["save_dir"]),
                }),
                flush=True,
            )
            return EXIT_DEADLINE
    finally:
        if ctx["scheduler"] is not None and ctx["orig_sched_cls"] is not None:
            ctx["scheduler"].__class__ = ctx["orig_sched_cls"]
        upstream_mod.save_checkpoint = orig_save
        upstream_mod.load_checkpoint = orig_load
        if orig_validate is not None:
            upstream_mod.validate = orig_validate
        if orig_resolve is not None:
            upstream_mod.resolve_model_path = orig_resolve

    print(
        json.dumps({
            "event": "end",
            "num_iters": int(num_iters),
            "save_dir": str(ctx["save_dir"]),
            "exit_code": EXIT_COMPLETE,
        }),
        flush=True,
    )
    return EXIT_COMPLETE


def _run_in_scope(args_dict: dict, fn):
    import argbind

    with argbind.scope(args_dict):
        return fn()


def main(argv=None) -> int:
    wrapper_ap = argparse.ArgumentParser(add_help=False)
    wrapper_ap.add_argument("--keep-last", type=int, default=0)
    wrapper_ap.add_argument("--deadline-margin-s", type=float, default=300.0)
    wrapper_args, remaining = wrapper_ap.parse_known_args(argv)
    if wrapper_args.keep_last < 0:
        raise ValueError(f"--keep-last must be >= 0, got {wrapper_args.keep_last}")

    upstream_mod = load_upstream_module()
    import argbind
    from voxcpm.training.config import load_yaml_config

    if "-h" in remaining or "--help" in remaining:
        print(
            "Wrapper options: [--keep-last K] [--deadline-margin-s SECONDS]\n",
            file=sys.stderr,
        )

    orig_argv = sys.argv
    sys.argv = [orig_argv[0], *remaining]
    try:
        args = argbind.parse_args()
    finally:
        sys.argv = orig_argv

    config_file = args.get("config_path")
    if config_file:
        yaml_args = load_yaml_config(config_file)
        return run_wrapped(
            upstream_mod,
            save_path=yaml_args.get("save_path", "checkpoints"),
            num_iters=int(yaml_args.get("num_iters", 100_000)),
            pretrained_path=str(yaml_args.get("pretrained_path", "")),
            hf_model_id=str(yaml_args.get("hf_model_id", "")),
            distribute=bool(yaml_args.get("distribute", False)),
            keep_last=wrapper_args.keep_last,
            deadline_margin_s=wrapper_args.deadline_margin_s,
            run_train_fn=lambda: upstream_mod.train(**yaml_args),
        )

    return run_wrapped(
        upstream_mod,
        save_path=args.get("save_path", "checkpoints"),
        num_iters=int(args.get("num_iters", 100_000)),
        pretrained_path=str(args.get("pretrained_path", "")),
        hf_model_id=str(args.get("hf_model_id", "")),
        distribute=bool(args.get("distribute", False)),
        keep_last=wrapper_args.keep_last,
        deadline_margin_s=wrapper_args.deadline_margin_s,
        run_train_fn=lambda: _run_in_scope(args, upstream_mod.train),
    )


if __name__ == "__main__":
    raise SystemExit(main())

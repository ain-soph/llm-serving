#!/usr/bin/env python3
"""Synthesize from a VoxCPM2 fine-tune (LoRA checkpoint dir with lora_config.json, or a full checkpoint dir) with the
official PyTorch code, no reference audio (the fine-tuned default voice). Check that the checkpoint loads and speaks.

  infer.py --ckpt DIR [--base BASE_DIR] --texts TEXTS.json --out DIR [--device mps] [--seed 1] [--steps 10]
Writes <id>.wav and summary.json (durations, wall time; no text).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--base")
    ap.add_argument("--texts", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=10)
    a = ap.parse_args(argv)
    from voxcpm import VoxCPM
    t = time.time()
    lc = a.ckpt / "lora_config.json"
    if lc.exists():
        from voxcpm.model.voxcpm2 import LoRAConfig
        info = json.loads(lc.read_text())
        model = VoxCPM.from_pretrained(hf_model_id=a.base or info["base_model"], load_denoiser=False, optimize=False,
                                       device=a.device, lora_config=LoRAConfig(**info.get("lora_config", {})),
                                       lora_weights_path=str(a.ckpt))
    else:
        model = VoxCPM.from_pretrained(hf_model_id=str(a.ckpt), load_denoiser=False, optimize=False, device=a.device)
    load_s = time.time() - t
    sr = model.tts_model.sample_rate
    a.out.mkdir(parents=True, exist_ok=True)
    res = {"ckpt": str(a.ckpt), "load_s": round(load_s, 1), "items": {}}
    for k, txt in json.loads(a.texts.read_text(encoding="utf-8")).items():
        t = time.time()
        w = np.asarray(model.generate(text=txt, inference_timesteps=a.steps, denoise=False, seed=a.seed,
                                      max_len=1000), dtype=np.float32)
        wall = time.time() - t
        sf.write(a.out / f"{k}.wav", w, sr, subtype="FLOAT")
        res["items"][k] = {"audio_s": round(len(w) / sr, 2), "wall_s": round(wall, 2), "sr": sr,
                           "peak": round(float(np.abs(w).max()), 3) if len(w) else 0.0}
        print(k, res["items"][k], flush=True)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

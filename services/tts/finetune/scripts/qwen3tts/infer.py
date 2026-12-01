#!/usr/bin/env python3
"""Synthesize from a fine-tuned Qwen3-TTS custom_voice checkpoint with the official PyTorch code (MPS), as a check that
the saved checkpoint loads and produces audio. The serving check (MLX, services/tts/server.py) is separate.

  infer.py --ckpt DIR --speaker NAME --texts TEXTS.json --out DIR [--device mps] [--seed 1]
TEXTS.json: {"id": "text", ...}. Writes <id>.wav (24 kHz float) and summary.json (durations, wall time; no text).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--speaker", required=True)
    ap.add_argument("--texts", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    t = time.time()
    q = Qwen3TTSModel.from_pretrained(a.ckpt, dtype=torch.float32, attn_implementation="sdpa", device_map=a.device)
    load_s = time.time() - t
    texts = json.loads(a.texts.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    res = {"ckpt": a.ckpt, "load_s": round(load_s, 1), "items": {}}
    for k, txt in texts.items():
        torch.manual_seed(a.seed)
        t = time.time()
        wavs, sr = q.generate_custom_voice(text=txt, speaker=a.speaker, language="Auto")  # = codec_nothink, as in training (dataset.py) and server.py
        wall = time.time() - t
        w = np.asarray(wavs[0], dtype=np.float32)
        sf.write(a.out / f"{k}.wav", w, sr, subtype="FLOAT")
        res["items"][k] = {"audio_s": round(len(w) / sr, 2), "wall_s": round(wall, 2), "sr": sr,
                           "peak": round(float(np.abs(w).max()), 3) if len(w) else 0.0}
        print(k, res["items"][k], flush=True)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

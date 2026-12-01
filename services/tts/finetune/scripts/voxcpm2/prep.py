#!/usr/bin/env python3
"""VoxCPM2 fine-tune data prep: manifest -> 16 kHz mono float WAV cache + VoxCPM train jsonl {audio, text}.

Same decode as qwen3tts/prep.py (pinned ffmpeg AAC decoder, mono = mean(L, R)), resampled 48 -> 16 kHz (the AudioVAE
encoder rate of VoxCPM2) with python-soxr VHQ. The dataset is only read.

  prep.py --manifest train.jsonl --cache DIR --out voxcpm_train.jsonl [--sr 16000] [--gain g0]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen3tts"))
from gain import GAINS, apply_gain  # noqa: E402


def decode(path: str, sr: int, src_sr: int = 48000, gain: str = "g0") -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
    if path.endswith(".m4a"):
        cmd += ["-c:a", "aac"]
    cmd += ["-i", path, "-map", "0:a:0", "-ac", "1", "-f", "f32le", "pipe:1"]
    x = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype="<f4").astype(np.float64)
    x, _ = apply_gain(x, gain, src_sr)
    return soxr.resample(x, src_sr, sr, quality="VHQ").astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--gain", choices=GAINS, default="g0",
                    help="training-side input gain (../qwen3tts/gain.py); use a separate --cache per gain")
    a = ap.parse_args(argv)
    a.cache.mkdir(parents=True, exist_ok=True)
    n, secs = 0, 0.0
    with open(a.out, "w", encoding="utf-8") as fh:
        for l in a.manifest.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            w = a.cache / f"{r['clip_id']}.wav"
            if not w.exists():
                tmp = w.with_suffix(".tmp.wav")
                sf.write(tmp, decode(r["audio"], a.sr, gain=a.gain), a.sr, subtype="FLOAT")
                tmp.replace(w)
            fh.write(json.dumps({"audio": str(w.resolve()), "text": r["text"], "duration": r["duration_s"]},
                                ensure_ascii=False) + "\n")
            n += 1
            secs += r["duration_s"]
    print(json.dumps({"clips": n, "audio_s": round(secs, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

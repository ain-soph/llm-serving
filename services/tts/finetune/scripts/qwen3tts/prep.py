#!/usr/bin/env python3
"""Qwen3-TTS fine-tune data prep: manifest -> 24 kHz mono float WAV cache + 12 Hz codec codes (training side only).

The dataset is only read: each m4a (AAC LC, 48 kHz stereo) is decoded with ffmpeg's native AAC decoder (same pinned
decoder as the eval harness), downmixed to mono (mean of L/R), resampled 48 -> 24 kHz with python-soxr VHQ (Homebrew ffmpeg has no soxr) and stored
as float32 WAV under --cache. --gain (g0 | gm6 | lufs23, see gain.py) is applied at 48 kHz before resampling. Codes come from the model's own speech tokenizer (Qwen3-TTS-Tokenizer-12Hz, 16 codebooks,
12.5 frames/s).

  prep.py --manifest train.jsonl --model-dir BASE_DIR --cache DIR --out train_codes.jsonl [--device cpu|mps] [--batch 8] [--gain g0]
Output rows: the manifest row + wav (cache path), n_frames, audio_codes [[16 ints] x n_frames]. Prints aggregates only.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gain import GAINS, apply_gain  # noqa: E402

SR = 24000


def decode(path: str, src_sr: int = 48000, ffmpeg: str = "ffmpeg", gain: str = "g0"):
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
    if path.endswith(".m4a"):
        cmd += ["-c:a", "aac"]
    cmd += ["-i", path, "-map", "0:a:0", "-ac", "1", "-f", "f32le", "pipe:1"]  # native 48 kHz, mono = mean(L, R)
    p = subprocess.run(cmd, capture_output=True, check=True)
    x = np.frombuffer(p.stdout, dtype="<f4").astype(np.float64)
    x, g = apply_gain(x, gain, src_sr)
    return soxr.resample(x, src_sr, SR, quality="VHQ").astype(np.float32), g


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--model-dir", required=True, type=Path, help="Qwen3-TTS model dir (uses its speech_tokenizer/)")
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--gain", choices=GAINS, default="g0",
                    help="training-side input gain (gain.py); use a separate --cache per gain")
    a = ap.parse_args(argv)

    import torch
    from qwen_tts import Qwen3TTSTokenizer

    rows = [json.loads(l) for l in a.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    a.cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for r in rows:
        w = a.cache / f"{r['clip_id']}.wav"
        if not w.exists():
            x, _ = decode(r["audio"], gain=a.gain)
            tmp = w.with_suffix(".tmp.wav")
            sf.write(tmp, x, SR, subtype="FLOAT")
            tmp.replace(w)
        r["wav"], r["gain"] = str(w), a.gain
    t_dec = time.time() - t0

    tok = Qwen3TTSTokenizer.from_pretrained(str(a.model_dir / "speech_tokenizer"), device_map=a.device,
                                            dtype=torch.float32)
    t1 = time.time()
    done = {}
    if a.out.exists():
        for l in a.out.read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                done[d["clip_id"]] = d
    todo = [r for r in rows if r["clip_id"] not in done]
    # similar lengths per batch: less padding
    todo.sort(key=lambda r: r["duration_s"])
    with open(a.out, "a", encoding="utf-8") as fh:
        for i in range(0, len(todo), a.batch):
            b = todo[i:i + a.batch]
            wavs = [sf.read(r["wav"], dtype="float32")[0] for r in b]
            enc = tok.encode(wavs, sr=SR)
            for r, c in zip(b, enc.audio_codes):
                c = c.cpu().tolist()
                r = dict(r, audio_codes=c, n_frames=len(c))
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    t_enc = time.time() - t1
    audio_s = sum(r["duration_s"] for r in todo)
    print(json.dumps({"clips": len(rows), "encoded": len(todo), "audio_s": round(audio_s, 1),
                      "decode_s": round(t_dec, 1), "encode_s": round(t_enc, 1), "device": a.device,
                      "encode_x_realtime": round(audio_s / t_enc, 1) if t_enc > 0 and todo else None}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

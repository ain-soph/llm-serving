"""Brouhaha (Lavechin et al., ASRU 2023; github.com/marianne-m/brouhaha-vad, MIT): per-frame voice activity, speech-to-
noise ratio (SNR, dB) and C50 clarity (dB, the energy ratio of the first 50 ms of the room / effect impulse response
to the rest: low = reverberant), blind, from 16 kHz mono audio.

Inference-only port without pyannote.audio. The network is the official PyanNet (SincNet front end -> 3-layer
bidirectional LSTM 256 -> 2 x linear 128 -> vad / snr / c50 heads with the official sigmoid ranges); the 80 SincNet
band-pass filters depend only on learned parameters and are computed once by convert_brouhaha.py with the
official asteroid code and stored as a conv weight. Sliding inference reproduces pyannote.audio 3.3 `Inference` as
used by the official `BrouhahaInference.slide`: 6 s chunks every `step` s (official default 0.6 s), the remainder as
one last chunk tiled to 6 s, frame outputs overlap-added with a Hamming window per chunk, cropped to the audio
("loose", as pyannote). Frame step 270 samples (16.875 ms), receptive field 991 samples.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000
STRIDE = 270                 # SincNet stride 10, then 3 max-pools of 3
RF = 991                     # receptive field (samples) of one output frame


class _Net(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.wav_norm = nn.InstanceNorm1d(1, affine=True)
        self.sinc = nn.Conv1d(1, 80, 251, stride=cfg["sincnet"]["stride"], bias=False)
        self.conv1 = nn.Conv1d(80, 60, 5)
        self.conv2 = nn.Conv1d(60, 60, 5)
        self.norms = nn.ModuleList([nn.InstanceNorm1d(80, affine=True), nn.InstanceNorm1d(60, affine=True),
                                    nn.InstanceNorm1d(60, affine=True)])
        L = cfg["lstm"]
        self.lstm = nn.LSTM(60, L["hidden_size"], num_layers=L["num_layers"], bidirectional=L["bidirectional"],
                            batch_first=True)
        d = L["hidden_size"] * (2 if L["bidirectional"] else 1)
        self.linear = nn.ModuleList()
        for _ in range(cfg["linear"]["num_layers"]):
            self.linear.append(nn.Linear(d, cfg["linear"]["hidden_size"]))
            d = cfg["linear"]["hidden_size"]
        self.heads = nn.Linear(d, 3)             # vad, snr, c50 (the official three 1-unit heads, stacked)
        self.lo = torch.tensor([0.0, cfg["snr_range"][0], cfg["c50_range"][0]])
        self.hi = torch.tensor([1.0, cfg["snr_range"][1], cfg["c50_range"][1]])

    def forward(self, x):                       # (B, 1, n) -> (B, frames, 3)
        h = self.wav_norm(x)
        h = F.leaky_relu(self.norms[0](F.max_pool1d(torch.abs(self.sinc(h)), 3, 3)))
        h = F.leaky_relu(self.norms[1](F.max_pool1d(self.conv1(h), 3, 3)))
        h = F.leaky_relu(self.norms[2](F.max_pool1d(self.conv2(h), 3, 3)))
        h, _ = self.lstm(h.transpose(1, 2))
        for lin in self.linear:
            h = F.leaky_relu(lin(h))
        # official ParametricSigmoid(alpha=MAX, beta=MIN): (MIN - MAX) * sigmoid + MAX; vad: plain sigmoid
        s = torch.sigmoid(self.heads(h))
        out = torch.empty_like(s)
        out[..., 0] = s[..., 0]
        out[..., 1:] = (self.lo[1:].to(s) - self.hi[1:].to(s)) * s[..., 1:] + self.hi[1:].to(s)
        return out


def _num_frames(n):
    for k, st in ((251, 10), (3, 3), (5, 1), (3, 3), (5, 1), (3, 3)):
        n = (n - k) // st + 1
    return n


class Brouhaha:
    AXES = ("vad", "snr", "c50")

    def __init__(self, path, device="mps"):
        from safetensors.torch import load_file
        path = Path(path)
        self.cfg = json.loads((path / "config.json").read_text())
        sd = load_file(str(path / "brouhaha.safetensors"))
        m = {"sincnet.wav_norm1d.weight": "wav_norm.weight", "sincnet.wav_norm1d.bias": "wav_norm.bias",
             "sincnet.sinc.weight": "sinc.weight", "sincnet.conv1d.1.weight": "conv1.weight",
             "sincnet.conv1d.1.bias": "conv1.bias", "sincnet.conv1d.2.weight": "conv2.weight",
             "sincnet.conv1d.2.bias": "conv2.bias"}
        for i in range(3):
            m[f"sincnet.norm1d.{i}.weight"] = f"norms.{i}.weight"
            m[f"sincnet.norm1d.{i}.bias"] = f"norms.{i}.bias"
        new = {}
        for k, v in sd.items():
            if k in m:
                new[m[k]] = v
            elif k.startswith(("lstm.", "linear.")):
                new[k] = v
        new["heads.weight"] = torch.cat([sd[f"classifier.linears.{h}.weight"] for h in self.AXES], 0)
        new["heads.bias"] = torch.cat([sd[f"classifier.linears.{h}.bias"] for h in self.AXES], 0)
        self.net = _Net(self.cfg)
        self.net.load_state_dict(new, strict=True)
        self.device = torch.device(device)
        self.net = self.net.to(self.device).eval()
        self.window = int(self.cfg["duration"] * SR)
        self.frames_per_chunk = _num_frames(self.window)
        self.frame_step = STRIDE / SR
        self.frame_duration = RF / SR

    @torch.inference_mode()
    def _infer(self, batch):
        b = torch.from_numpy(np.ascontiguousarray(np.stack(batch))).to(self.device)[:, None, :]
        return self.net(b).float().cpu().numpy()

    def frames(self, x, step=0.6, batch_size=32):
        """float32 mono 16 kHz -> (frames, 3) [vad prob, SNR dB, C50 dB] at 16.875 ms (frame i covers samples
        [270 i, 270 i + 991)), exactly the official sliding-window aggregation."""
        return self.frames_many([x], step, batch_size)[0]

    def frames_many(self, xs, step=0.6, batch_size=32):
        """Several pieces; their 6 s chunks share batches (a 4 h track has 24,000 overlapping chunks, cut batch by
        batch; 100 short clips have ~300). Each piece is aggregated on its own, as if it were a file of its own."""
        W, S = self.window, int(round(step * SR))
        Fc, K, fstep = self.frames_per_chunk, 3, self.frame_step
        ham = np.hamming(Fc).reshape(-1, 1)
        plan, state = [], []
        for pi, x in enumerate(xs):
            x = np.asarray(x, dtype=np.float32)
            n = len(x)
            num_chunks = (n - W) // S + 1 if n >= W else 0
            has_last = n < W or (n - W) % S > 0
            C = num_chunks + int(has_last)
            total = int(np.rint((self.cfg["duration"] + (C - 1) * step) / fstep)) + 1
            state.append([x, num_chunks, has_last, np.zeros((total, K), np.float32), np.zeros((total, K), np.float32)])
            plan += [(pi, k) for k in range(C)]

        def chunk(pi, k):
            x, num_chunks = state[pi][0], state[pi][1]
            if k < num_chunks:
                return x[k * S:k * S + W]
            last = x[num_chunks * S:]                # official: the remainder tiled to the window length
            return np.tile(last, W // len(last) + 1)[:W] if len(last) else np.zeros(W, np.float32)
        for b0 in range(0, len(plan), batch_size):
            part = plan[b0:b0 + batch_size]
            scores = self._infer([chunk(pi, k) for pi, k in part])
            for (pi, k), sc in zip(part, scores):
                acc, cnt = state[pi][3], state[pi][4]
                s0 = int(np.rint(k * step / fstep))  # pyannote closest_frame(chunk start + 0.5 frame duration)
                acc[s0:s0 + Fc] += sc * ham
                cnt[s0:s0 + Fc] += ham
        out = []
        for x, _, has_last, acc, cnt in state:
            avg = acc / np.maximum(cnt, 1e-12)
            if has_last:                             # SlidingWindowFeature.crop(Segment(0, n / sr), mode="loose")
                avg = avg[:min(int(math.floor(len(x) / SR / fstep)) + 1, len(avg))]
            out.append(avg)
        return out

    def grid(self, fr, seconds=1.0, onset=None, min_speech_frames=5):
        """Frames -> cells of `seconds` (cell j = [j s, (j+1) s), by frame start): speech ratio and the median C50 / SNR
        over the cell's speech frames (vad >= onset), or over all its frames when it has fewer than min_speech_frames
        (use speech_ratio to mask those)."""
        onset = self.cfg["vad_onset"] if onset is None else onset
        n = len(fr)
        cell = np.floor(np.arange(n) * self.frame_step / seconds).astype(np.int64)
        m = int(cell[-1]) + 1 if n else 0
        sr_, c50, snr = np.zeros(m, np.float32), np.zeros(m, np.float32), np.zeros(m, np.float32)
        bounds = np.searchsorted(cell, np.arange(m + 1))
        for j in range(m):
            f = fr[bounds[j]:bounds[j + 1]]
            sp = f[:, 0] >= onset
            sel = f[sp] if sp.sum() >= min_speech_frames else f
            sr_[j] = sp.mean() if len(f) else 0.0
            c50[j] = np.median(sel[:, 2]) if len(sel) else 0.0
            snr[j] = np.median(sel[:, 1]) if len(sel) else 0.0
        return {"speech_ratio": sr_, "c50": c50, "snr": snr}

    def summarize(self, fr, onset=None):
        """Per-span summary: C50 / SNR over speech frames (vad >= onset; all frames if there are fewer than 10)."""
        onset = self.cfg["vad_onset"] if onset is None else onset
        sp = fr[:, 0] >= onset
        sel = fr[sp] if sp.sum() >= 10 else fr
        q = lambda a, p: float(np.percentile(a, p)) if len(a) else None
        return {"speech_ratio": float(sp.mean()) if len(fr) else 0.0, "speech_frames": int(sp.sum()),
                "C50": q(sel[:, 2], 50), "C50_p10": q(sel[:, 2], 10), "C50_mean": float(sel[:, 2].mean()) if len(sel) else None,
                "SNR": q(sel[:, 1], 50), "SNR_mean": float(sel[:, 1].mean()) if len(sel) else None}

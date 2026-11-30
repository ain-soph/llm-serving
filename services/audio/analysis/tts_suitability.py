"""lab260/TTS-Suitability-Classifier (Apache-2.0): is a speech segment suitable as TTS training data?
Binary classifier on the 300M wav2vec2 encoder of facebook/omniASR (fairseq2 wav2vec2_asr 300m), released as one FP32
ONNX file plus inference.py. This is the same network in PyTorch (weights converted from model.onnx by the node that
consumes them: convert_tts_suitability.py -> torch/model.safetensors), so it runs on
MPS in the shared environment (onnxruntime has no wheel for Python 3.15). Graph, in ONNX order:
  7 conv layers (512 channels; kernels 10,3,3,3,3,2,2, strides 5,2,2,2,2,2,2) each with LayerNorm over channels and
  exact GELU -> LayerNorm(512) -> Linear 512->1024 -> + GELU(grouped conv 1024, kernel 128, 16 groups, last frame
  dropped) -> 24 pre-LN transformer layers (16 heads, FFN 4096, exact GELU) -> LayerNorm -> Linear 1024->2 per frame
  -> pooled: sum of the first 499 frames / 499 (the export baked the frame count of its 10 s trace input into the
  pooling; shorter inputs are therefore summed over their frames and still divided by 499, exactly as the ONNX does).
Steps of inference.py around the model (unchanged): waveform layer norm (float64 mean / variance, eps 1e-5) over the
whole piece, 10 s chunks (160000 samples; several chunks are zero-padded to the longest), logits averaged over chunks,
softmax -> p_not_tts / p_tts, label = argmax.
"""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SR = 16000
CHUNK = 160_000
LABELS = ("not_tts", "tts")
KERNELS = (10, 3, 3, 3, 3, 2, 2)
STRIDES = (5, 2, 2, 2, 2, 2, 2)


class _Layer(nn.Module):
    def __init__(self, d=1024, heads=16, ffn=4096):
        super().__init__()
        self.heads = heads
        self.attn_ln, self.ffn_ln = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v, self.output = (nn.Linear(d, d) for _ in range(4))
        self.ffn_inner, self.ffn_output = nn.Linear(d, ffn), nn.Linear(ffn, d)

    def forward(self, x):
        B, T, D = x.shape
        h = self.attn_ln(x)
        q, k, v = (f(h).view(B, T, self.heads, D // self.heads).transpose(1, 2) for f in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.output(a.transpose(1, 2).reshape(B, T, D))
        return x + self.ffn_output(F.gelu(self.ffn_inner(self.ffn_ln(x))))


class _Net(nn.Module):
    def __init__(self, pool_frames=499, pool_divisor=499.0):
        super().__init__()
        self.fe = nn.ModuleList()
        for i, (k, s) in enumerate(zip(KERNELS, STRIDES)):
            blk = nn.Module()
            blk.conv = nn.Conv1d(1 if i == 0 else 512, 512, k, stride=s)
            blk.ln = nn.LayerNorm(512)
            self.fe.append(blk)
        self.post_ln = nn.LayerNorm(512)
        self.proj = nn.Linear(512, 1024)
        self.pos = nn.Module()
        self.pos.conv = nn.Conv1d(1024, 1024, 128, padding=64, groups=16)
        self.layers = nn.ModuleList(_Layer() for _ in range(24))
        self.final_ln = nn.LayerNorm(1024)
        self.head = nn.Linear(1024, 2)
        self.pool_frames, self.pool_divisor = pool_frames, pool_divisor

    def forward(self, wav):                      # [B, N] -> logits [B, 2]
        x = wav[:, None, :]
        for blk in self.fe:
            x = F.gelu(blk.ln(blk.conv(x).transpose(1, 2)).transpose(1, 2))
        x = self.proj(self.post_ln(x.transpose(1, 2)))
        x = x + F.gelu(self.pos.conv(x.transpose(1, 2))[:, :, :-1]).transpose(1, 2)
        for layer in self.layers:
            x = layer(x)
        logits = self.head(self.final_ln(x))     # [B, T, 2]
        return logits[:, :self.pool_frames].sum(dim=1) / self.pool_divisor


class TTSSuitability:
    def __init__(self, path, device="mps"):
        from safetensors import safe_open
        from safetensors.torch import load_file
        f = Path(path) / "torch" / "model.safetensors"
        with safe_open(str(f), "pt") as h:
            meta = h.metadata() or {}
        self.net = _Net(int(meta.get("pool_frames", 499)), float(meta.get("pool_divisor", 499.0)))
        self.net.load_state_dict(load_file(str(f)), strict=True)
        self.device = torch.device(device)
        self.net.eval().to(self.device)

    @staticmethod
    def chunks(x):
        """inference.py: layer_norm (float64 statistics) then 10 s chunks, zero-padded to the longest."""
        x = np.asarray(x, dtype=np.float32)
        x = ((x - x.mean(dtype=np.float64)) / np.sqrt(x.var(dtype=np.float64) + 1e-5)).astype(np.float32)
        if x.size <= CHUNK:
            return x[None, :]
        parts = [x[s:s + CHUNK] for s in range(0, x.size, CHUNK)]
        out = np.zeros((len(parts), max(p.size for p in parts)), dtype=np.float32)
        for i, p in enumerate(parts):
            out[i, :p.size] = p
        return out

    @torch.inference_mode()
    def score(self, pieces, batch_size=16):
        """Chunks of the same length run together (no padding mask in the network)."""
        rows, owner = [], []
        for i, p in enumerate(pieces):
            c = self.chunks(p)
            rows.extend(c)
            owner.extend([i] * len(c))
        logits = [None] * len(rows)
        groups = {}
        for j, r in enumerate(rows):
            groups.setdefault(r.size, []).append(j)
        bs = max(1, int(batch_size))
        for idx in groups.values():
            for s in range(0, len(idx), bs):
                sel = idx[s:s + bs]
                y = self.net(torch.from_numpy(np.stack([rows[j] for j in sel])).to(self.device)).float().cpu().numpy()
                for k, j in enumerate(sel):
                    logits[j] = y[k]
        owner = np.array(owner)
        out = []
        for i in range(len(pieces)):
            lg = np.mean([logits[j] for j in np.flatnonzero(owner == i)], axis=0).astype(np.float64)
            pr = np.exp(lg - lg.max())
            pr /= pr.sum()
            c = int(pr.argmax())
            out.append({"label": LABELS[c], "scores": {"p_tts": float(pr[1]), "p_not_tts": float(pr[0])},
                        "logits": [float(v) for v in lg], "chunks": int(np.count_nonzero(owner == i))})
        return out

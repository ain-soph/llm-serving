"""BS-RoFormer (band-split RoPE transformer) vocal separation in MLX.

Inference-only port of ZFTurbo Music-Source-Separation-Training `models/bs_roformer/bs_roformer.py` (MIT, itself from
lucidrains/BS-RoFormer) plus its chunked `demix` (overlap-add with linear fades), for checkpoints such as unwa's
BS-Roformer Leap Xe. Differences from the PyTorch code are only in how the same arithmetic is laid out:
- the per-band input projections and mask-estimator MLPs (90 small modules) run as one batched matmul per band width;
- RoPE uses mx.fast.rope (interleaved pairs, base 10000 = rotary_embedding_torch's layout), RMSNorm mx.fast.rms_norm
  (x / rms(x) * gamma, the same as F.normalize(x) * sqrt(d) * gamma except for an all-zero vector, which stays zero);
- STFT / iSTFT (center, reflect padding, periodic Hann window, window-square normalisation) are written out with
  mx.fft and run in float32.

Precision: `dtype` applies to the transformer stack (attention + feed-forward); band split, mask estimator, STFT,
iSTFT and the overlap-add stay float32 unless `head_dtype` says otherwise. See reports/bs-roformer.md for the
measured error of each choice against the official FP32 PyTorch output.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np


@dataclass
class Config:
    dim: int = 256
    depth: int = 16
    heads: int = 8
    dim_head: int = 64
    ff_mult: int = 4
    mlp_expansion_factor: int = 4
    mask_estimator_depth: int = 2
    freqs_per_bands: tuple = ()
    n_fft: int = 2048
    hop_length: int = 512
    win_length: int = 2048
    sample_rate: int = 44100
    chunk_size: int = 881559
    num_overlap: int = 2
    batch_size: int = 2
    zero_dc: bool = True
    stereo: bool = True
    num_stems: int = 1
    target: str = "vocals"

    @classmethod
    def from_msst_yaml(cls, path):
        import yaml
        d = yaml.load(open(path), Loader=yaml.FullLoader)
        m, a, inf = d["model"], d["audio"], d.get("inference", {})
        assert m.get("time_transformer_depth", 1) == 1 and m.get("freq_transformer_depth", 1) == 1
        assert not m.get("linear_transformer_depth") and not m.get("skip_connection") and not m.get("use_pope")
        return cls(dim=m["dim"], depth=m["depth"], heads=m.get("heads", 8), dim_head=m.get("dim_head", 64),
                   mlp_expansion_factor=m.get("mlp_expansion_factor", 4),
                   mask_estimator_depth=m.get("mask_estimator_depth", 2),
                   freqs_per_bands=tuple(m["freqs_per_bands"]), n_fft=m.get("stft_n_fft", 2048),
                   hop_length=m.get("stft_hop_length", 512), win_length=m.get("stft_win_length", 2048),
                   sample_rate=a.get("sample_rate", 44100), chunk_size=inf.get("chunk_size", a["chunk_size"]),
                   num_overlap=inf.get("num_overlap", 2), batch_size=inf.get("batch_size", 2),
                   zero_dc=m.get("zero_dc", True), stereo=m.get("stereo", True), num_stems=m.get("num_stems", 1),
                   target=d.get("training", {}).get("target_instrument") or "vocals")


def _groups(dims):
    """Consecutive runs of equal band widths: [(start_band, count, width)]."""
    out, i = [], 0
    while i < len(dims):
        j = i
        while j < len(dims) and dims[j] == dims[i]:
            j += 1
        out.append((i, j - i, dims[i]))
        i = j
    return out


def rms_norm(x, w):
    return mx.fast.rms_norm(x, w, 1e-30)


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.h, self.dh = c.heads, c.dim_head
        inner = c.heads * c.dim_head
        self.norm = mx.ones((c.dim,))
        self.to_qkv = nn.Linear(c.dim, inner * 3, bias=False)
        self.to_gates = nn.Linear(c.dim, c.heads)
        self.to_out = nn.Linear(inner, c.dim, bias=False)

    def __call__(self, x):
        B, N, _ = x.shape
        x = rms_norm(x, self.norm)
        qkv = self.to_qkv(x).reshape(B, N, 3, self.h, self.dh).transpose(2, 0, 3, 1, 4)
        q = mx.fast.rope(qkv[0], self.dh, traditional=True, base=10000.0, scale=1.0, offset=0)
        k = mx.fast.rope(qkv[1], self.dh, traditional=True, base=10000.0, scale=1.0, offset=0)
        o = mx.fast.scaled_dot_product_attention(q, k, qkv[2], scale=self.dh ** -0.5)
        o = o * mx.sigmoid(self.to_gates(x)).transpose(0, 2, 1)[..., None]
        return self.to_out(o.transpose(0, 2, 1, 3).reshape(B, N, -1))


class FeedForward(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.norm = mx.ones((c.dim,))
        self.w1 = nn.Linear(c.dim, c.dim * c.ff_mult)
        self.w2 = nn.Linear(c.dim * c.ff_mult, c.dim)

    def __call__(self, x):
        return self.w2(nn.gelu(self.w1(rms_norm(x, self.norm))))


class Layer(nn.Module):
    """One depth level: a time-axis and a frequency-axis transformer layer (attention + feed-forward each)."""

    def __init__(self, c: Config):
        super().__init__()
        self.t_attn, self.t_ff, self.f_attn, self.f_ff = Attention(c), FeedForward(c), Attention(c), FeedForward(c)

    def __call__(self, x):
        B, T, F, D = x.shape
        y = x.transpose(0, 2, 1, 3).reshape(B * F, T, D)
        y = y + self.t_attn(y)
        y = y + self.t_ff(y)
        y = y.reshape(B, F, T, D).transpose(0, 2, 1, 3).reshape(B * T, F, D)
        y = y + self.f_attn(y)
        y = y + self.f_ff(y)
        return y.reshape(B, T, F, D)


class BSRoFormer(nn.Module):
    def __init__(self, c: Config, dtype=mx.float32, head_dtype=mx.float32):
        super().__init__()
        self.c, self.dtype, self.head_dtype = c, dtype, head_dtype
        ch = 2 if c.stereo else 1
        self.band_dims = [2 * f * ch for f in c.freqs_per_bands]
        self.groups = _groups(self.band_dims)
        hid = c.dim * c.mlp_expansion_factor
        assert c.mask_estimator_depth == 2, "only the 2-layer mask-estimator MLP is implemented"
        # stacked per-band weights, one entry per run of equal widths
        self.bs_norm = [mx.ones((n, w)) for _, n, w in self.groups]
        self.bs_w = [mx.zeros((n, w, c.dim)) for _, n, w in self.groups]
        self.bs_b = [mx.zeros((n, 1, c.dim)) for _, n, w in self.groups]
        self.me_w1 = [mx.zeros((n, c.dim, hid)) for _, n, w in self.groups]
        self.me_b1 = [mx.zeros((n, 1, hid)) for _, n, w in self.groups]
        self.me_w2 = [mx.zeros((n, hid, 2 * w)) for _, n, w in self.groups]
        self.me_b2 = [mx.zeros((n, 1, 2 * w)) for _, n, w in self.groups]
        self.layers = [Layer(c) for _ in range(c.depth)]
        self.final_norm = mx.ones((c.dim,))
        win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(c.win_length) / c.win_length)   # torch.hann_window (periodic)
        assert c.win_length == c.n_fft
        self._window = mx.array(win.astype(np.float32))
        self._env_cache = {}
        self.freeze()

    # ------------------------------------------------------------------ weights
    @staticmethod
    def remap(sd: dict, c: Config) -> dict:
        """PyTorch BSRoformer state dict (numpy arrays) -> this module's parameter tree (numpy, float32)."""
        ch = 2 if c.stereo else 1
        dims = [2 * f * ch for f in c.freqs_per_bands]
        out = {}
        for i in range(c.depth):
            for ax, j in (("t", 0), ("f", 1)):
                p = f"layers.{i}.{j}.layers.0."
                q = f"layers.{i}.{ax}_"
                out[q + "attn.norm"] = sd[p + "0.norm.gamma"]
                out[q + "attn.to_qkv.weight"] = sd[p + "0.to_qkv.weight"]
                out[q + "attn.to_gates.weight"] = sd[p + "0.to_gates.weight"]
                out[q + "attn.to_gates.bias"] = sd[p + "0.to_gates.bias"]
                out[q + "attn.to_out.weight"] = sd[p + "0.to_out.0.weight"]
                out[q + "ff.norm"] = sd[p + "1.net.0.gamma"]
                out[q + "ff.w1.weight"] = sd[p + "1.net.1.weight"]
                out[q + "ff.w1.bias"] = sd[p + "1.net.1.bias"]
                out[q + "ff.w2.weight"] = sd[p + "1.net.4.weight"]
                out[q + "ff.w2.bias"] = sd[p + "1.net.4.bias"]
                fr = sd.get(f"layers.{i}.{j}.layers.0.0.rotary_embed.freqs")
                if fr is not None:   # the checkpoint's RoPE frequencies must be the standard base-10000 ones
                    ref = 1.0 / (10000 ** (np.arange(0, c.dim_head, 2, dtype=np.float32) / c.dim_head))
                    assert np.allclose(fr, ref, rtol=1e-6), "non-standard RoPE frequencies"
        out["final_norm"] = sd["final_norm.gamma"]
        for g, (s, n, w) in enumerate(_groups(dims)):
            idx = range(s, s + n)
            out[f"bs_norm.{g}"] = np.stack([sd[f"band_split.to_features.{b}.0.gamma"] for b in idx])
            out[f"bs_w.{g}"] = np.stack([sd[f"band_split.to_features.{b}.1.weight"].T for b in idx])
            out[f"bs_b.{g}"] = np.stack([sd[f"band_split.to_features.{b}.1.bias"][None] for b in idx])
            m = "mask_estimators.0.to_freqs."
            out[f"me_w1.{g}"] = np.stack([sd[f"{m}{b}.0.0.weight"].T for b in idx])
            out[f"me_b1.{g}"] = np.stack([sd[f"{m}{b}.0.0.bias"][None] for b in idx])
            out[f"me_w2.{g}"] = np.stack([sd[f"{m}{b}.0.2.weight"].T for b in idx])
            out[f"me_b2.{g}"] = np.stack([sd[f"{m}{b}.0.2.bias"][None] for b in idx])
        return out

    @classmethod
    def load(cls, model_dir, dtype=mx.float32, head_dtype=mx.float32):
        """model_dir holds config.json (this Config) and model.safetensors (written by convert.py)."""
        model_dir = Path(model_dir)
        c = Config(**json.loads((model_dir / "config.json").read_text()))
        c.freqs_per_bands = tuple(c.freqs_per_bands)
        m = cls(c, dtype, head_dtype)
        w = mx.load(str(model_dir / "model.safetensors"))
        head = ("bs_", "me_")
        w = {k: v.astype(head_dtype if k.startswith(head) else dtype) for k, v in w.items()}
        m.load_weights(list(w.items()), strict=True)
        mx.eval(m.parameters())
        return m

    # ------------------------------------------------------------------ STFT
    def stft(self, x):
        """[N, T] float32 -> complex [N, F, frames] (torch.stft center=True, reflect, periodic Hann, onesided)."""
        n, hop = self.c.n_fft, self.c.hop_length
        p = n // 2
        x = mx.concatenate([x[:, 1:p + 1][:, ::-1], x, x[:, -p - 1:-1][:, ::-1]], axis=1)
        frames = 1 + (x.shape[1] - n) // hop
        idx = mx.arange(n)[None, :] + hop * mx.arange(frames)[:, None]
        fr = x[:, idx] * self._window
        return mx.fft.rfft(fr, axis=-1).transpose(0, 2, 1)

    def _envelope(self, frames, length):
        key = (frames, length)
        if key not in self._env_cache:
            n, hop = self.c.n_fft, self.c.hop_length
            w2 = np.asarray(self._window) ** 2
            env = np.zeros(n + hop * (frames - 1), np.float64)
            for f in range(frames):
                env[f * hop:f * hop + n] += w2
            env = env[n // 2:n // 2 + length]
            assert env.min() > 1e-11
            self._env_cache[key] = mx.array((1.0 / env).astype(np.float32))
        return self._env_cache[key]

    def istft(self, spec, length):
        """complex [N, F, frames] -> [N, length] (torch.istft center=True with the same window)."""
        n, hop = self.c.n_fft, self.c.hop_length
        N, _, frames = spec.shape
        fr = mx.fft.irfft(spec.transpose(0, 2, 1), n=n, axis=-1) * self._window      # [N, frames, n]
        k = n // hop
        assert n % hop == 0
        total = hop * (frames - 1) + n
        out = None
        for j in range(k):
            seg = fr[:, :, j * hop:(j + 1) * hop].reshape(N, frames * hop)
            seg = mx.pad(seg, [(0, 0), (j * hop, total - frames * hop - j * hop)])
            out = seg if out is None else out + seg
        out = out[:, n // 2:n // 2 + length]
        return out * self._envelope(frames, length)

    # ------------------------------------------------------------------ network
    def band_split(self, x):
        """x [B, T, sum(band_dims)] float32 -> [B, T, bands, dim]."""
        B, T, _ = x.shape
        outs, pos = [], 0
        for g, (s, n, w) in enumerate(self.groups):
            xg = x[:, :, pos:pos + n * w].reshape(B * T, n, w).astype(self.head_dtype)
            pos += n * w
            xg = rms_norm(xg, mx.ones((w,), self.head_dtype)) * self.bs_norm[g]
            yg = mx.matmul(xg.transpose(1, 0, 2), self.bs_w[g]) + self.bs_b[g]            # [n, B*T, dim]
            outs.append(yg)
        y = mx.concatenate(outs, axis=0)                                                    # [bands, B*T, dim]
        return y.transpose(1, 0, 2).reshape(B, T, -1, self.c.dim)

    def mask_estimator(self, x):
        """x [B, T, bands, dim] -> mask [B, T, sum(band_dims)] float32."""
        B, T, F, D = x.shape
        x = x.reshape(B * T, F, D).transpose(1, 0, 2).astype(self.head_dtype)             # [bands, B*T, dim]
        outs = []
        for g, (s, n, w) in enumerate(self.groups):
            h = mx.tanh(mx.matmul(x[s:s + n], self.me_w1[g]) + self.me_b1[g])
            h = mx.matmul(h, self.me_w2[g]) + self.me_b2[g]                                  # [n, B*T, 2w]
            h = h[..., :w] * mx.sigmoid(h[..., w:])                                          # GLU
            outs.append(h.transpose(1, 0, 2).reshape(B * T, n * w))
        return mx.concatenate(outs, axis=1).reshape(B, T, -1).astype(mx.float32)

    def trunk(self, x):
        x = x.astype(self.dtype)
        for layer in self.layers:
            x = layer(x)
        return rms_norm(x, self.final_norm)

    def __call__(self, audio):
        """audio [B, 2, T] float32 -> target stem [B, 2, T] float32."""
        B, S, T = audio.shape
        spec = self.stft(audio.reshape(B * S, T))                                        # [B*S, F, frames]
        Fq, fr = spec.shape[1], spec.shape[2]
        spec = spec.reshape(B, S, Fq, fr).transpose(0, 2, 1, 3).reshape(B, Fq * S, fr)   # 'b s f t -> b (f s) t'
        real = mx.stack([spec.real, spec.imag], axis=-1)                                   # [B, F*S, t, 2]
        x = real.transpose(0, 2, 1, 3).reshape(B, fr, Fq * S * 2)                          # 'b f t c -> b t (f c)'
        x = self.band_split(x)
        x = self.trunk(x)
        mask = self.mask_estimator(x).reshape(B, fr, Fq * S, 2).transpose(0, 2, 1, 3)    # [B, F*S, t, 2]
        mask = mask[..., 0] + 1j * mask[..., 1]
        out = (spec * mask).reshape(B, Fq, S, fr).transpose(0, 2, 1, 3).reshape(B * S, Fq, fr)
        if self.c.zero_dc:
            out = mx.concatenate([mx.zeros_like(out[:, :1]), out[:, 1:]], axis=1)
        return self.istft(out, T).reshape(B, S, T)


def _fade_window(size, fade):
    w = np.ones(size, np.float32)
    w[:fade] = np.linspace(0, 1, fade, dtype=np.float32)
    w[-fade:] = np.linspace(1, 0, fade, dtype=np.float32)
    return w


def separate(model: BSRoFormer, mix: np.ndarray, batch_size: int | None = None, chunk_size: int | None = None,
             num_overlap: int | None = None, progress=None) -> np.ndarray:
    """separate_stream() on an in-memory track: mix float32 [S, T] (S = 1 or 2, any strides; never copied) ->
    target stem float32 [2, T]."""
    out = np.empty((2, mix.shape[-1]), np.float32)
    pos = 0

    def write(block):
        nonlocal pos
        out[:, pos:pos + block.shape[1]] = block
        pos += block.shape[1]

    separate_stream(model, lambda a, b: mix[:, a:b], mix.shape[-1], write, batch_size, chunk_size, num_overlap,
                    progress)
    return out


def separate_stream(model: BSRoFormer, read, T0: int, write, batch_size: int | None = None,
                    chunk_size: int | None = None, num_overlap: int | None = None, progress=None) -> None:
    """Chunked overlap-add inference, the same schedule as MSST demix (generic mode): reflect-pad the track by
    `border` on both sides when it is longer than 2 * border, chunks of chunk_size every chunk_size // num_overlap
    samples (last one reflect- or zero-padded), linear fades of chunk_size // 10 except at the track's ends,
    weighted average.

    read(a, b) -> float32 [S, b - a]: samples a..b of the track (S = 1 or 2; a mono track is fed to the model as two
    identical channels). write(block float32 [2, n]) receives the separated stem in order, in finished pieces.
    Memory does not depend on the track's length: the reflect padding is built per chunk, and the output is
    accumulated in a window of (batch - 1) * step + chunk_size samples that is flushed as soon as no later chunk
    overlaps it. The additions happen in the same order as a whole-track accumulator (bit-identical result)."""
    c = model.c
    C = chunk_size or c.chunk_size
    N = num_overlap or c.num_overlap
    bs = batch_size or c.batch_size
    fade, step = C // 10, C // N
    border = C - step
    pad = border if (T0 > 2 * border and border > 0) else 0
    L = T0 + 2 * pad                               # length of the (virtual) padded track

    def padded(a, b):                              # padded[:, a:b] with padded = np.pad(track, pad, "reflect")
        if a >= pad and b <= T0 + pad:
            return read(a - pad, b - pad)
        idx = np.abs(np.arange(a - pad, b - pad))     # reflection at the start (pad < T0, so one fold suffices)
        idx = np.where(idx >= T0, 2 * (T0 - 1) - idx, idx)
        lo = int(idx.min())
        return read(lo, int(idx.max()) + 1)[:, idx - lo]

    win = _fade_window(C, fade)
    W = (bs - 1) * step + C                        # accumulator window, unpadded positions base .. base + W
    result = np.zeros((2, W), np.float32)
    counter = np.zeros(W, np.float32)
    base = 0
    starts = list(range(0, L, step))
    for b0 in range(0, len(starts), bs):
        batch, locs = [], []
        for i in starts[b0:b0 + bs]:
            part = padded(i, min(i + C, L))
            if part.shape[0] == 1:
                part = np.repeat(part, 2, axis=0)
            n = part.shape[-1]
            if n < C:
                part = np.pad(part, ((0, 0), (0, C - n)), mode="reflect" if n > C // 2 else "constant")
            batch.append(part)
            locs.append((i, n))
        y = model(mx.array(np.stack(batch)))
        y = np.array(y.astype(mx.float32))
        for j, (i, n) in enumerate(locs):
            w = win
            first, last = i == 0, i + step >= L
            if first or last:
                w = win.copy()
                if first:
                    w[:fade] = 1
                if last:
                    w[-fade:] = 1
            a, b = max(i, pad), min(i + n, pad + T0)          # the part of this chunk inside the unpadded track
            if a < b:
                ra, rb = a - pad - base, b - pad - base
                result[:, ra:rb] += y[j, :, a - i:b - i] * w[a - i:b - i]
                counter[ra:rb] += w[a - i:b - i]
        nxt = starts[b0 + bs] if b0 + bs < len(starts) else None
        done = T0 if nxt is None else min(T0, max(nxt - pad, 0))   # positions before this are final
        if done > base:
            k = done - base
            out = result[:, :k] / counter[:k]
            write(np.nan_to_num(out, copy=False, nan=0.0))
            result[:, :W - k] = result[:, k:].copy()
            result[:, W - k:] = 0
            counter[:W - k] = counter[k:].copy()
            counter[W - k:] = 0
            base = done
        if progress:
            progress(min(len(starts), b0 + bs), len(starts))

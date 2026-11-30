"""Speaker embeddings: ReDimNet2+ (lab260/redimnet2-plus, LMFT checkpoint) and ReDimNet2-B6 (PalabraAI release
b6-vb2+vox2+cnc2_v0-lm), both on the official ReDimNet2 code (package redimnet2, ain-soph fork = upstream c5bbe0b +
pyproject.toml).

ReDimNet2+ is the B6 backbone with the redimnet2-plus repo's frontend (norm_signal off, pre-emphasis on, 72 mel bands)
and a 2-D head (out_channels 224 x 9 frequency rows = 2016, as the repo's submission script infers from the
checkpoint). Upstream ReDimNet2Wrap with that configuration reproduces the repo's own vendored code to 1e-7
(eval/check_plus_upstream.py). Embeddings: model(waveform [B, samples]) -> [B, 192]; the official scoring
L2-normalizes them and compares by cosine. Inputs of different lengths are never padded together (padding would enter
the statistics pooling): only equal-length windows share a batch.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from redimnet2 import ReDimNet2Wrap

SR = 16000
# MPS memory grows ~120 MB per 1.5 s window in a batch (measured: batch 16 = 4.4 GB driver allocation, no faster
# beyond 16); a batch holds at most this many samples (16 x 1.5 s), longer windows get proportionally fewer per batch
BATCH_SAMPLES = 16 * 24000
# One piece's memory grows with its length (attention over time; measured driver allocation 10 s 2.3 GB, 30 s 5.5 GB,
# 60 s 8.0 GB, 120 s 11.8 GB) and the model cards give 60 s as the maximum input: longer pieces are refused (use
# window / hop, or segments).
MAX_PIECE_S = 60.0
B6_STAGES = [((1, 1), 3, 3, [(3, 3)], 64), ((2, 1), 4, 2, [(3, 3)], 64), ((1, 2), 5, 2, [(3, 3)], 48),
             ((2, 1), 5, 1, [(3, 3)], 48), ((1, 2), 4, 0.75, [(3, 3)], 32), ((2, 1), 3, 0.5, [(3, 3)], 24)]


def load_plus(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    sd = {k[len("encoder.model."):]: v for k, v in sd.items() if k.startswith("encoder.model.")}
    head = sd["backbone.head.weight"]
    m = ReDimNet2Wrap(C=64, F=72, out_channels=int(head.shape[0]), return_2d_output=head.ndim == 4, causal="none",
                      feat_type="tf", block_1d_type="conv+att", stages_setup=B6_STAGES,
                      spec_params=dict(do_spec_aug=False, norm_signal=False, do_preemph=True))
    m.load_state_dict(sd, strict=True)
    return m


def load_release(path):
    p = torch.load(path, map_location="cpu", weights_only=True)
    m = ReDimNet2Wrap(**p["model_config"])
    m.load_state_dict(p["state_dict"], strict=True)
    return m


class SpeakerEmbedder:
    def __init__(self, path, kind, device="mps"):
        self.device = torch.device(device)
        self.model = (load_plus if kind == "plus" else load_release)(Path(path)).eval().to(self.device)
        self.dim = self.model.embed_dim
        # shortest input the backbone accepts (its time stride must fit once): found by probing at load
        self.min_samples = self._probe_min()

    @torch.no_grad()
    def _forward(self, batch):
        e = self.model(torch.from_numpy(batch).to(self.device)).float()
        return F.normalize(e, dim=1).cpu().numpy(), torch.linalg.vector_norm(e, dim=1).cpu().numpy()

    def _probe_min(self):
        n = 400
        while n < SR * 2:
            try:
                self._forward(np.zeros((1, n), dtype=np.float32) + 1e-3)
                return n
            except Exception:
                n += 160
        return n

    def embed(self, pieces, batch_size=16):
        """pieces: list of 1-D float32 arrays -> (unit embeddings [n, dim], raw norms [n]); equal lengths are batched."""
        n = len(pieces)
        emb = np.zeros((n, self.dim), dtype=np.float32)
        norm = np.zeros(n, dtype=np.float32)
        by_len = {}
        for i, p in enumerate(pieces):
            by_len.setdefault(len(p), []).append(i)
        # longest first: the MPS allocator reuses the larger freed buffers for the shorter shapes that follow
        for length, idx in sorted(by_len.items(), key=lambda kv: -kv[0]):
            if length > MAX_PIECE_S * SR + 0.5:
                raise ValueError(f"a piece of {length / SR:.1f} s is longer than {MAX_PIECE_S:.0f} s (model limit; memory "
                                 "grows with the length): cut it with window / hop or segments")
            if length < self.min_samples:
                raise ValueError(f"a piece of {length / SR:.3f} s is shorter than the model's minimum "
                                 f"{self.min_samples / SR:.3f} s")
            step = max(1, min(int(batch_size), BATCH_SAMPLES // length))
            for s in range(0, len(idx), step):
                part = idx[s:s + step]
                e, nn = self._forward(np.stack([pieces[i] for i in part]))
                emb[part], norm[part] = e, nn
        return emb, norm

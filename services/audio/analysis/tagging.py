"""CED-Base audio tagging (mispeech/ced-base, AudioSet 527 classes) with the model repo's own code (transformers
remote code from the local model folder: feature_extraction_ced.py, modeling_ced.py).

Per piece: CedFeatureExtractor (torchaudio mel 64 bands, 512 / 160, AmplitudeToDB top_db 120) -> CedModel (inputs
longer than 1012 frames = 10.1 s are split into 10.1 s chunks, the last zero-padded, and the patch tokens of all
chunks are averaged, as upstream) -> sigmoid probabilities [527].
Pieces longer than CHUNKS_PER_PASS x 10.1 s run their chunks in groups and average the token sums (the same mean the
model takes over all chunks at once; the chunks never attend to each other), so memory stays bounded at any length.
The feature extractor runs on each piece alone: torchaudio's top_db floor is taken over the whole batch tensor, so
extracting several pieces together would change their features. Only the transformer runs batched (equal lengths).
"""
from pathlib import Path

import numpy as np
import torch

SR = 16000
CHUNKS_PER_PASS = 8


class Tagger:
    def __init__(self, path, device="mps"):
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        path = str(Path(path))
        self.fe = AutoFeatureExtractor.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        self.model = AutoModelForAudioClassification.from_pretrained(path, trust_remote_code=True,
                                                                     local_files_only=True).eval()
        self.device = torch.device(device)
        self.model.to(self.device)
        cfg = self.model.config
        self.labels = [cfg.id2label[i] for i in range(cfg.outputdim)]
        self.min_samples = 16 * 160   # one 16-frame patch

    @torch.no_grad()
    def tag(self, pieces, batch_size=32):
        n = len(pieces)
        out = np.zeros((n, len(self.labels)), dtype=np.float32)
        by_len = {}
        for i, p in enumerate(pieces):
            if len(p) < self.min_samples:
                raise ValueError(f"a piece of {len(p) / SR:.3f} s is shorter than one CED patch (0.16 s)")
            by_len.setdefault(len(p), []).append(i)
        long = [i for i, p in enumerate(pieces) if self._chunks(len(p)) > CHUNKS_PER_PASS]
        for i in long:
            out[i] = self._tag_long(pieces[i])
        for _, idx in by_len.items():
            idx = [i for i in idx if i not in long]
            for s in range(0, len(idx), max(1, int(batch_size))):
                part = idx[s:s + batch_size]
                feats = torch.cat([self.fe(pieces[i], sampling_rate=SR, return_tensors="pt")["input_values"]
                                   for i in part], dim=0)
                out[part] = self.model(feats.to(self.device)).logits.float().cpu().numpy()
        return out

    def _chunks(self, n):
        frames = n // 160 + 1   # centered STFT, hop 160
        return -(-frames // self.model.encoder.maximal_allowed_length)

    @torch.no_grad()
    def _tag_long(self, piece):
        enc, L = self.model.encoder, self.model.encoder.maximal_allowed_length
        x = self.fe(piece, sampling_rate=SR, return_tensors="pt")["input_values"].to(self.device)
        x = torch.unsqueeze(x, 1).permute(0, 2, 1, 3)
        x = enc.init_bn(x).permute(0, 2, 1, 3)          # [1, 1, mels, T], as CedModel.forward
        splits = list(x.split(L, -1))
        if splits[-1].shape[-1] < L and self.model.config.pad_last:   # ced-base: pad_last = True
            pad = torch.zeros(*x.shape[:-1], L, device=x.device)
            pad[..., :splits[-1].shape[-1]] = splits[-1]
            splits[-1] = pad
        else:   # upstream drops the last chunk here, also when it is exactly full: kept identical on purpose
            splits = splits[:-1]
        total, count = None, 0
        for g in range(0, len(splits), CHUNKS_PER_PASS):
            h = enc.forward_features(torch.cat(splits[g:g + CHUNKS_PER_PASS], dim=0))   # [k, tokens, D]
            s = h.sum(dim=(0, 1))
            total = s if total is None else total + s
            count += h.shape[0] * h.shape[1]
        return self.model.outputlayer((total / count)[None]).sigmoid()[0].float().cpu().numpy()

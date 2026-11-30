"""Audio quality / aesthetics scores.

Audiobox Aesthetics (facebook/audiobox-aesthetics, package audiobox_aesthetics 0.0.4): WavLM-based predictor of four
axes on a 1-10 scale -- CE content enjoyment, CU content usefulness, PC production complexity, PQ production quality.
Same steps as audiobox_aesthetics.infer.AesPredictor.forward: 16 kHz mono, 10 s windows every 10 s (the last one
zero-padded and masked), per-window predictions de-normalized with the checkpoint's target_transform, piece score =
window predictions averaged with weight = real length / 10 s. Windows of all pieces run in batches (each window is
computed on its own: masked padding, no cross-window attention); per-window scores are returned as well.
"""
from pathlib import Path

import numpy as np
import torch

SR = 16000
# Audiobox: windows (10 s each) per batch at most; memory grows with the batch (measured in reports/audio-analysis.md),
# a larger batch_size is reduced to this
MAX_BATCH = 16


class Aesthetics:
    def __init__(self, path, device="mps"):
        from audiobox_aesthetics.infer import AXES_NAME, Normalize
        from audiobox_aesthetics.model.aes import AesMultiOutput
        self.device = torch.device(device)
        self.model = AesMultiOutput.from_pretrained(str(Path(path))).eval().to(self.device)
        self.axes = list(AXES_NAME)
        self.tt = {a: Normalize(mean=self.model.target_transform[a]["mean"], std=self.model.target_transform[a]["std"])
                   for a in self.axes}

    @torch.inference_mode()
    def score(self, pieces, batch_size=16):
        from audiobox_aesthetics.infer import make_inference_batch
        wavs, masks, weights, owner = [], [], [], []
        for i, p in enumerate(pieces):
            w, m, wt, _ = make_inference_batch([torch.from_numpy(np.asarray(p, dtype=np.float32))[None]], 10, 10,
                                               sample_rate=SR)
            wavs += w
            masks += m
            weights += wt
            owner += [i] * len(w)
        preds = {a: [] for a in self.axes}
        bs = max(1, min(int(batch_size), MAX_BATCH))
        for s in range(0, len(wavs), bs):
            out = self.model({"wav": torch.stack(wavs[s:s + bs]).to(self.device),
                              "mask": torch.stack(masks[s:s + bs]).to(self.device)})
            for a in self.axes:
                preds[a].append(self.tt[a].inverse(out[a]).float().cpu())
        preds = {a: torch.cat(v).numpy().reshape(-1) for a, v in preds.items()}
        weights, owner = np.array(weights, dtype=np.float64), np.array(owner)
        res = []
        for i in range(len(pieces)):
            sel = owner == i
            w = weights[sel]
            res.append({"scores": {a: float((preds[a][sel] * w).sum() / w.sum()) for a in self.axes},
                        "windows": {a: preds[a][sel] for a in self.axes}})
        return res


class UTMOS:
    """UTMOSv2 (sarulab-speech/UTMOSv2, fusion_stage3, fold 0 = utmosv2.create_model's default checkpoint): predicted
    naturalness MOS (1-5). utmosv2's predict() as is: silent sections removed, a random crop (numpy RNG) per
    repetition, data-domain embedding `domain` (default "sarulab"). The RNG is seeded per piece (`seed`) so the same
    request gives the same score; num_repetitions > 1 averages that many crops (upstream option)."""

    def __init__(self, path, ssl_path, device="mps"):
        import importlib
        from types import SimpleNamespace
        from utmosv2._core.model import UTMOSv2Model
        from utmosv2._settings import configure_execution
        _cfg = importlib.import_module("utmosv2.config.fusion_stage3")
        cfg = SimpleNamespace(**{k: v for k, v in _cfg.__dict__.items() if not k.startswith("__")})
        configure_execution(cfg)
        # While the model is built: the SSL encoder is loaded by Hub name (facebook/wav2vec2-base, which also selects
        # its output shape) -> the local copy; the EfficientNetV2 spectrogram backbones are created with timm's ImageNet
        # weights (pretrained=True) that the UTMOSv2 checkpoint overwrites anyway -> created empty. No Hub access.
        import types
        import timm
        import utmosv2.model.multi_spec as ms_mod
        import utmosv2.model.ssl as ssl_mod
        saved_timm = ms_mod.timm
        ms_mod.timm = types.SimpleNamespace(layers=timm.layers,
                                            create_model=lambda *a, **k: timm.create_model(*a, **{**k, "pretrained": False}))
        name, local = cfg.model.ssl.name, str(Path(ssl_path))
        saved = ssl_mod.AutoFeatureExtractor, ssl_mod.AutoModel

        class _Local:
            def __init__(self, cls):
                self.cls = cls

            def from_pretrained(self, n, *a, **k):
                return self.cls.from_pretrained(local if n == name else n, *a, local_files_only=True, **k)
        ssl_mod.AutoFeatureExtractor, ssl_mod.AutoModel = _Local(saved[0]), _Local(saved[1])
        try:
            self.model = UTMOSv2Model(cfg)
        finally:
            ssl_mod.AutoFeatureExtractor, ssl_mod.AutoModel = saved
            ms_mod.timm = saved_timm
        sd = torch.load(Path(path) / "fold0_s42_best_model.pth", map_location="cpu", weights_only=True)
        self.model.load_state_dict(sd)   # UTMOSv2Model forwards it to its inner model (strict)
        self.device = torch.device(device)

    def score(self, pieces, seed=0, num_repetitions=1, domain="sarulab", remove_silent_section=True):
        out = []
        for p in pieces:
            np.random.seed(seed)
            torch.manual_seed(seed)
            out.append(float(self.model.predict(data=np.asarray(p, dtype=np.float32), sr=SR, device=self.device,
                                                num_repetitions=num_repetitions, predict_dataset=domain,
                                                remove_silent_section=remove_silent_section, verbose=False)[0]))
        return out

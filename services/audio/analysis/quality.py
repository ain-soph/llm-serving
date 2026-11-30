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
# SQUIM: longest piece scored in one pass; longer pieces are split into equal chunks (memory, see Squim)
SQUIM_CHUNK_SECONDS = 30.0
# SQUIM (CPU, see server.CPU_ONLY): audio seconds per batch at most. Memory grows with the square of the chunk and with
# the batch: CPU RSS 10 s 2.3 GB, 30 s 6.2 GB, 2 x 30 s 13.4 GB (MPS wired: 60 s +4.9 GiB, 4 x 30 s +9.8 GiB)
SQUIM_BATCH_SECONDS = 30.0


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


class Squim:
    """TorchAudio-Squim (torchaudio 2.11 pipelines SQUIM_SUBJECTIVE + SQUIM_OBJECTIVE, the published checkpoints
    squim_subjective_bvcc_daps.pth / squim_objective_dns2020.pth): per piece MOS (1-5, subjective model, scored
    against a non-matching clean reference: NMR) and the reference-free estimates STOI (0-1), PESQ (wide-band, 1-4.5)
    and SI-SDR (dB) of the objective model. Same calls as the torchaudio tutorial: model(waveform[1, T]) and
    model(waveform[1, T], reference[1, T_ref]); the subjective model tiles / cuts the reference to the piece length.
    Default NMR = the tutorial's clean LibriSpeech utterance (1688-142285-0007.wav, 7.1 s, CC BY 4.0); a request can
    give its own. Neither model masks padding, so only pieces of exactly the same length run together in a batch.
    Both models attend over the whole piece (memory grows with the square of its length: a 12 min piece needed
    > 30 GB), so a piece longer than chunk_seconds is cut into equal chunks of at most that length, each chunk is
    scored on its own and the piece score is the chunk scores averaged with weight = chunk length (per-chunk scores
    are returned too); chunk_seconds = 0 scores whole pieces."""

    def __init__(self, path, device="mps"):
        from torchaudio.models import squim_objective_base, squim_subjective_base
        import soundfile as sf
        self.device = torch.device(device)
        path = Path(path)
        self.subjective = squim_subjective_base()
        self.subjective.load_state_dict(torch.load(path / "squim_subjective_bvcc_daps.pth", map_location="cpu",
                                                   weights_only=True))
        self.objective = squim_objective_base()
        self.objective.load_state_dict(torch.load(path / "squim_objective_dns2020.pth", map_location="cpu",
                                                  weights_only=True))
        self.subjective.eval().to(self.device)
        self.objective.eval().to(self.device)
        nmr, sr = sf.read(path / "1688-142285-0007.wav", dtype="float32", always_2d=True)
        if sr != SR:
            raise ValueError(f"default NMR must be 16 kHz, got {sr}")
        self.nmr = nmr.mean(axis=1)

    AXES = ("MOS", "STOI", "PESQ", "SI_SDR")

    @torch.inference_mode()
    def score(self, pieces, reference=None, batch_size=16, chunk_seconds=SQUIM_CHUNK_SECONDS):
        ref = torch.from_numpy(np.asarray(self.nmr if reference is None else reference, dtype=np.float32))[None]
        bs = max(1, min(int(batch_size), MAX_BATCH))
        cmax = int(round(chunk_seconds * SR)) if chunk_seconds > 0 else 0
        chunks = []                     # (piece, start sample, length)
        for i, p in enumerate(pieces):
            n = len(p)
            k = -(-n // cmax) if cmax and n > cmax else 1
            edges = [round(j * n / k) for j in range(k + 1)]
            chunks += [(i, edges[j], edges[j + 1] - edges[j]) for j in range(k)]
        groups = {}
        for c, (i, s0, n) in enumerate(chunks):
            groups.setdefault(n, []).append(c)
        out = [None] * len(chunks)
        for n, idx in groups.items():
            rows = max(1, min(bs, int(SQUIM_BATCH_SECONDS * SR // n)))
            for s in range(0, len(idx), rows):
                sel = idx[s:s + rows]
                x = torch.from_numpy(np.stack([np.asarray(pieces[chunks[c][0]][chunks[c][1]:chunks[c][1] + n],
                                                          dtype=np.float32) for c in sel])).to(self.device)
                stoi, pesq, si_sdr = (v.float().cpu().numpy() for v in self.objective(x))
                mos = self.subjective(x, ref.to(self.device).expand(len(sel), -1)).float().cpu().numpy()
                for k, c in enumerate(sel):
                    out[c] = (float(mos[k]), float(stoi[k]), float(pesq[k]), float(si_sdr[k]))
        res = []
        for i in range(len(pieces)):
            own = [(chunks[c], out[c]) for c in range(len(chunks)) if chunks[c][0] == i]
            w = np.array([ch[2] for ch, _ in own], dtype=np.float64)
            v = np.array([o for _, o in own], dtype=np.float64)
            r = {"scores": {a: float(x) for a, x in zip(self.AXES, (w @ v) / w.sum())}}
            if len(own) > 1:
                r["chunks"] = [{"start": round(ch[1] / SR, 3), "end": round((ch[1] + ch[2]) / SR, 3),
                                **{a: x for a, x in zip(self.AXES, o)}} for ch, o in own]
            res.append(r)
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

"""Speaker diarization with NVIDIA Nemotron 3 Diarization (nvidia/Nemotron-3-Diarization, 2026-09) on the official
transformers implementation (models/nemotron3_diarization, PyTorch).

Offline mode, as the model card's "Offline diarization" example: the processor computes 128-band log-mels for the
whole recording, the forward splits it into chunks of config.chunk_length encoder frames (80 ms each) with look-ahead
and the Arrival-Order Speaker Cache + FIFO queue (the card's 30.4 s "very high latency" configuration), so any length
runs with bounded attention. Output: sigmoid probability per 10 ms frame for up to 8 speakers (ordered by first
arrival; overlapping speech = several speakers above the threshold) and the processor's segments
(extract_speaker_dict, threshold 0.5 by default).
Long inputs: the processor computes the log-mel features of the whole recording in one STFT, ~4 GB of transient CPU
memory per hour of audio (kept by the allocator afterwards). Beyond FEAT_CHUNK frames the same features are computed
here in pieces: the extractor's own pre-emphasis and centre padding on the whole waveform, then its STFT / mel step
(_torch_extract_fbank_features, center=False) on overlapping slices; each frame sees exactly the samples of the
one-pass computation (eval: features identical, see reports/audio-analysis.md).
"""
from pathlib import Path

import numpy as np
import torch

SR = 16000
FEAT_CHUNK = 60000   # 10 ms frames per STFT pass (10 min)


class Diarizer:
    def __init__(self, path, device="mps"):
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor
        path = str(Path(path))
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForAudioFrameClassification.from_pretrained(path, local_files_only=True,
                                                                          dtype=torch.float32).eval()
        self.device = torch.device(device)
        self.model.to(self.device)
        self.speakers = self.model.config.head_config.num_speakers
        fe = self.processor.feature_extractor
        self.frame_shift = fe.hop_length / fe.sampling_rate

    def features(self, x):
        x = np.asarray(x, dtype=np.float32)
        fe = self.processor.feature_extractor
        hop, nfft = fe.hop_length, fe.n_fft
        n = len(x)
        if n <= FEAT_CHUNK * hop:
            return self.processor(x, sampling_rate=SR)
        from transformers import BatchFeature
        w = torch.from_numpy(x)
        y = torch.cat([w[:1], w[1:] - fe.preemphasis * w[:-1]])           # as the extractor (one waveform)
        y = torch.nn.functional.pad(y, (nfft // 2, nfft // 2))            # torch.stft(center=True), constant pad
        total, valid = n // hop + 1, (n + nfft // 2 * 2 - nfft) // hop
        feats = torch.empty((1, total, fe.feature_size), dtype=torch.float32)
        for a in range(0, total, FEAT_CHUNK):
            b = min(total, a + FEAT_CHUNK)
            feats[:, a:b] = fe._torch_extract_fbank_features(y[a * hop:(b - 1) * hop + nfft][None], "cpu", center=False)
        mask = (torch.arange(total) < valid)[None]
        feats *= mask.unsqueeze(-1)
        return BatchFeature(data={"input_features": feats, "attention_mask": mask})

    @torch.no_grad()
    def diarize(self, x, threshold=0.5):
        inputs = self.features(x).to(self.device, dtype=torch.float32)
        logits = self.model(**inputs).logits
        segs = self.processor.extract_speaker_dict(logits, inputs.get("attention_mask"), threshold=threshold)[0]
        mask = inputs.get("attention_mask")
        probs = logits.sigmoid()[0]
        if mask is not None:
            probs = probs[mask[0].bool()]
        probs = probs.float().cpu().numpy()
        active = [s for s in range(probs.shape[1]) if (probs[:, s] > threshold).any()]
        return {"segments": [{"speaker": s["Speaker"], "start": s["Start"], "end": s["End"]} for s in segs],
                "speakers": active, "probabilities": probs}

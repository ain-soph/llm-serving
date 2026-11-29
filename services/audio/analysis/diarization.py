"""Speaker diarization with NVIDIA Nemotron 3 Diarization (nvidia/Nemotron-3-Diarization, 2026-09) on the official
transformers implementation (models/nemotron3_diarization, PyTorch).

Offline mode, as the model card's "Offline diarization" example: the processor computes 128-band log-mels for the
whole recording, the forward splits it into chunks of config.chunk_length encoder frames (80 ms each) with look-ahead
and the Arrival-Order Speaker Cache + FIFO queue (the card's 30.4 s "very high latency" configuration), so any length
runs with bounded attention. Output: sigmoid probability per 10 ms frame for up to 8 speakers (ordered by first
arrival; overlapping speech = several speakers above the threshold) and the processor's segments
(extract_speaker_dict, threshold 0.5 by default).
"""
from pathlib import Path

import numpy as np
import torch

SR = 16000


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

    @torch.no_grad()
    def diarize(self, x, threshold=0.5):
        inputs = self.processor(np.asarray(x, dtype=np.float32), sampling_rate=SR).to(self.device,
                                                                                      dtype=torch.float32)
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

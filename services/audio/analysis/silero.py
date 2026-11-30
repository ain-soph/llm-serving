"""Silero VAD v6 (snakers4/silero-vad, PyPI silero-vad 6.3, MIT): the package's TorchScript model on the CPU.

Same computation as silero_vad.get_speech_timestamps: the 16 kHz waveform in 512-sample frames (32 ms; the last one
zero-padded), each frame with the previous 64 samples as context and the recurrent state carried over -> speech
probability per frame -> get_speech_timestamps_from_probs (the package's own post-processing, every parameter exposed).
Differences, none of which change a number:
  - the frames run through the model's own audio_forward loop (one TorchScript call per frame, like the per-chunk loop
    of get_speech_timestamps; probabilities are identical), one file after the other;
  - segment times are returned in seconds at sample precision (samples / 16000) instead of rounded to 0.1 s
    (get_speech_timestamps' return_seconds with time_resolution 1).
Importing silero_vad sets torch's intra-op threads to 1 for the whole process; the previous setting is restored, and
1 thread is used only while the model runs.
"""
import numpy as np
import torch

SR = 16000
FRAME = 512
# upstream get_speech_timestamps defaults (the API's defaults); neg_threshold None = max(threshold - 0.15, 0.01)
DEFAULTS = dict(threshold=0.5, neg_threshold=None, min_speech_duration_ms=250, max_speech_duration_s=float("inf"),
                min_silence_duration_ms=100, speech_pad_ms=30, min_silence_at_max_speech=98,
                use_max_poss_sil_at_max_speech=True)


class Silero:
    frame = {"frame_shift": FRAME / SR, "frame_length": (FRAME + 64) / SR}

    def __init__(self):
        threads = torch.get_num_threads()
        from silero_vad import load_silero_vad
        from silero_vad.utils_vad import get_speech_timestamps_from_probs
        torch.set_num_threads(threads)
        self.model = load_silero_vad()
        self.post = get_speech_timestamps_from_probs
        self.defaults = DEFAULTS
        import silero_vad
        self.version = getattr(silero_vad, "__version__", None)

    @torch.inference_mode()
    def probabilities(self, audios):
        """[waveforms] -> [per-file float32 array of speech probabilities, one per 512-sample frame]. One file at a
        time: the model steps frame by frame, and a batch padded to its longest file costs more than it saves."""
        out = []
        threads = torch.get_num_threads()
        torch.set_num_threads(1)   # per-frame calls of a tiny model: 1 thread is 4.7x faster than 8 (12 min: 1.4 s vs 6.6 s)
        try:
            for a in audios:
                out.append(self._one(a))
        finally:
            torch.set_num_threads(threads)
        return out

    def _one(self, a):
        n = int(np.ceil(len(a) / FRAME))
        x = torch.zeros((1, n * FRAME), dtype=torch.float32)
        x[0, :len(a)] = torch.from_numpy(np.asarray(a, dtype=np.float32))
        return self.model.audio_forward(x, SR).numpy()[0, :n].astype(np.float32)

    def detect_many(self, audios, p):
        out = []
        for a, probs in zip(audios, self.probabilities(audios)):
            segs = self.post(probs.tolist(), sampling_rate=SR, threshold=p["threshold"],
                             min_speech_duration_ms=p["min_speech_duration_ms"],
                             max_speech_duration_s=p["max_speech_duration_s"],
                             min_silence_duration_ms=p["min_silence_duration_ms"], speech_pad_ms=p["speech_pad_ms"],
                             return_seconds=False, neg_threshold=p["neg_threshold"],
                             min_silence_at_max_speech=p["min_silence_at_max_speech"],
                             use_max_poss_sil_at_max_speech=p["use_max_poss_sil_at_max_speech"],
                             audio_length_samples=len(a))
            ratio = round(float(np.count_nonzero(probs >= p["threshold"])) / len(probs), 3) if len(probs) else 0
            out.append({"duration": round(len(a) / SR, 3), "frames": int(len(probs)),
                        "segments": [[round(s["start"] / SR, 6), round(s["end"] / SR, 6)] for s in segs],
                        "ratio": ratio, "probabilities": probs})
        return out

"""Training-side input gain for the fine-tune data prep (chosen by the codec round-trip test T2).

  g0      unchanged (sources whose decoded peaks exceed 1.0 clip in the codec)
  gm6     global -6 dB
  lufs23  per clip to -23 LUFS integrated, capped so the true peak (4x oversampled) stays <= -1 dBTP
The gain is computed and applied on the decoded 48 kHz float signal, before resampling.
"""
import numpy as np
import soxr

GAINS = ("g0", "gm6", "lufs23")


def true_peak_db(x: np.ndarray, sr: int = 48000) -> float:
    up = soxr.resample(x, sr, sr * 4, quality="VHQ")
    return float(20 * np.log10(np.abs(up).max() + 1e-12))


def gain_db(x: np.ndarray, kind: str, sr: int = 48000) -> float:
    if kind == "g0":
        return 0.0
    if kind == "gm6":
        return -6.0
    if kind != "lufs23":
        raise ValueError(f"unknown gain {kind!r}; one of {GAINS}")
    import pyloudnorm
    g = -23.0 - pyloudnorm.Meter(sr).integrated_loudness(x)
    return min(g, -1.0 - true_peak_db(x, sr))


def apply_gain(x: np.ndarray, kind: str, sr: int = 48000):
    g = gain_db(x, kind, sr)
    return x * 10 ** (g / 20), g

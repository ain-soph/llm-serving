"""FireRedVAD (speech) and FireRedAED (speech / singing / music) frame detectors on the official fireredvad package.

Same computation as fireredvad's FireRedVad.detect / FireRedAed.detect (PyPI 0.0.2 = git c30ec49):
  Kaldi fbank (80 bins, 25 ms / 10 ms, dither 0, snip_edges) on int16-scaled samples -> CMVN (cmvn.ark) -> DFSMN in
  chunks of chunk_max_frame frames (default 30000 = 300 s, each chunk independent, as upstream) -> sigmoid per frame
  -> VadPostprocessor (smoothing, threshold, state machine, min/max lengths) per event.
Differences, none of which change a number:
  - the waveform goes into kaldi-native-fbank in 60 s blocks (OnlineFbank is streaming; one call with the whole file
    would build a Python list of every sample: 11 GB for 6 h of audio);
  - weights load with torch.load(weights_only=True) (only argparse.Namespace allowed) instead of a full unpickle;
  - float input is scaled by 32768 without rounding to int16 (16-bit sources give the same values as upstream's
    soundfile int16 read; higher-resolution sources keep their extra bits).
"""
import argparse
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import torch
from fireredvad.core.audio_feat import CMVN
from fireredvad.core.constants import FRAME_LENGTH_S, FRAME_SHIFT_S
from fireredvad.core.detect_model import DetectModel
from fireredvad.core.vad_postprocessor import VadPostprocessor

SR = 16000
BLOCK = SR * 60
EVENTS = {"vad": ("speech",), "aed": ("speech", "singing", "music")}
# upstream FireRedVadConfig / FireRedAedConfig defaults (the API's defaults)
VAD_DEFAULTS = dict(smooth_window_size=5, speech_threshold=0.4, min_speech_frame=20, max_speech_frame=2000,
                    min_silence_frame=20, merge_silence_frame=0, extend_speech_frame=0, chunk_max_frame=30000)
AED_DEFAULTS = dict(smooth_window_size=5, speech_threshold=0.4, singing_threshold=0.5, music_threshold=0.5,
                    min_event_frame=20, max_event_frame=2000, min_silence_frame=20, merge_silence_frame=0,
                    extend_speech_frame=0, chunk_max_frame=30000)


class FireRed:
    def __init__(self, model_dir, kind, device="cpu"):
        model_dir = Path(model_dir)
        self.kind, self.events, self.device = kind, EVENTS[kind], torch.device(device)
        with torch.serialization.safe_globals([argparse.Namespace]):
            pkg = torch.load(model_dir / "model.pth.tar", map_location="cpu", weights_only=True)
        self.model = DetectModel(pkg["args"])
        self.model.load_state_dict(pkg["model_state_dict"], strict=True)
        self.model.eval().to(self.device)
        if self.model.out.out_features != len(self.events):
            raise ValueError(f"{model_dir}: {self.model.out.out_features} outputs, expected {len(self.events)}")
        self.cmvn = CMVN(str(model_dir / "cmvn.ark"))
        o = knf.FbankOptions()   # as fireredvad.core.audio_feat.KaldifeatFbank
        o.frame_opts.samp_freq = SR
        o.frame_opts.frame_length_ms = 25
        o.frame_opts.frame_shift_ms = 10
        o.frame_opts.dither = 0
        o.frame_opts.snip_edges = True
        o.mel_opts.num_bins = 80
        o.mel_opts.debug_mel = False
        self.opts = o
        self.defaults = VAD_DEFAULTS if kind == "vad" else AED_DEFAULTS

    def features(self, x):
        """float32 samples in [-1, 1] at 16 kHz -> CMVN-normalized fbank [T, 80] float32 (torch)."""
        fb = knf.OnlineFbank(self.opts)
        x = np.asarray(x, dtype=np.float32) * np.float32(32768)
        rows, done = [], 0
        for i in range(0, len(x), BLOCK):
            fb.accept_waveform(SR, x[i:i + BLOCK].tolist())
            ready = fb.num_frames_ready
            rows.extend(fb.get_frame(j) for j in range(done, ready))
            done = ready
        fb.input_finished()
        rows.extend(fb.get_frame(j) for j in range(done, fb.num_frames_ready))
        if not rows:
            return torch.zeros((0, 80))
        return torch.from_numpy(self.cmvn(np.vstack(rows))).float()

    @torch.no_grad()
    def probabilities(self, feats, chunk_max_frame):
        """[T, 80] -> [T, n_events] sigmoid outputs, in independent chunks of chunk_max_frame frames (as upstream)."""
        if feats.shape[0] == 0:
            return np.zeros((0, len(self.events)), dtype=np.float32)
        out = []
        for chunk in feats.split(chunk_max_frame, dim=0):
            p, _ = self.model.forward(chunk.unsqueeze(0).to(self.device))
            out.append(p[0].float().cpu())
        return torch.cat(out, dim=0).numpy()

    def detect(self, x, params):
        """One waveform -> {"duration", "frames", "events": {name: {"segments", "ratio", "probabilities"}}}."""
        p = dict(self.defaults, **params)
        dur = len(x) / SR
        probs = self.probabilities(self.features(x), int(p["chunk_max_frame"]))
        if self.kind == "vad":
            minf, maxf, thr = p["min_speech_frame"], p["max_speech_frame"], {"speech": p["speech_threshold"]}
        else:
            minf, maxf = p["min_event_frame"], p["max_event_frame"]
            thr = {e: p[f"{e}_threshold"] for e in self.events}
        events = {}
        for i, name in enumerate(self.events):
            post = VadPostprocessor(p["smooth_window_size"], thr[name], minf, maxf, p["min_silence_frame"],
                                    p["merge_silence_frame"], p["extend_speech_frame"])
            col = probs[:, i]
            lst = col.tolist()
            segs = post.decision_to_segment(post.process(lst), dur)
            ratio = round(float(np.count_nonzero(col >= thr[name])) / len(lst), 3) if lst else 0
            events[name] = {"segments": [list(s) for s in segs], "ratio": ratio, "probabilities": col}
        return {"duration": round(dur, 3), "frames": int(probs.shape[0]), "events": events}


FRAME = {"frame_shift": FRAME_SHIFT_S, "frame_length": FRAME_LENGTH_S}

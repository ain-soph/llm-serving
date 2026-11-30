"""Qwen3-ForcedAligner-0.6B on mlx-audio's qwen3_forced_aligner modules (same weights as the qwen3-asr-1.7b entry:
~/models/qwen3-forcedaligner-0.6b-q8, every linear layer and the embedding in 8-bit weights, float16 activations).

Same steps as the official qwen_asr.Qwen3ForcedAligner.align (and mlx-audio's ForcedAlignerModel.generate):
  text -> units (CJK characters / space-separated words, punctuation dropped; nagisa for Japanese, soynlp for
  Korean) -> prompt "<|audio_start|><|audio_pad|>*N<|audio_end|>unit<timestamp><timestamp>unit..." -> one forward
  pass -> argmax over 5000 classes of 80 ms at every <timestamp> position -> monotonic fix (longest non-decreasing
  run kept, the rest interpolated) -> start / end per unit.
Extras returned beside the official result (no extra model calls): the raw argmax before the fix and the softmax
probability of the chosen class at every boundary.
The model represents times up to 5000 x 80 ms = 400 s; it was trained on up to 300 s (model card).
"""
from pathlib import Path

import mlx.core as mx
import numpy as np

SR = 16000
LANGS = {"zh": "Chinese", "cmn": "Chinese", "mandarin": "Chinese", "yue": "Cantonese", "en": "English", "de": "German",
         "es": "Spanish", "fr": "French", "it": "Italian", "pt": "Portuguese", "ru": "Russian", "ko": "Korean",
         "ja": "Japanese"}


class Aligner:
    def __init__(self, path, dtype="float16"):
        from mlx_audio.stt.utils import load_model
        outer = load_model(Path(path))
        self.m = getattr(outer, "_model", outer)
        if dtype != "float16":   # activations (and every float parameter) in this dtype; 8-bit weights stay 8-bit
            self.m.set_dtype(getattr(mx, dtype))
            mx.eval(self.m.parameters())
        cfg = self.m.config
        self.ts_id, self.audio_id = cfg.timestamp_token_id, cfg.audio_token_id
        self.step_ms = cfg.timestamp_segment_time
        self.classes = getattr(cfg, "classify_num", None) or self.m.lm_head.weight.shape[0]
        self.max_seconds = self.classes * self.step_ms / 1000.0
        self.languages = list(getattr(cfg, "support_languages", None) or
                              ["Chinese", "Cantonese", "English", "German", "Spanish", "French", "Italian",
                               "Portuguese", "Russian", "Korean", "Japanese"])
        self._ids_ok = False

    def language(self, lang):
        """ISO code or name -> the model's language name; None/'auto' -> 'Chinese' (units are then CJK characters and
        space-separated words, the same rule every language except Japanese / Korean uses)."""
        if not lang or str(lang).lower() == "auto":
            return "Chinese"
        low = str(lang).strip().lower()
        for name in self.languages:
            if low == name.lower():
                return name
        if low in LANGS:
            return LANGS[low]
        raise ValueError(f"language {lang!r} is not supported by the aligner ({', '.join(self.languages)})")

    def _prompt_ids(self, text_in, n_audio):
        tok = self.m._tokenizer
        one = np.array(tok.encode(text_in, add_special_tokens=False))
        pos = int(np.flatnonzero(one == self.audio_id)[0])
        ids = np.concatenate([one[:pos], np.full(n_audio, self.audio_id, dtype=one.dtype), one[pos + 1:]])
        if not self._ids_ok:   # once: the expanded ids equal the tokenizer's own expansion (as mlx-audio builds them)
            full = np.array(tok.encode(text_in.replace("<|audio_pad|>", "<|audio_pad|>" * n_audio),
                                       add_special_tokens=False))
            if not np.array_equal(full, ids):
                raise RuntimeError("expanded prompt ids differ from the tokenizer's")
            self._ids_ok = True
        return ids

    def align_one(self, audio, text, language):
        m = self.m
        if len(audio) / SR > self.max_seconds:
            raise ValueError(f"{len(audio) / SR:.1f} s of audio: the aligner's timestamps end at {self.max_seconds:.0f} s "
                             f"({self.classes} classes x {self.step_ms} ms); align shorter segments")
        words, text_in = m.aligner_processor.encode_timestamp(text, language)
        if not words:
            return {"units": [], "raw": [], "confidence": []}
        feats, fmask, n_audio = m._preprocess_audio(np.asarray(audio, dtype=np.float32))
        ids = self._prompt_ids(text_in, n_audio)
        emb = m.model.embed_tokens(mx.array(ids[None]))
        af = m.get_audio_features(feats, fmask).astype(emb.dtype)
        pos = np.flatnonzero(ids == self.audio_id)
        n = min(len(pos), af.shape[0])
        index = np.arange(len(ids), dtype=np.int32)
        index[pos[:n]] = len(ids) + np.arange(n, dtype=np.int32)
        x = mx.take(mx.concatenate([emb[0], af[:n]], axis=0), mx.array(index), axis=0)[None]
        h = m.model(inputs_embeds=x, cache=None)[0]
        tpos = mx.array(np.flatnonzero(ids == self.ts_id).astype(np.int32))
        logits = m.lm_head(mx.take(h, tpos, axis=0)).astype(mx.float32)
        arg = mx.argmax(logits, axis=-1)
        prob = mx.softmax(logits, axis=-1)
        conf = mx.take_along_axis(prob, arg[:, None], axis=-1)[:, 0]
        mx.eval(arg, conf)
        raw_ms = np.array(arg).astype(np.int64) * self.step_ms
        items = m.aligner_processor.parse_timestamp(words, raw_ms)
        return {"units": [{"text": str(it["text"]), "start": round(it["start_time"] / 1000.0, 3),
                           "end": round(it["end_time"] / 1000.0, 3)} for it in items],
                "raw": (raw_ms / 1000.0).round(3).tolist(), "confidence": np.array(conf).astype(np.float32)}


class UltraAligner(Aligner):
    """17slever17/Qwen3-ForcedAligner-Ultra (Apache-2.0): the official aligner fine-tuned (LoRA merged, BF16 release),
    stored the same way as the base model (~/models/qwen3-forcedaligner-ultra-q8: 8-bit weights, float16
    activations, MLX), plus its optional Local Head (1.6 MB, PyTorch) that moves each boundary by -60..+60 ms at 10 ms
    resolution. Same steps as the model's own runtime (qwen_fa_ultra.LocalBoundaryAligner.align, loaded from the model
    directory, not reimplemented: features, head, context, overlap / duration repair):
      one forward pass -> timestamp logits with classes after the end of the audio masked -> argmax -> official
      fix_timestamp once ("coarse" units) -> per boundary: the hidden state of its timestamp slot + the word's mean +
      the neighbours' means (the lm_head input of that same pass) and 41 x 91 acoustic features around the coarse
      boundary -> head -> posterior-mean offset -> refined start / end, minimum 10 ms per word, no overlaps, inside
      the audio ("units").
    Audio follows qwen_asr's float_range_normalize (divided by the peak only when it exceeds 1, then clipped)."""

    def __init__(self, path, dtype="float16", head_device="cpu", head_batch_size=128):
        super().__init__(path, dtype)
        import sys
        import torch
        sys.path.insert(0, str(Path(path)))
        from qwen_fa_ultra import runtime as R
        from qwen_fa_ultra.features import extract_fixed_center_features
        from qwen_fa_ultra.head import decode_offsets, load_local_head
        self.R, self.torch = R, torch
        self.extract, self.decode = extract_fixed_center_features, decode_offsets
        self.head, self.normalizer, self.head_meta = load_local_head(Path(path) / "local_head", device="cpu")
        self.head.eval().to(head_device)
        self.head_device, self.head_batch_size = head_device, head_batch_size

    def align_one(self, audio, text, language, refine=True):
        torch, R, m = self.torch, self.R, self.m
        audio = np.asarray(audio, dtype=np.float32)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1.0:
            audio = audio / peak
        audio = np.clip(audio, -1.0, 1.0)
        if len(audio) / SR > self.max_seconds:
            raise ValueError(f"{len(audio) / SR:.1f} s of audio: the aligner's timestamps end at {self.max_seconds:.0f} s "
                             f"({self.classes} classes x {self.step_ms} ms); align shorter segments")
        words, text_in = m.aligner_processor.encode_timestamp(text, language)
        if not words:
            return {"units": [], "coarse": [], "raw": [], "confidence": [], "offsets": []}
        feats, fmask, n_audio = m._preprocess_audio(audio)
        ids = self._prompt_ids(text_in, n_audio)
        emb = m.model.embed_tokens(mx.array(ids[None]))
        af = m.get_audio_features(feats, fmask).astype(emb.dtype)
        pos = np.flatnonzero(ids == self.audio_id)
        n = min(len(pos), af.shape[0])
        index = np.arange(len(ids), dtype=np.int32)
        index[pos[:n]] = len(ids) + np.arange(n, dtype=np.int32)
        x = mx.take(mx.concatenate([emb[0], af[:n]], axis=0), mx.array(index), axis=0)[None]
        h = m.model(inputs_embeds=x, cache=None)[0]
        tpos_np = np.flatnonzero(ids == self.ts_id).astype(np.int32)
        if len(tpos_np) != 2 * len(words):
            raise RuntimeError(f"timestamp slot count {len(tpos_np)} != {2 * len(words)}")
        hts = mx.take(h, mx.array(tpos_np), axis=0)
        logits = m.lm_head(hts).astype(mx.float32)
        dur_ms = len(audio) * 1000.0 / SR
        valid = min(self.classes, int(np.floor(dur_ms / self.step_ms)) + 1)
        if valid < self.classes:   # R._mask_timestamp_logits: classes after the end of this audio
            logits = mx.concatenate([logits[:, :valid], mx.full((logits.shape[0], self.classes - valid),
                                                                np.finfo(np.float32).min, mx.float32)], axis=1)
        arg = mx.argmax(logits, axis=-1)
        conf = mx.take_along_axis(mx.softmax(logits, axis=-1), arg[:, None], axis=-1)[:, 0]
        hts32 = hts.astype(mx.float32)
        mx.eval(arg, conf, hts32)
        raw_ms = np.array(arg).astype(np.int64) * self.step_ms
        fixed = [int(v) for v in m.aligner_processor.fix_timestamp(raw_ms)]
        coarse = [{"text": str(w), "start": round(fixed[2 * i] / 1000.0, 3), "end": round(fixed[2 * i + 1] / 1000.0, 3)}
                  for i, w in enumerate(words)]
        out = {"coarse": coarse, "raw": (raw_ms / 1000.0).round(3).tolist(),
               "confidence": np.array(conf).astype(np.float32)}
        if not refine:
            out.update(units=coarse, offsets=[])
            return out
        hidden = torch.from_numpy(np.array(hts32))            # [2W, 1024]: rows = the timestamp slots in order
        ctx, cmask, endpoints = R._context_for_sample(hidden, torch.arange(hidden.shape[0]), words,
                                                      qwen_dim=int(self.head.config.qwen_dim))
        f = torch.from_numpy(self.extract(audio, fixed, batch_size=self.head_batch_size, normalizer=self.normalizer))
        dev = self.head_device
        with torch.inference_mode():
            o = self.head(f.to(dev), ctx.to(dev), cmask.to(dev), endpoints.to(dev))
            corr = self.decode(o["boundary_logits"]).float().cpu().numpy().astype(np.float64)
        # qwen_fa_ultra.runtime.LocalBoundaryAligner.align, per word (same order of repairs)
        mn = R.MIN_WORD_DURATION_MS
        intervals = []
        for i in range(len(words)):
            fs, fe = float(fixed[2 * i]), float(fixed[2 * i + 1])
            s, e = fs + float(corr[2 * i]), fe + float(corr[2 * i + 1])
            if not np.isfinite((s, e)).all():
                s, e = fs, fe
            elif e - s < mn:
                mid = (s + e) / 2.0
                if mid < mn / 2.0:
                    s, e = 0.0, mn
                else:
                    s, e = mid - mn / 2.0, mid + mn / 2.0
            elif s < 0.0:
                e -= s
                s = 0.0
            if not np.isfinite((s, e)).all() or s < 0.0 or e < 0.0 or e - s < mn:
                s, e = 0.0, mn
            intervals.append([s, e])
        R._remove_neighbor_overlaps(intervals)
        R._bound_intervals_to_duration(intervals, dur_ms)
        out["units"] = [{"text": str(w), "start": round(a / 1000.0, 3), "end": round(b / 1000.0, 3)}
                        for w, (a, b) in zip(words, intervals)]
        out["offsets"] = corr.astype(np.float32)
        return out

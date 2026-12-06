#!/usr/bin/env python3
"""Qwen3-TTS 12Hz single-speaker SFT on Apple Silicon (PyTorch MPS). Port of the official finetuning/sft_12hz.py.

Same objective as upstream: talker CE on codebook 0 (+ EOS) + 0.3 x code-predictor CE on codebooks 1..15, speaker
embedding injected at position 6 and trained end-to-end in codec_embedding row 3000 of the saved custom_voice model.
Differences from upstream (each one a flag or a documented choice):
  - device mps / cpu, SDPA attention (no flash-attn on Metal), no accelerate;
  - --precision fp32-autocast (FP32 master weights + AdamW state, bf16 autocast forward, frozen bf16 text_embedding;
    default) or bf16 or fp32;
  - speaker row 3000 initialized from mean train x-vector (--spk-clips 0 = all), or --spk-embed-path / --spk-init-row
    when model.speaker_encoder is None, and trained end-to-end without forward/save overwrite;
  - length-bucketed batching, sequence padding to multiple of 32, exact token-weighted grad accumulation across uneven
    tail micro-batches, non-destructive LoRA adapter merge/unmerge on save, and decoupled weight decay;
  - atomic single-copy --resume and GPU_LOCK_DEADLINE_EPOCH_S slice deadline exits (0 = yield, 10 = complete);
    GPU_LOCK_YIELD_FILE is checked after every optimizer step (exists -> resume save + exit 0); --resume-inplace replaces
    the resume state without a second copy on disk (an INCOMPLETE marker guards the write);
    --resume-at-yield-only skips the epoch-boundary resume writes (only yield/deadline exits write it; I/O only);
  - memory options for small CUDA cards that keep the math (PC lane, L22): --grad-checkpointing (recompute layer
    activations), --micro-split K (each micro-batch is run as K smaller ones with the same token-weighted denominators),
    --optim-offload-mb N (AdamW state + an fp32 master copy of ~N MB of moments on the CPU; same AdamW update, run on the
    CPU in chunks and copied back), --ema-device cpu, --cuda-mem-fraction F; TF32 is always off on CUDA;
  - optional --ema-decay D: fp32 EMA shadow of the trainable params (no feedback into training), saved beside each
    saved epoch as checkpoint-epoch-N-ema (same format as the raw save) and kept in the resume state;
  - step/event log (accumulated loss, lr, grad norm, frames/s, MPS memory, resume/save/deadline events) to --log.

  train.py --init-model DIR --train-jsonl CODES.jsonl --out DIR [--val-jsonl CODES.jsonl] [--batch 4] [--accum 1]
           [--lr 2e-5] [--epochs 3] [--max-steps N] [--speaker-name NAME] [--save-every-epoch] [--save-final]
"""
import argparse
import contextlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
UPSTREAM = Path(os.environ.get("QWEN3_TTS_UPSTREAM", HERE.parents[1] / "upstream-qwen3-tts"))
sys.path.insert(0, str(UPSTREAM / "finetuning"))
from dataset import TTSDataset  # noqa: E402  (upstream collate_fn = the exact training layout)
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel  # noqa: E402
from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram  # noqa: E402
from transformers import AutoConfig  # noqa: E402

SPK_ROW = 3000
PAD_MULTIPLE = 32
EXIT_DEADLINE = 0
EXIT_COMPLETE = 10
LORA_TARGET_MODULES = (
    r"talker\.(model|code_predictor\.model)\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
)


def _now() -> float:
    return time.time()


def parse_save_epochs(spec: str) -> set[int]:
    """Parse comma-separated 1-based epoch numbers into a set."""
    if not spec or not spec.strip():
        return set()
    out: set[int] = set()
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            raise ValueError(f"Empty epoch entry in --save-epochs={spec!r}")
        ep = int(tok)
        if ep < 1:
            raise ValueError(f"--save-epochs entries must be >= 1 (1-based), got {ep}")
        out.add(ep)
    return out


def expand_nick_oversample(rows: list[dict], factor: int) -> list[dict]:
    """Repeat training rows with has_nick=True `factor` times per epoch. A row's own optional `repeat` field (int >= 1,
    per-row oversampling, instruct arm I2) sets its copies when larger: copies = max(nick factor or 1, repeat)."""
    if factor < 1:
        raise ValueError(f"--nick-oversample must be >= 1, got {factor}")
    out: list[dict] = []
    for row in rows:
        rep = row.get("repeat", 1)
        if isinstance(rep, bool) or not isinstance(rep, int) or rep < 1:
            raise ValueError(f"row field `repeat` must be an int >= 1, got {rep!r}")
        copies = max(factor if row.get("has_nick") else 1, rep)
        out.extend([row] * copies)
    return out


def row_loss_weight(item: dict) -> float:
    """Optional row field `loss_weight` (0 < w; default 1): the row's tokens count w times in the loss and in the
    token-count denominators (exact weighted token averaging, e.g. reduced-weight tier-B style rows in arm I2)."""
    w = item.get("loss_weight", 1.0)
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0:
        raise ValueError(f"row field `loss_weight` must be a finite number > 0, got {w!r}")
    return float(w)


def weighted_counts(batch: dict):
    """Token counts of a collated batch for the loss denominators: (n0, n1) as ints without `row_weight`, else the
    row-weighted sums as floats (CPU tensors only, no device sync)."""
    lab = batch["codec_0_labels"][:, 1:] != -100
    w = batch.get("row_weight")
    if w is None:
        return int(lab.sum()), int(batch["codec_mask"].sum())
    return (float((lab.sum(1).to(w.dtype) * w).sum()),
            float((batch["codec_mask"].sum(1).to(w.dtype) * w).sum()))


def _pad_seq_dim(tensor: torch.Tensor, pad: int, value) -> torch.Tensor:
    if pad <= 0:
        return tensor
    tail = tensor.new_full((tensor.shape[0], pad, *tensor.shape[2:]), value)
    return torch.cat([tensor, tail], dim=1)


INLINE_TAG = re.compile(r"\[[A-Za-z][A-Za-z0-9_ -]{0,31}\]")


def build_instruct_text(instruct: str) -> str:
    """The instruction prompt exactly as upstream inference builds it (Qwen3TTSModel._build_instruct_text)."""
    return f"<|im_start|>user\n{instruct}<|im_end|>\n"


INSTRUCT_KEYS = ("input_ids", "codec_ids", "attention_mask", "codec_0_labels", "text_embedding_mask",
                 "codec_embedding_mask", "codec_mask")


def prepend_instruct(out: dict, instruct_ids: list, lens: list[int]) -> dict:
    """Shift sample i right by lens[i] and put its instruction tokens in front, as upstream inference does
    (talker_input_embeds = [text_projection(text_embedding(instruct_ids))] + the usual prefill): text channel only
    (text mask on, codec embedding/codec mask off, no codec label), attention on. Right padding is kept (valid
    positions stay contiguous from 0), so causal_no_mask stays valid."""
    b = out["input_ids"].shape[0]
    valid = [int(x) for x in out["attention_mask"].sum(1)]          # right padded: valid = [0, v_i)
    new_t = max(v + n for v, n in zip(valid, lens))
    for k in INSTRUCT_KEYS:
        v = out[k]
        n = torch.full((b, new_t) + tuple(v.shape[2:]), -100 if k == "codec_0_labels" else 0, dtype=v.dtype)
        for i, n_ins in enumerate(lens):
            n[i, n_ins:n_ins + valid[i]] = v[i, :valid[i]]
        out[k] = n
    for i, (ids, n_ins) in enumerate(zip(instruct_ids, lens)):
        if n_ins:
            out["input_ids"][i, :n_ins, 0] = ids[0]
            out["text_embedding_mask"][i, :n_ins] = True
            out["attention_mask"][i, :n_ins] = 1
    return out


def pick_instruct(item: dict, epoch: int, idx: int, seed: int, dropout: float):
    """The instruction a row trains with in `epoch`. A row with `instruct_choices` (a description and its paraphrases)
    gets none with probability `dropout`, else one choice uniformly; deterministic in (seed, epoch, row index), so a
    resumed epoch sees the same picks and nick-oversampled copies draw independently. Other rows: their `instruct`."""
    choices = item.get("instruct_choices")
    if not choices:
        return item.get("instruct")
    if not isinstance(choices, list) or not all(isinstance(c, str) and c.strip() for c in choices):
        raise ValueError("row field `instruct_choices` must be a list of non-empty strings")
    rng = random.Random(f"instruct:{seed}:{epoch}:{idx}")
    if rng.random() < dropout:
        return None
    return choices[rng.randrange(len(choices))]


class CodesDataset(TTSDataset):
    """Upstream TTSDataset with fixed speaker row 3000 and sequence padding to a multiple of 32.

    Optional row field `instruct` (CustomVoice instruction, lead 14): its tokens are prepended as at inference
    (prepend_instruct); rows without it are laid out exactly as before. Optional `instruct_choices` (list): one is
    drawn per epoch (pick_instruct; call set_epoch), none with probability instruct_dropout."""

    def __init__(self, data_list, processor, config, lag_num=-1, pad_multiple=PAD_MULTIPLE, spk_row=SPK_ROW,
                 instruct_dropout: float = 0.0, instruct_seed: int = 0):
        super().__init__(data_list, processor, config, lag_num=lag_num)
        self.pad_multiple = int(pad_multiple)
        self.spk_row = int(spk_row)
        if not 0.0 <= instruct_dropout <= 1.0:
            raise ValueError(f"instruct_dropout must be in [0, 1], got {instruct_dropout}")
        self.instruct_dropout = float(instruct_dropout)
        self.instruct_seed = int(instruct_seed)
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def instruct_for(self, idx: int):
        return pick_instruct(self.data_list[idx], self.epoch, idx, self.instruct_seed, self.instruct_dropout)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        text_ids = self._tokenize_texts(self._build_assistant_text(item["text"]))
        return {
            "text_ids": text_ids[:, :-5],
            "audio_codes": torch.tensor(item["audio_codes"], dtype=torch.long),
            "ref_mel": torch.zeros(1, 1, 128),
            "instruct_ids": self._instruct_ids(self.instruct_for(idx)),
            "spk_row": int(item.get("spk_row", self.spk_row)),   # replay rows of a preset speaker (instruct arm I2)
            "loss_weight": row_loss_weight(item),
        }

    def _instruct_ids(self, instruct):
        if instruct is None:
            return None
        if not isinstance(instruct, str):
            raise ValueError("row field `instruct` must be a string")
        instruct = instruct.strip()        # serving strips `instructions` too (server.py)
        if not instruct:
            return None
        return self._tokenize_texts(build_instruct_text(instruct))

    def sample_lengths(self, strip_tags: bool = False) -> list[int]:
        """Exact collated sequence length (before padding to multiple) for each dataset row.

        strip_tags: measure the text with inline [tag]s removed (bucketing only), so a tagged ablation gets the same
        batches as the untagged run it is paired with. Per-epoch `instruct_choices` are NOT counted (bucketing only:
        the batches stay those of the same rows without instructions); a fixed `instruct` is."""
        text_len_cache: dict[str, int] = {}
        lengths: list[int] = []
        for item in self.data_list:
            text = INLINE_TAG.sub("", item["text"]) if strip_tags else item["text"]
            tlen = text_len_cache.get(text)
            if tlen is None:
                tids = self._tokenize_texts(self._build_assistant_text(text))
                tlen = int(tids.shape[1] - 5)
                text_len_cache[text] = tlen
            ins = None if item.get("instruct_choices") else self._instruct_ids(item.get("instruct"))
            lengths.append(tlen + len(item["audio_codes"]) + 8 + (0 if ins is None else int(ins.shape[1])))
        return lengths

    def collate_fn(self, batch):
        out = super().collate_fn(batch)
        ins = [b.get("instruct_ids") for b in batch]
        lens = [0 if x is None else int(x.shape[1]) for x in ins]
        if any(lens):
            out = prepend_instruct(out, ins, lens)
        rows, spk_pos = torch.arange(len(batch)), torch.tensor(lens, dtype=torch.long) + 6
        out["input_ids"][rows, spk_pos, 1] = torch.tensor([b["spk_row"] for b in batch], dtype=torch.long)
        out["codec_embedding_mask"][rows, spk_pos] = True
        lw = [b.get("loss_weight", 1.0) for b in batch]
        if any(x != 1.0 for x in lw):         # only weighted batches carry row_weight (unweighted path unchanged)
            out["row_weight"] = torch.tensor(lw, dtype=torch.float32)
        seq_len = int(out["input_ids"].shape[1])
        if self.pad_multiple > 1 and seq_len % self.pad_multiple != 0:
            pad = self.pad_multiple - (seq_len % self.pad_multiple)
            out["input_ids"] = _pad_seq_dim(out["input_ids"], pad, 0)
            out["codec_ids"] = _pad_seq_dim(out["codec_ids"], pad, 0)
            out["attention_mask"] = _pad_seq_dim(out["attention_mask"], pad, 0)
            out["codec_0_labels"] = _pad_seq_dim(out["codec_0_labels"], pad, -100)
            out["text_embedding_mask"] = _pad_seq_dim(out["text_embedding_mask"], pad, False)
            out["codec_embedding_mask"] = _pad_seq_dim(out["codec_embedding_mask"], pad, False)
            out["codec_mask"] = _pad_seq_dim(out["codec_mask"], pad, False)
        return out


class LengthBucketBatchSampler(torch.utils.data.Sampler):
    """Deterministic length-bucketed batch sampler with optional longest-first epoch-0 batch."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 0, longest_first: bool = False):
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.lengths = [int(x) for x in lengths]
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.longest_first = bool(longest_first)
        self._epoch = 0
        self._start_batch = 0

    @property
    def num_batches_per_epoch(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size) if self.lengths else 0

    def batches_for_epoch(self, epoch: int) -> list[list[int]]:
        if not self.lengths:
            return []
        rng = random.Random(f"{self.seed}:{epoch}")
        order = list(range(len(self.lengths)))
        # Descending order ensures batch 0 holds `batch_size` longest samples when longest_first is set.
        order.sort(key=lambda i: (self.lengths[i], rng.random()), reverse=True)
        batches = [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if self.longest_first and epoch == 0 and len(batches) > 1:
            first = batches[0]
            rest = batches[1:]
            rng.shuffle(rest)
            batches = [first] + rest
        else:
            rng.shuffle(batches)
        return batches

    def set_epoch(self, epoch: int, start_batch: int = 0):
        self._epoch = int(epoch)
        self._start_batch = max(0, int(start_batch))

    def __iter__(self):
        batches = self.batches_for_epoch(self._epoch)
        for batch in batches[self._start_batch:]:
            yield batch

    def __len__(self) -> int:
        return max(0, self.num_batches_per_epoch - self._start_batch)


def mels(wav: np.ndarray) -> torch.Tensor:
    return mel_spectrogram(
        torch.from_numpy(wav).unsqueeze(0),
        n_fft=1024,
        num_mels=128,
        sampling_rate=24000,
        hop_size=256,
        win_size=1024,
        fmin=0,
        fmax=12000,
    ).transpose(1, 2)


def mem_mb():
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return round(torch.cuda.max_memory_reserved() / 2**20), round(torch.cuda.memory_allocated() / 2**20)
    if torch.backends.mps.is_available():
        return round(torch.mps.driver_allocated_memory() / 2**20), round(torch.mps.current_allocated_memory() / 2**20)
    return None, None


def prepare_model_for_training(model, precision: str):
    """Freeze encoder/tokenizer components and keep frozen talker.model.text_embedding in bf16 under fp32-autocast."""
    spk_enc = getattr(model, "speaker_encoder", None)
    if spk_enc is not None:
        for p in spk_enc.parameters():
            p.requires_grad_(False)
    speech_tok = getattr(model, "speech_tokenizer", None)
    if speech_tok is not None and isinstance(speech_tok, torch.nn.Module):
        for p in speech_tok.parameters():
            p.requires_grad_(False)
    text_emb = model.talker.model.text_embedding
    for p in text_emb.parameters():
        p.requires_grad_(False)
    if precision == "fp32-autocast":
        text_emb.to(torch.bfloat16)


def load_speaker_vector(path: Path) -> torch.Tensor:
    """Load a 1-D speaker embedding vector from .npy, .safetensors, or .pt/.pth."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        vec = torch.from_numpy(np.load(path))
    elif suffix == ".safetensors":
        from safetensors.torch import load_file

        tensors = load_file(str(path))
        if len(tensors) != 1:
            raise ValueError(f"Expected 1 tensor in {path}, found {len(tensors)}")
        vec = next(iter(tensors.values()))
    else:
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            if len(obj) != 1:
                raise ValueError(f"Expected 1 tensor in {path}, found {len(obj)}")
            vec = next(iter(obj.values()))
        else:
            vec = obj
    if not isinstance(vec, torch.Tensor):
        raise ValueError(f"Speaker vector in {path} is not a tensor")
    if vec.ndim == 2 and vec.shape[0] == 1:
        vec = vec.squeeze(0)
    if vec.ndim != 1:
        raise ValueError(f"Expected 1-D speaker vector in {path}, got shape {tuple(vec.shape)}")
    return vec.detach().to(dtype=torch.float32)


def init_speaker_row(
    model,
    rows: list[dict],
    dev: torch.device,
    *,
    spk_clips: int = 0,
    seed: int = 0,
    spk_embed_path: Path | None = None,
    spk_init_row: int | None = None,
) -> torch.Tensor:
    """Initialize talker.model.codec_embedding.weight[3000] from speaker_encoder, --spk-embed-path, or --spk-init-row."""
    if spk_embed_path is not None and spk_init_row is not None:
        raise ValueError("Specify at most one of --spk-embed-path and --spk-init-row")

    emb = model.talker.model.codec_embedding.weight
    if spk_embed_path is not None:
        vec = load_speaker_vector(spk_embed_path)
        if vec.shape != (emb.shape[1],):
            raise ValueError(f"Speaker vector dim {tuple(vec.shape)} != codec_embedding dim {(emb.shape[1],)}")
        with torch.no_grad():
            emb[SPK_ROW].copy_(vec.to(device=emb.device, dtype=emb.dtype))
        return emb[SPK_ROW].detach().clone()

    if spk_init_row is not None:
        if spk_init_row < 0 or spk_init_row >= emb.shape[0]:
            raise ValueError(f"--spk-init-row {spk_init_row} out of range [0, {emb.shape[0]})")
        with torch.no_grad():
            emb[SPK_ROW].copy_(emb[spk_init_row].detach().clone())
        return emb[SPK_ROW].detach().clone()

    spk_enc = getattr(model, "speaker_encoder", None)
    if spk_enc is None:
        raise ValueError(
            "model.speaker_encoder is None (for example a CustomVoice checkpoint); "
            "provide --spk-embed-path or --spk-init-row"
        )
    if not rows:
        raise ValueError("Cannot compute mean speaker vector from empty train dataset")

    pick = rows if spk_clips <= 0 or spk_clips >= len(rows) else random.Random(seed).sample(rows, spk_clips)
    enc_params = list(spk_enc.parameters())
    enc_dtype = enc_params[0].dtype if enc_params else torch.float32
    with torch.no_grad():
        vecs = []
        for row in pick:
            wav = sf.read(row["wav"], dtype="float32")[0]
            mel = mels(wav).to(dev, enc_dtype)
            vec = spk_enc(mel).float()
            if vec.ndim == 1:
                vec = vec.unsqueeze(0)
            vecs.append(vec)
        mean_vec = torch.cat(vecs, dim=0).mean(0)
        emb[SPK_ROW].copy_(mean_vec.to(device=emb.device, dtype=emb.dtype))
    return emb[SPK_ROW].detach().clone()


def apply_lora(model, lora_r: int, lora_alpha: int = 0):
    """Wrap model with PEFT LoRA while keeping talker.model.codec_embedding trainable for speaker row 3000."""
    from peft import LoraConfig, get_peft_model

    trainable = get_peft_model(
        model,
        LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha or 2 * lora_r,
            target_modules=LORA_TARGET_MODULES,
            lora_dropout=0.0,
        ),
    )
    base = trainable.get_base_model() if hasattr(trainable, "get_base_model") else trainable
    base.talker.model.codec_embedding.weight.requires_grad_(True)
    return trainable


def build_param_groups(model, weight_decay: float) -> list[dict]:
    """Assign weight_decay=0.0 to talker.model.codec_embedding and all 1-D params; weight_decay to >=2-D weights."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        clean = name[len("base_model.model."):] if name.startswith("base_model.model.") else name
        if param.ndim < 2 or clean == "talker.model.codec_embedding.weight" or clean.startswith(
            "talker.model.codec_embedding."
        ):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


_NOMASK_ATTN = "sdpa_causal_nomask"


@contextlib.contextmanager
def _talker_causal_no_mask(talker, enabled: bool):
    """While enabled, run the talker decoder's attention as plain causal SDPA without a mask tensor.

    With attention_mask=None the talker still calls create_causal_mask(position_ids=...), and when no KV cache is
    passed transformers treats position_ids as a possible packed-sequence layout and builds a 4-D bool mask anyway
    (no is_causal path, repeat_kv instead of enable_gqa). An attention implementation name that is registered for the
    attention call but not for mask creation makes create_causal_mask return None; the attention function is
    transformers' own sdpa_attention_forward. Scoped to this forward call, restored afterwards.
    """
    cfgs = []
    if enabled:
        dec = getattr(talker, "model", None)
        for obj in [dec] + [getattr(layer, "self_attn", None) for layer in getattr(dec, "layers", [])]:
            cfg = getattr(obj, "config", None)
            if cfg is not None and getattr(cfg, "_attn_implementation", None) == "sdpa" and \
                    all(cfg is not c for c in cfgs):
                cfgs.append(cfg)
    if cfgs:
        from transformers import AttentionInterface
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        AttentionInterface.register(_NOMASK_ATTN, sdpa_attention_forward)
        for cfg in cfgs:
            cfg._attn_implementation_internal = _NOMASK_ATTN
    try:
        yield
    finally:
        for cfg in cfgs:
            cfg._attn_implementation_internal = "sdpa"


def compute_loss(model, batch, dev, amp_dtype=None, *, reduction: str = "mean", sync_free: bool = False,
                 no_kv_cache: bool = False, causal_no_mask: bool = False):
    """Forward pass and CE loss for talker codebook 0 and sub-talker codebooks 1..15.

    sync_free=True computes token counts, the codec-frame gather indices and the gathered codec ids from the CPU batch
    tensors instead of device tensors (no host sync inside the forward; same elements in the same order, so the loss and
    gradients are unchanged up to rounding).
    no_kv_cache=True passes use_cache=False to the talker and code predictor (config.use_cache is true, so the training
    forward otherwise fills a DynamicCache: an extra K/V concat per layer; bit-identical results).
    causal_no_mask=True drops the talker attention_mask: the collate pads on the right only, so under the causal mask
    no valid query attends to a padded key and the padded rows carry no loss and get zero gradient (SDPA is_causal
    path with enable_gqa, see _talker_causal_no_mask; rounding-level).
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(f"Unsupported reduction: {reduction!r}")
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if causal_no_mask:
        am = batch["attention_mask"]
        if bool((am[:, 1:] > am[:, :-1]).any()):  # CPU batch tensor: no device sync
            raise ValueError("causal_no_mask needs right-padded batches")
    input_ids = batch["input_ids"].to(dev)
    codec_ids = batch["codec_ids"].to(dev)
    text_mask = batch["text_embedding_mask"].to(dev)
    codec_emb_mask = batch["codec_embedding_mask"].to(dev)
    attention_mask = batch["attention_mask"].to(dev)
    labels = batch["codec_0_labels"].to(dev)
    codec_mask = batch["codec_mask"].to(dev)
    ctx = torch.autocast(device_type=dev.type, dtype=amp_dtype) if amp_dtype else torch.autocast(dev.type, enabled=False)
    ce = torch.nn.functional.cross_entropy
    with ctx:
        t = base.talker
        # FIX 1 (upstream #120/#188/#384): inference always runs text embeddings through text_projection
        x = t.text_projection(t.model.text_embedding(input_ids[:, :, 0])) * text_mask
        # Position 6 (6 + instruction length) uses input_ids[:, 6, 1] == SPK_ROW and codec_emb_mask[:, 6] == True so row 3000 trains end-to-end.
        c = t.model.codec_embedding(input_ids[:, :, 1]) * codec_emb_mask
        x = x + c
        for i in range(1, 16):
            e = t.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
            x = x + e * codec_mask.unsqueeze(-1)
        tkw = {"use_cache": False} if no_kv_cache else {}
        with _talker_causal_no_mask(t, causal_no_mask):
            out = t(inputs_embeds=x, attention_mask=None if causal_no_mask else attention_mask,
                    output_hidden_states=True, **tkw)
        # FIX 2 (upstream #278/#371): shift exactly once: logits at p predict the codebook-0 label at p + 1
        logits = out.logits[:, :-1].float()
        target0 = labels[:, 1:]
        if sync_free:
            n0 = int((batch["codec_0_labels"][:, 1:] != -100).sum())
        else:
            n0 = int((target0 != -100).sum())
        rw = batch.get("row_weight")
        if n0 > 0 and rw is None:
            loss0_sum = ce(logits.reshape(-1, logits.shape[-1]), target0.reshape(-1), ignore_index=-100, reduction="sum")
        elif n0 > 0:
            tok0 = ce(logits.reshape(-1, logits.shape[-1]), target0.reshape(-1), ignore_index=-100, reduction="none")
            loss0_sum = (tok0.view(target0.shape) * rw.to(dev)[:, None]).sum()
        else:
            loss0_sum = logits.new_zeros(())
        # FIX 3 (#371): the talker hidden that generates frame k sits one position before frame k's input
        if sync_free:
            cm_cpu = batch["codec_mask"]
            hid = out.hidden_states[0][-1]
            seq = hid.shape[1]
            # rows (b, s) with codec_mask[b, s + 1], in row-major order == boolean-mask order of h[codec_mask[:, 1:]]
            bs = cm_cpu[:, 1:].nonzero()
            flat = (bs[:, 0] * seq + bs[:, 1]).to(dev)
            th = hid.reshape(-1, hid.shape[-1]).index_select(0, flat)
            cid = batch["codec_ids"][cm_cpu].to(dev)
            n1 = int(cm_cpu.sum())
        else:
            h = out.hidden_states[0][-1][:, :-1]
            th = h[codec_mask[:, 1:]]
            cid = codec_ids[codec_mask]
            n1 = int(codec_mask.sum())
        if n1 > 0:
            # sub-talker (code predictor) input as in forward_sub_talker_finetune: [hidden, c0, c1..c14]
            sub_in = [th.unsqueeze(1), t.get_input_embeddings()(cid[:, :1])]
            sub_in += [t.code_predictor.get_input_embeddings()[i - 1](cid[:, i:i + 1]) for i in range(1, 15)]
            sub = t.code_predictor.forward_finetune(inputs_embeds=torch.cat(sub_in, dim=1), labels=None, **tkw)
            # FIX 4 (#278/#371): position i (1..15) predicts codebook i directly; no extra causal shift of the labels
            sl = sub.logits.float()
            num_sub = max(1, cid.shape[1] - 1)
            if rw is None:
                loss1_sum = ce(sl.reshape(-1, sl.shape[-1]), cid[:, 1:].reshape(-1), reduction="sum") / num_sub
            else:
                # frames are in row-major (b, s) order of codec_mask (same order as th / cid above)
                fw = rw[batch["codec_mask"].nonzero()[:, 0]].to(dev)
                tok1 = ce(sl.reshape(-1, sl.shape[-1]), cid[:, 1:].reshape(-1), reduction="none")
                loss1_sum = (tok1.view(sl.shape[0], -1).sum(1) * fw).sum() / num_sub
        else:
            loss1_sum = logits.new_zeros(())
    if rw is not None:
        n0, n1 = weighted_counts(batch)
    if reduction == "sum":
        return loss0_sum, loss1_sum, n0, n1
    return loss0_sum / _den(n0), loss1_sum / _den(n1), n0, n1


def _den(n):
    """Loss denominator: the (possibly row-weighted, float) token total, or 1 when it is 0 (the sum is 0 then).
    Not max(1, n): a weighted total may lie in (0, 1). For int counts > 0 this is n itself (unweighted path unchanged)."""
    return n if n > 0 else 1


def accumulate_step(model, micro_batches: list[dict], dev, amp_dtype=None, sync_free: bool = False,
                    lazy: bool | None = None, **fwd_opts):
    """Accumulate gradients over micro-batches with exact token weighting matching one big batch.

    sync_free=True: no host sync inside the forward (CPU-side counts/gather indices in compute_loss).
    lazy (default = sync_free): also keep the loss terms on the device (no sync per micro-batch); the returned losses
    are then 0-d device tensors that the caller converts with float() only when it logs.
    """
    if lazy is None:
        lazy = sync_free
    counts = [weighted_counts(mb) for mb in micro_batches]   # row-weighted when a batch carries row_weight
    total_n0 = sum(c[0] for c in counts)
    total_n1 = sum(c[1] for c in counts)
    acc_l0 = 0.0
    acc_l1 = 0.0
    frames = 0
    for mb in micro_batches:
        l0_sum, l1_sum, _n0, n1 = compute_loss(model, mb, dev, amp_dtype, reduction="sum", sync_free=sync_free,
                                               **fwd_opts)
        term0 = l0_sum / _den(total_n0)
        term1 = l1_sum / _den(total_n1)
        (term0 + 0.3 * term1).backward()
        if lazy:
            acc_l0 = acc_l0 + term0.detach()
            acc_l1 = acc_l1 + term1.detach()
        else:
            acc_l0 += float(term0.detach())
            acc_l1 += float(term1.detach())
        frames += int(mb["codec_mask"].sum())
    return acc_l0 + 0.3 * acc_l1, acc_l0, acc_l1, frames


def _link_or_copy(src: str, dst: str):
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def extract_merged_state_dict(model, lora: bool, dtype=torch.bfloat16, override=None) -> dict[str, torch.Tensor]:
    """Copy model state dict in `dtype` on CPU, temporarily merging LoRA adapters without unloading them.
    override: {data_ptr of a parameter: replacement tensor} (EMA save; matched by storage, so tied keys stay tied)."""
    if not lora:
        ov = override or {}
        return {
            k: ov.get(v.data_ptr(), v).detach().to("cpu", dtype).clone()
            for k, v in model.state_dict().items()
            if not k.startswith("speaker_encoder")
        }
    if override:
        raise ValueError("EMA override is not supported with LoRA")
    model.merge_adapter()
    try:
        sd: dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            if ".lora_" in k:
                continue
            ck = k[len("base_model.model."):] if k.startswith("base_model.model.") else k
            ck = ck.replace(".base_layer.", ".")
            if ck.startswith("speaker_encoder"):
                continue
            sd[ck] = v.detach().to("cpu", dtype).clone()
        return sd
    finally:
        model.unmerge_adapter()


def save_checkpoint(init_dir: Path, out_dir: Path, model, speaker_name: str, lora: bool, dtype=torch.bfloat16,
                    keep_preset_speakers: bool = False, override=None):
    """Write a custom_voice checkpoint with trained row 3000 preserved and non-destructive LoRA merge.
    keep_preset_speakers: keep the init's spk_id / spk_is_dialect (CustomVoice presets) next to the new speaker."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    for f in init_dir.iterdir():  # tokenizer files, speech_tokenizer/ (hard links when same filesystem)
        if f.name in ("model.safetensors", "config.json") or f.name.startswith("."):
            continue
        d = out_dir / f.name
        if f.is_dir():
            shutil.copytree(f, d, copy_function=_link_or_copy, dirs_exist_ok=True)
        elif not d.exists():
            _link_or_copy(str(f), str(d))
    cfg = json.loads((init_dir / "config.json").read_text(encoding="utf-8"))
    cfg["tts_model_type"] = "custom_voice"
    tc = cfg.setdefault("talker_config", {})
    old_ids = dict(tc.get("spk_id") or {}) if keep_preset_speakers else {}
    old_dialect = dict(tc.get("spk_is_dialect") or {}) if keep_preset_speakers else {}
    if keep_preset_speakers and speaker_name != speaker_name.lower():
        raise ValueError("speaker name must be lower case (upstream looks speakers up with .lower())")
    clash = [k for k, v in old_ids.items() if v == SPK_ROW or k == speaker_name]
    if clash:
        raise ValueError(f"preset speaker(s) {clash} clash with {speaker_name!r} / row {SPK_ROW}")
    tc["spk_id"] = {**old_ids, speaker_name: SPK_ROW}
    tc["spk_is_dialect"] = {**old_dialect, speaker_name: False}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    sd = extract_merged_state_dict(model, lora=lora, dtype=dtype, override=override)
    tmp_weights = out_dir / "model.safetensors.tmp"
    save_file(sd, str(tmp_weights))
    tmp_weights.replace(out_dir / "model.safetensors")
    return out_dir


def read_resume_meta(resume_dir: Path) -> dict | None:
    meta_path = resume_dir / "meta.json"
    if not meta_path.is_file():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8"))


def is_resume_finished(resume_dir: Path | None) -> bool:
    if resume_dir is None:
        return False
    meta = read_resume_meta(resume_dir)
    return bool(meta and meta.get("finished"))


def _atomic_replace_dir(target_dir: Path, writer_fn):
    target_dir = Path(target_dir)
    parent = target_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    suffix = f"{os.getpid()}.{time.time_ns()}"
    tmp_dir = parent / f".{target_dir.name}.tmp.{suffix}"
    old_dir = parent / f".{target_dir.name}.old.{suffix}"
    moved_old = False
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        writer_fn(tmp_dir)
        if target_dir.exists():
            os.replace(target_dir, old_dir)
            moved_old = True
        os.replace(tmp_dir, target_dir)
    except Exception:
        if moved_old and old_dir.exists() and not target_dir.exists():
            os.replace(old_dir, target_dir)
        raise
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
    if moved_old and old_dir.exists():
        shutil.rmtree(old_dir)


def _capture_rng_state(dev: torch.device) -> dict:
    np_st = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [np_st[0], np_st[1].tolist(), int(np_st[2]), int(np_st[3]), float(np_st[4])],
        "torch": torch.get_rng_state(),
        "mps": torch.mps.get_rng_state() if dev.type == "mps" else None,
        "cuda": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
    }


def _restore_rng_state(rng: dict, dev: torch.device):
    random.setstate(rng["python"])
    np_st = rng["numpy"]
    np.random.set_state((np_st[0], np.array(np_st[1], dtype=np.uint32), np_st[2], np_st[3], np_st[4]))
    torch.set_rng_state(rng["torch"])
    if dev.type == "mps" and rng.get("mps") is not None:
        torch.mps.set_rng_state(rng["mps"])
    if dev.type == "cuda" and rng.get("cuda") is not None:
        torch.cuda.set_rng_state(rng["cuda"], dev)


def save_resume_state(
    resume_dir: Path,
    trainable,
    opt,
    sched,
    dev: torch.device,
    *,
    epoch: int,
    batch_pos: int,
    val_done: bool,
    save_done: bool,
    done: bool,
    step: int,
    last_val_s: float,
    last_save_s: float,
    peak_drv: int,
    ema: dict | None = None,
    inplace: bool = False,
):
    """Write a complete resume snapshot to a temp directory and atomically swap it into `resume_dir`.
    inplace=True: no second copy on disk. An INCOMPLETE marker is written first and removed last, so an interrupted
    write is refused at the next start instead of silently restarting from scratch."""
    weights = {n: p.detach().to("cpu").clone() for n, p in trainable.named_parameters() if p.requires_grad}
    payload = {
        "weights": weights,
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "rng": _capture_rng_state(dev),
        "epoch": int(epoch),
        "batch_pos": int(batch_pos),
        "val_done": bool(val_done),
        "save_done": bool(save_done),
        "done": bool(done),
        "step": int(step),
        "last_val_s": float(last_val_s),
        "last_save_s": float(last_save_s),
        "peak_drv": int(peak_drv),
    }
    if ema is not None:
        payload["ema"] = ema   # {name: device tensor}; torch.save copies each storage to CPU
    meta = {
        "finished": False,
        "epoch": int(epoch),
        "batch_pos": int(batch_pos),
        "val_done": bool(val_done),
        "save_done": bool(save_done),
        "done": bool(done),
        "step": int(step),
    }

    def _write(tmp_dir: Path):
        torch.save(payload, tmp_dir / "state.pt")
        (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if not inplace:
        _atomic_replace_dir(resume_dir, _write)
        return
    resume_dir = Path(resume_dir)
    resume_dir.mkdir(parents=True, exist_ok=True)
    inc = resume_dir / "INCOMPLETE"
    inc.write_text(f"resume write started {time.time()}\n", encoding="utf-8")
    for f in ("meta.json", "state.pt", "state.pt.tmp"):
        (resume_dir / f).unlink(missing_ok=True)
    torch.save(payload, resume_dir / "state.pt.tmp")
    os.replace(resume_dir / "state.pt.tmp", resume_dir / "state.pt")
    (resume_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    inc.unlink()


def mark_resume_finished(resume_dir: Path, *, step: int, epoch: int):
    meta = {"finished": True, "step": int(step), "epoch": int(epoch)}

    def _write(tmp_dir: Path):
        (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    _atomic_replace_dir(resume_dir, _write)


def load_resume_state(resume_dir: Path, trainable, opt, sched, dev: torch.device, ema=None) -> dict:
    """ema: {name: device tensor} to fill from the state's EMA (required when given)."""
    ckpt = torch.load(resume_dir / "state.pt", map_location="cpu", weights_only=True)
    weights = ckpt["weights"]
    with torch.no_grad():
        for name, param in trainable.named_parameters():
            if not param.requires_grad:
                continue
            if name not in weights:
                raise KeyError(f"Missing parameter {name!r} in resume state {resume_dir}")
            param.copy_(weights[name].to(device=param.device, dtype=param.dtype))
        if ema is not None:
            if "ema" not in ckpt:
                raise KeyError(f"--ema-decay is set but the resume state {resume_dir} has no EMA")
            if sorted(ckpt["ema"]) != sorted(ema):
                raise KeyError("EMA parameter names differ from the resume state")
            for name, e in ema.items():
                e.copy_(ckpt["ema"][name].to(device=e.device, dtype=e.dtype))
    opt.load_state_dict(ckpt["optimizer"])
    sched.load_state_dict(ckpt["scheduler"])
    _restore_rng_state(ckpt["rng"], dev)
    # Return only the scalar bookkeeping. The caller used to keep the whole CPU state (weights + EMA + AdamW moments,
    # ~25 GB for the 1.7B fp32 full FT) referenced for the rest of the run: +12-25 GB footprint in every resumed process
    # (L22 q6-r10 gate 12-05: 84.4 GB peak in the resumed B part vs 69.3 GB before the yield).
    meta = {k: v for k, v in ckpt.items() if k not in ("weights", "ema", "optimizer", "scheduler", "rng")}
    del ckpt, weights
    import gc
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()
    return meta


class SplitAdamW:
    """torch.optim.AdamW with the state of `cpu_ids` params on the CPU (L22, PC lane). For those params an fp32 master copy,
    exp_avg and exp_avg_sq live in host memory; step() copies their (already clipped) grads to the host in chunks of
    ~chunk_mb, runs the same torch.optim.AdamW update there (decoupled weight decay, same hyper-parameters and per-param
    step counts; one call per chunk updates each param exactly once) and copies the new values back. The other params use
    a normal device AdamW. Rounding may differ from an all-device AdamW (different kernels); the math is the same."""

    def __init__(self, groups, lr, cpu_ids: set, chunk_mb: int = 256):
        dev_groups, cpu_groups, self.pairs = [], [], []
        for g in groups:
            dp = [p for p in g["params"] if id(p) not in cpu_ids]
            cp = [p for p in g["params"] if id(p) in cpu_ids]
            if dp:
                dev_groups.append({**g, "params": dp})
            if cp:
                ms = [p.detach().to("cpu", torch.float32, copy=True) for p in cp]
                self.pairs += list(zip(cp, ms))
                cpu_groups.append({**g, "params": ms})
        self.dev = torch.optim.AdamW(dev_groups, lr=lr) if dev_groups else None
        self.cpu = torch.optim.AdamW(cpu_groups, lr=lr, foreach=False) if cpu_groups else None
        self.opts = [o for o in (self.dev, self.cpu) if o is not None]
        self.chunks, cur, size = [], [], 0
        for pm in self.pairs:
            cur.append(pm)
            size += pm[0].numel() * 4
            if size >= chunk_mb * 2**20:
                self.chunks.append(cur)
                cur, size = [], 0
        if cur:
            self.chunks.append(cur)
        mx = max((p.numel() for p, _ in self.pairs), default=0)
        self._stage = torch.empty(mx, dtype=torch.float32, pin_memory=torch.cuda.is_available()) if mx else None

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def step(self):
        if self.dev is not None:
            self.dev.step()
        if self.cpu is None:
            return
        for chunk in self.chunks:
            for p, m in chunk:
                if p.grad is None:
                    continue
                st = self._stage[:p.numel()].view_as(p)
                st.copy_(p.grad.detach())
                m.grad = st.clone()
            self.cpu.step()
            for p, m in chunk:
                if m.grad is None:
                    continue
                st = self._stage[:p.numel()].view_as(p)
                st.copy_(m)
                p.data.copy_(st)
                m.grad = None

    def zero_grad(self, set_to_none: bool = True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)
        for p, _ in self.pairs:
            p.grad = None

    def state_dict(self):
        return {"split_adamw": 1, "dev": self.dev.state_dict() if self.dev else None,
                "cpu": self.cpu.state_dict() if self.cpu else None}

    def load_state_dict(self, sd):
        if not isinstance(sd, dict) or sd.get("split_adamw") != 1:
            raise ValueError("resume optimizer state is not a SplitAdamW state (offload layout changed?)")
        if self.dev:
            self.dev.load_state_dict(sd["dev"])
        if self.cpu:
            self.cpu.load_state_dict(sd["cpu"])
        with torch.no_grad():                  # masters follow the params just loaded from the resume state
            for p, m in self.pairs:
                m.copy_(p.detach().to("cpu", torch.float32))


class MultiLambdaLR:
    """LambdaLR over each optimizer of a SplitAdamW (same lambda -> same lr everywhere)."""

    def __init__(self, split: SplitAdamW, fn):
        self.s = [torch.optim.lr_scheduler.LambdaLR(o, fn) for o in split.opts]

    def step(self):
        for s in self.s:
            s.step()

    def state_dict(self):
        return {"multi": [s.state_dict() for s in self.s]}

    def load_state_dict(self, sd):
        for s, d in zip(self.s, sd["multi"]):
            s.load_state_dict(d)


def pick_offload(params_named: list, mb: float) -> set:
    """ids of params whose AdamW moments (8 bytes/element) go to the CPU: largest first (name order breaks ties) until
    >= mb MB of moments are offloaded."""
    if mb <= 0:
        return set()
    out, acc = set(), 0.0
    for n, p in sorted(params_named, key=lambda x: (-x[1].numel(), x[0])):
        if acc >= mb:
            break
        out.add(id(p))
        acc += p.numel() * 8 / 2**20
    return out


def split_micro(idxs: list, k: int) -> list:
    """Split one micro-batch's row indices into k contiguous chunks (sizes differ by at most one; empty chunks dropped)."""
    if k <= 1:
        return [idxs]
    n = len(idxs)
    b = [round(i * n / k) for i in range(k + 1)]
    return [idxs[b[i]:b[i + 1]] for i in range(k) if b[i + 1] > b[i]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", required=True, type=Path)
    ap.add_argument("--train-jsonl", required=True, type=Path)
    ap.add_argument("--val-jsonl", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--log", type=Path)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--precision", choices=("fp32-autocast", "bf16", "fp32"), default="fp32-autocast")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--cosine-min", type=float, default=0.0, help=">0: cosine decay to this fraction of lr after warmup")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--spk-clips", type=int, default=0, help="train clips averaged into the speaker vector (0 = all)")
    ap.add_argument("--spk-embed-path", type=Path, help="1-D speaker vector (.npy/.pt/.safetensors) when speaker_encoder is None")
    ap.add_argument("--spk-init-row", type=int, help="copy existing codec_embedding row K into row 3000 when speaker_encoder is None")
    ap.add_argument("--speaker-name", default="ft_speaker")
    ap.add_argument("--instruct-dropout", type=float, default=0.0,
                    help="rows with instruct_choices train without an instruction with this probability per epoch")
    ap.add_argument("--keep-preset-speakers", action="store_true",
                    help="keep the init model's preset speakers in spk_id (CustomVoice init; instruct arms)")
    ap.add_argument("--lora-r", type=int, default=0)
    ap.add_argument("--lora-alpha", type=int, default=0)
    ap.add_argument("--save-every-epoch", action="store_true")
    ap.add_argument("--save-final", action="store_true")
    ap.add_argument("--save-epochs", default="", help="comma-separated 1-based epochs to save, e.g. 2,4,6,8,10")
    ap.add_argument("--stop-after-epoch", type=int, default=0,
                    help="> 0: exit cleanly (code 10) after epoch N's val and save; the LR schedule still follows --epochs "
                         "(a pilot's early epochs equal a full run's). The resume state is marked finished, not continued.")
    ap.add_argument("--freeze-text-projection", action="store_true",
                    help="full fine-tune with talker.text_projection frozen (the instruction gateway; LoRA freezes it anyway)")
    ap.add_argument("--nick-oversample", type=int, default=1, help="repeat train rows with has_nick=true N times per epoch")
    ap.add_argument("--empty-cache-every", type=int, default=50, help="call torch.mps.empty_cache() every N optimizer steps on mps")
    ap.add_argument("--host-sync", choices=("per-op", "per-micro", "per-step"), default="per-op",
                    help="per-op = old behaviour (syncs inside the forward); per-micro = CPU-side token counts/gather "
                         "indices, one sync per micro-batch (bounded run-ahead); per-step = also lazy loss/grad-norm "
                         "reads, one sync per logged step (more in-flight memory)")
    ap.add_argument("--no-kv-cache", action="store_true", help="use_cache=False in the training forward (bit-identical)")
    ap.add_argument("--causal-no-mask", action="store_true",
                    help="no talker attention_mask (right padding only -> causal SDPA path; rounding-level)")
    ap.add_argument("--compile-layers", action="store_true",
                    help="torch.compile(dynamic=True) each talker and code-predictor decoder layer (module.compile())")
    ap.add_argument("--log-every", type=int, default=1, help="write a step log line every N optimizer steps")
    ap.add_argument("--bucket-strip-tags", action="store_true",
                    help="bucket by tag-stripped text length (tagged ablation keeps the untagged run's batches)")
    ap.add_argument("--longest-first", action="store_true", help="put the longest bucket first in epoch 0")
    ap.add_argument("--resume", type=Path, help="single-copy resume state directory")
    ap.add_argument("--deadline-margin-s", type=float, default=300.0, help="seconds before GPU_LOCK_DEADLINE_EPOCH_S to yield")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help=">0: keep an fp32 EMA of the trainable params (updated after every optimizer step, no feedback "
                         "into training); saved as checkpoint-epoch-N-ema beside each saved epoch and kept in the resume state")
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="recompute talker / code-predictor layer activations in backward (non-reentrant; dropout is 0)")
    ap.add_argument("--micro-split", type=int, default=1,
                    help="run each micro-batch as K smaller ones (same rows, same token-weighted denominators)")
    ap.add_argument("--optim-offload-mb", type=float, default=0.0,
                    help="move ~N MB of AdamW moments (+ fp32 master copies) to the CPU; the update runs there (SplitAdamW)")
    ap.add_argument("--ema-device", choices=("same", "cpu"), default="same", help="where the EMA shadow lives")
    ap.add_argument("--cuda-mem-fraction", type=float, default=0.0, help="torch.cuda.set_per_process_memory_fraction")
    ap.add_argument("--resume-inplace", action="store_true",
                    help="write the resume state in place (one copy on disk; INCOMPLETE marker guards the write)")
    ap.add_argument("--resume-at-yield-only", action="store_true",
                    help="write the resume state only on a yield/deadline exit, not at every epoch boundary (disk-tight hosts; "
                         "a crash then restarts from the last yield's state)")
    ap.add_argument("--yield-file", default=os.environ.get("GPU_LOCK_YIELD_FILE", ""),
                    help="if this file exists after an optimizer step: resume save + exit 0 (default $GPU_LOCK_YIELD_FILE)")
    a = ap.parse_args(argv)

    if a.batch < 1 or a.accum < 1:
        ap.error("--batch and --accum must be >= 1")
    if a.log_every < 1:
        ap.error("--log-every must be >= 1")
    a.sync_free = a.host_sync != "per-op"
    fwd_opts = {k: True for k in ("no_kv_cache", "causal_no_mask") if getattr(a, k)}
    a.lazy = a.host_sync == "per-step"
    save_epochs = parse_save_epochs(a.save_epochs)
    if a.nick_oversample < 1:
        ap.error("--nick-oversample must be >= 1")
    if a.stop_after_epoch < 0 or a.stop_after_epoch > a.epochs:
        ap.error("--stop-after-epoch must be in 0..--epochs")
    if a.freeze_text_projection and a.lora_r:
        ap.error("--freeze-text-projection is for full fine-tunes (LoRA already freezes text_projection)")
    if not (0.0 <= a.ema_decay < 1.0):
        ap.error("--ema-decay must be in [0, 1)")
    if a.ema_decay and a.lora_r:
        ap.error("--ema-decay is for full fine-tunes")
    if a.micro_split < 1:
        ap.error("--micro-split must be >= 1")
    if a.optim_offload_mb and a.lora_r:
        ap.error("--optim-offload-mb is for full fine-tunes")

    if a.log:
        a.log.parent.mkdir(parents=True, exist_ok=True)
    logf = open(a.log, "a", encoding="utf-8") if a.log else None

    def log(d):
        d = {"t": round(_now(), 1), **d}
        print(json.dumps(d), flush=True)
        if logf:
            logf.write(json.dumps(d) + "\n")
            logf.flush()

    try:
        if is_resume_finished(a.resume):
            log({"event": "resume_already_finished", "dir": str(a.resume), "exit_code": EXIT_COMPLETE})
            return EXIT_COMPLETE

        deadline_raw = os.environ.get("GPU_LOCK_DEADLINE_EPOCH_S", "").strip()
        deadline_s = float(deadline_raw) if deadline_raw else None

        def remaining_s() -> float | None:
            return None if deadline_s is None else deadline_s - _now()

        resume_dir = a.resume or (a.out / "resume" if deadline_s is not None else None)
        if a.resume is not None and (a.resume / "INCOMPLETE").exists():
            raise RuntimeError(f"interrupted in-place resume write in {a.resume} (INCOMPLETE marker); refusing to start")
        has_resume_ckpt = a.resume is not None and (a.resume / "state.pt").is_file()
        if a.resume is not None and not has_resume_ckpt and (a.resume / "meta.json").is_file():
            raise FileNotFoundError(f"Unfinished resume metadata found without state.pt in {a.resume}")

        torch.manual_seed(a.seed)
        random.seed(a.seed)
        np.random.seed(a.seed)
        dev = torch.device(a.device)
        if dev.type == "cuda":   # hard rule: fp32 means IEEE fp32 (no TF32) on CUDA
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
            if a.cuda_mem_fraction:
                torch.cuda.set_per_process_memory_fraction(a.cuda_mem_fraction, dev)
        load_dtype = torch.bfloat16 if a.precision == "bf16" else torch.float32
        amp = torch.bfloat16 if a.precision == "fp32-autocast" else None

        t_load = _now()
        q = Qwen3TTSModel.from_pretrained(str(a.init_model), dtype=load_dtype, attn_implementation="sdpa")
        model = q.model.to(dev)
        config = AutoConfig.from_pretrained(str(a.init_model))
        prepare_model_for_training(model, a.precision)
        t_load = _now() - t_load

        rows = [json.loads(l) for l in a.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        val = [json.loads(l) for l in a.val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()] if a.val_jsonl else []

        if not has_resume_ckpt:
            init_speaker_row(
                model,
                rows,
                dev,
                spk_clips=a.spk_clips,
                seed=a.seed,
                spk_embed_path=a.spk_embed_path,
                spk_init_row=a.spk_init_row,
            )

        trainable = apply_lora(model, a.lora_r, a.lora_alpha) if a.lora_r else model
        if a.freeze_text_projection:
            for p in model.talker.text_projection.parameters():
                p.requires_grad_(False)
        if a.compile_layers:
            tk = (trainable.get_base_model() if hasattr(trainable, "get_base_model") else trainable).talker
            for layer in list(tk.model.layers) + list(tk.code_predictor.model.layers):
                layer.compile(dynamic=True)
        if a.grad_checkpointing:
            tk = (trainable.get_base_model() if hasattr(trainable, "get_base_model") else trainable).talker
            for m in (tk.model, tk.code_predictor.model):
                m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        param_groups = build_param_groups(trainable, a.weight_decay)
        params = [p for g in param_groups for p in g["params"]]
        n_train = sum(p.numel() for p in params)
        p2n = {id(p): n for n, p in trainable.named_parameters()}
        off_ids = pick_offload([(p2n[id(p)], p) for p in params], a.optim_offload_mb)
        opt = SplitAdamW(param_groups, a.lr, off_ids) if off_ids else torch.optim.AdamW(param_groups, lr=a.lr)
        ema = None   # {name: fp32 tensor on the device (or the CPU with --ema-device cpu)}, same order as params
        if a.ema_decay:
            with torch.no_grad():
                ema = {p2n[id(p)]: p.detach().to("cpu" if a.ema_device == "cpu" else p.device, torch.float32, copy=True)
                       for p in params}
            ema_list = list(ema.values())
            ema_override = {p.data_ptr(): e for p, e in zip(params, ema_list)}
            # --ema-device cpu: offloaded params read their CPU master (== the param after every step), others are copied
            masters = {id(p): m for p, m in opt.pairs} if isinstance(opt, SplitAdamW) else {}
            ema_src = [masters.get(id(p), p) for p in params]

        train_rows = expand_nick_oversample(rows, a.nick_oversample)
        ds = CodesDataset(train_rows, q.processor, config, instruct_dropout=a.instruct_dropout, instruct_seed=a.seed)
        sampler = LengthBucketBatchSampler(ds.sample_lengths(strip_tags=a.bucket_strip_tags), a.batch, seed=a.seed, longest_first=a.longest_first)
        vds = CodesDataset(val, q.processor, config, instruct_dropout=a.instruct_dropout, instruct_seed=a.seed) if val else None

        steps_per_epoch = math.ceil(sampler.num_batches_per_epoch / a.accum) if sampler.num_batches_per_epoch else 0
        total = a.epochs * steps_per_epoch
        if a.max_steps:
            total = min(total, a.max_steps)

        def lr_at(s):
            if a.warmup and s < a.warmup:
                return (s + 1) / a.warmup
            if a.cosine_min > 0:
                p = min(1.0, (s - a.warmup) / max(1, total - a.warmup))
                return a.cosine_min + (1 - a.cosine_min) * 0.5 * (1 + math.cos(math.pi * p))
            return 1.0

        sched = MultiLambdaLR(opt, lr_at) if isinstance(opt, SplitAdamW) else torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

        start_ep = 0
        start_batch_pos = 0
        val_done = False
        save_done = False
        done = False
        step = 0
        last_val_s = 0.0
        last_save_s = 0.0
        peak_drv = 0

        if has_resume_ckpt:
            ckpt = load_resume_state(a.resume, trainable, opt, sched, dev, ema=ema)
            start_ep = int(ckpt["epoch"])
            start_batch_pos = int(ckpt["batch_pos"])
            val_done = bool(ckpt["val_done"])
            save_done = bool(ckpt["save_done"])
            done = bool(ckpt.get("done", False))
            step = int(ckpt["step"])
            last_val_s = float(ckpt.get("last_val_s", 0.0))
            last_save_s = float(ckpt.get("last_save_s", 0.0))
            peak_drv = int(ckpt.get("peak_drv", 0))
            log({
                "event": "resume",
                "dir": str(a.resume),
                "step": step,
                "epoch": start_ep + 1,
                "batch_pos": start_batch_pos,
            })

        log({
            "event": "start",
            "precision": a.precision,
            "batch": a.batch,
            "accum": a.accum,
            "lr": a.lr,
            "weight_decay": a.weight_decay,
            "lora_r": a.lora_r,
            "freeze_text_projection": a.freeze_text_projection,
            "host_sync": a.host_sync,
            "compile_layers": a.compile_layers,
            "no_kv_cache": a.no_kv_cache,
            "causal_no_mask": a.causal_no_mask,
            "empty_cache_every": a.empty_cache_every,
            "trainable_params": n_train,
            "train_clips": len(rows),
            "train_clips_effective": len(train_rows),
            "nick_oversample": a.nick_oversample,
            "val_clips": len(val),
            "instruct_dropout": a.instruct_dropout,
            "rows_instruct_choices": sum(1 for r in rows if r.get("instruct_choices")),
            "rows_instruct_fixed": sum(1 for r in rows if not r.get("instruct_choices") and r.get("instruct")),
            "rows_repeat": sum(1 for r in rows if r.get("repeat", 1) != 1),
            "rows_loss_weighted": sum(1 for r in rows if r.get("loss_weight", 1.0) != 1.0),
            "keep_preset_speakers": a.keep_preset_speakers,
            "ema_decay": a.ema_decay,
            "ema_device": a.ema_device,
            "grad_checkpointing": a.grad_checkpointing,
            "micro_split": a.micro_split,
            "optim_offload_params": len(off_ids),
            "optim_offload_mb": round(sum(p.numel() for p in params if id(p) in off_ids) * 8 / 2**20),
            "device": str(dev),
            "resume_inplace": a.resume_inplace,
            "yield_file": a.yield_file,
            "steps_planned": total,
            "load_s": round(t_load, 1),
            "mem_mb": mem_mb(),
        })

        def evaluate():
            if not vds:
                return None
            trainable.eval()
            tot0, n0_tot = 0.0, 0
            tot1, n1_tot = 0.0, 0
            with torch.no_grad():
                for i in range(0, len(vds), a.batch):
                    b = vds.collate_fn([vds[j] for j in range(i, min(i + a.batch, len(vds)))])
                    l0_sum, l1_sum, n0, n1 = compute_loss(trainable, b, dev, amp, reduction="sum")
                    tot0 += float(l0_sum)
                    n0_tot += n0
                    tot1 += float(l1_sum)
                    n1_tot += n1
            trainable.train()
            return (tot0 / _den(n0_tot)) + 0.3 * (tot1 / _den(n1_tot))

        def yield_for_deadline(
            reason: str,
            *,
            epoch_idx: int,
            batch_idx: int,
            ep_val_done: bool,
            ep_save_done: bool,
            is_done: bool,
            rem: float,
        ) -> int:
            save_resume_state(
                resume_dir,
                trainable,
                opt,
                sched,
                dev,
                epoch=epoch_idx,
                batch_pos=batch_idx,
                val_done=ep_val_done,
                save_done=ep_save_done,
                done=is_done,
                step=step,
                last_val_s=last_val_s,
                last_save_s=last_save_s,
                peak_drv=peak_drv,
                ema=ema,
                inplace=a.resume_inplace,
            )
            log({"event": "resume_save", "dir": str(resume_dir), "epoch": epoch_idx + 1, "batch_pos": batch_idx, "step": step})
            log({
                "event": "deadline_exit",
                "reason": reason,
                "epoch": epoch_idx + 1,
                "batch_pos": batch_idx,
                "step": step,
                "remaining_s": round(rem, 1),
            })
            return EXIT_DEADLINE

        trainable.train()
        t_prev = _now()
        steps_since_log = 0
        stopped_at = 0
        for ep in range(start_ep, a.epochs):
            epoch_1 = ep + 1
            epoch_batches = sampler.batches_for_epoch(ep)
            ds.set_epoch(ep)
            if a.instruct_dropout or any(r.get("instruct_choices") or r.get("instruct") for r in train_rows):
                picks = [ds.instruct_for(i) for i in range(len(train_rows))]
                log({"event": "instruct_epoch", "epoch": epoch_1, "with": sum(1 for x in picks if x and x.strip()),
                     "without": sum(1 for x in picks if not (x and x.strip()))})
            num_batches = len(epoch_batches)
            batch_pos = start_batch_pos if ep == start_ep else 0
            ep_val_done = val_done if ep == start_ep else False
            ep_save_done = save_done if ep == start_ep else False
            opt.zero_grad(set_to_none=True)

            while batch_pos < num_batches and not done:
                group_indices = epoch_batches[batch_pos:batch_pos + a.accum]
                micro_batches = [ds.collate_fn([ds[idx] for idx in sub]) for idxs in group_indices
                                 for sub in split_micro(idxs, a.micro_split)]
                acc_loss, acc_l0, acc_l1, frames = accumulate_step(
                    trainable, micro_batches, dev, amp, a.sync_free, a.lazy, **fwd_opts)
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
                step_lr = float(opt.param_groups[0]["lr"])
                opt.step()
                if ema is not None:
                    with torch.no_grad():
                        if a.ema_device == "cpu":
                            for e, p in zip(ema_list, ema_src):
                                e.lerp_(p.detach().to("cpu"), 1.0 - a.ema_decay)
                        else:
                            torch._foreach_lerp_(ema_list, params, 1.0 - a.ema_decay)
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                steps_since_log += 1
                want_log = (not a.lazy) or step % a.log_every == 0 or (a.max_steps and step >= a.max_steps)
                if dev.type == "mps" and want_log:
                    torch.mps.synchronize()
                if a.empty_cache_every > 0 and step % a.empty_cache_every == 0 and dev.type == "mps":
                    torch.mps.empty_cache()
                batch_pos += len(group_indices)

                if want_log:
                    now = _now()
                    step_dt = max(now - t_prev, 1e-9) / steps_since_log
                    drv, cur = mem_mb()
                    peak_drv = max(peak_drv, drv or 0)
                    acc_l0, acc_l1 = float(acc_l0), float(acc_l1)
                    log({
                        "step": step,
                        "epoch": epoch_1,
                        "loss": round(acc_l0 + 0.3 * acc_l1 if a.lazy else acc_loss, 6),
                        "loss_c0": round(acc_l0, 6),
                        "loss_sub": round(acc_l1, 6),
                        "lr": step_lr,
                        "grad_norm": round(float(gn), 3),
                        "step_s": round(step_dt, 3),
                        "frames": frames,
                        "frames_per_s": round(frames / step_dt, 1),
                        "mps_driver_mb": drv,
                        "mps_alloc_mb": cur,
                    })
                    t_prev = now
                    steps_since_log = 0
                if a.max_steps and step >= a.max_steps:
                    done = True
                    break
                rem = remaining_s()
                if a.yield_file and batch_pos < num_batches and os.path.exists(a.yield_file):
                    return yield_for_deadline(
                        "yield_file",
                        epoch_idx=ep,
                        batch_idx=batch_pos,
                        ep_val_done=False,
                        ep_save_done=False,
                        is_done=False,
                        rem=rem if rem is not None else -1.0,
                    )
                if rem is not None and rem < a.deadline_margin_s and batch_pos < num_batches:
                    return yield_for_deadline(
                        "step_boundary",
                        epoch_idx=ep,
                        batch_idx=batch_pos,
                        ep_val_done=False,
                        ep_save_done=False,
                        is_done=False,
                        rem=rem,
                    )

            if vds is not None and not ep_val_done:
                rem = remaining_s()
                if rem is not None and rem < a.deadline_margin_s + last_val_s:
                    return yield_for_deadline(
                        "before_val",
                        epoch_idx=ep,
                        batch_idx=batch_pos,
                        ep_val_done=False,
                        ep_save_done=False,
                        is_done=done,
                        rem=rem,
                    )
                t0 = _now()
                vl = evaluate()
                last_val_s = _now() - t0
                ep_val_done = True
                log({"event": "val", "epoch": epoch_1, "step": step, "val_loss": round(vl, 6), "val_s": round(last_val_s, 2)})

            should_save = (epoch_1 in save_epochs) or a.save_every_epoch or (a.save_final and (done or ep == a.epochs - 1))
            if should_save and not ep_save_done:
                rem = remaining_s()
                if rem is not None and rem < a.deadline_margin_s + last_save_s:
                    return yield_for_deadline(
                        "before_save",
                        epoch_idx=ep,
                        batch_idx=batch_pos,
                        ep_val_done=ep_val_done,
                        ep_save_done=False,
                        is_done=done,
                        rem=rem,
                    )
                t0 = _now()
                d = save_checkpoint(
                    a.init_model,
                    a.out / f"checkpoint-epoch-{epoch_1}",
                    trainable,
                    a.speaker_name,
                    bool(a.lora_r),
                    keep_preset_speakers=a.keep_preset_speakers,
                )
                if ema is not None:
                    de = save_checkpoint(
                        a.init_model,
                        a.out / f"checkpoint-epoch-{epoch_1}-ema",
                        trainable,
                        a.speaker_name,
                        False,
                        keep_preset_speakers=a.keep_preset_speakers,
                        override=ema_override,
                    )
                    log({"event": "save_ema", "epoch": epoch_1, "step": step, "dir": str(de), "decay": a.ema_decay})
                last_save_s = _now() - t0
                ep_save_done = True
                log({"event": "save", "epoch": epoch_1, "step": step, "dir": str(d), "save_s": round(last_save_s, 2)})

            if done or ep == a.epochs - 1:
                break
            if a.stop_after_epoch and epoch_1 >= a.stop_after_epoch:
                stopped_at = epoch_1
                log({"event": "stop_after_epoch", "epoch": epoch_1, "step": step})
                break

            rem = remaining_s()
            if rem is not None and rem < a.deadline_margin_s:
                return yield_for_deadline(
                    "epoch_boundary",
                    epoch_idx=ep + 1,
                    batch_idx=0,
                    ep_val_done=False,
                    ep_save_done=False,
                    is_done=False,
                    rem=rem,
                )
            if resume_dir is not None and not a.resume_at_yield_only:
                save_resume_state(
                    resume_dir,
                    trainable,
                    opt,
                    sched,
                    dev,
                    epoch=ep + 1,
                    batch_pos=0,
                    val_done=False,
                    save_done=False,
                    done=False,
                    step=step,
                    last_val_s=last_val_s,
                    last_save_s=last_save_s,
                    peak_drv=peak_drv,
                    ema=ema,
                    inplace=a.resume_inplace,
                )
                log({"event": "resume_save", "dir": str(resume_dir), "epoch": ep + 2, "batch_pos": 0, "step": step})

        if resume_dir is not None:
            mark_resume_finished(resume_dir, step=step, epoch=stopped_at or a.epochs)
        log({"event": "end", "steps": step, "peak_mps_driver_mb": peak_drv, "exit_code": EXIT_COMPLETE})
        return EXIT_COMPLETE
    finally:
        if logf is not None:
            logf.close()


if __name__ == "__main__":
    raise SystemExit(main())

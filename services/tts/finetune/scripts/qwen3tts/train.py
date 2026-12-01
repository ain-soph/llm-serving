#!/usr/bin/env python3
"""Qwen3-TTS 12Hz single-speaker SFT on Apple Silicon (PyTorch MPS). Port of the official finetuning/sft_12hz.py.

Same objective as upstream: talker CE on codebook 0 (+ EOS) + 0.3 x code-predictor CE on codebooks 1..15, speaker
embedding injected at position 6 and written into codec_embedding row 3000 of the saved custom_voice checkpoint.
Differences from upstream (each one a flag or a documented choice):
  - device mps / cpu, SDPA attention (no flash-attn on Metal), no accelerate;
  - --precision fp32-autocast (FP32 master weights + AdamW state, bf16 autocast forward; default) or bf16 (upstream:
    pure bf16 weights + AdamW, small updates round away at lr 2e-6..2e-5);
  - the speaker embedding is ONE fixed vector: the mean x-vector of --spk-clips training clips (upstream takes the first
    batch's embedding and feeds each batch its own ref), so training and the saved row 3000 agree;
  - optional LoRA (--lora-r > 0, peft) on the talker / code-predictor linear layers;
  - step log (loss, step time, frames/s, MPS driver memory) to --log as jsonl; --max-steps for smoke tests.

  train.py --init-model DIR --train-jsonl CODES.jsonl --out DIR [--val-jsonl CODES.jsonl] [--batch 4] [--accum 1]
           [--lr 2e-5] [--epochs 3] [--max-steps N] [--speaker-name NAME] [--save-every-epoch] [--save-final]
"""
import argparse
import json
import math
import os
import random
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


class CodesDataset(TTSDataset):
    """Upstream TTSDataset without the per-item reference mel (the speaker vector is fixed)."""

    def __getitem__(self, idx):
        item = self.data_list[idx]
        text_ids = self._tokenize_texts(self._build_assistant_text(item["text"]))
        return {"text_ids": text_ids[:, :-5], "audio_codes": torch.tensor(item["audio_codes"], dtype=torch.long),
                "ref_mel": torch.zeros(1, 1, 128)}


def mels(wav: np.ndarray) -> torch.Tensor:
    return mel_spectrogram(torch.from_numpy(wav).unsqueeze(0), n_fft=1024, num_mels=128, sampling_rate=24000,
                           hop_size=256, win_size=1024, fmin=0, fmax=12000).transpose(1, 2)


def mem_mb():
    if torch.backends.mps.is_available():
        return round(torch.mps.driver_allocated_memory() / 2**20), round(torch.mps.current_allocated_memory() / 2**20)
    return None, None


def compute_loss(model, batch, spk, dev, amp_dtype):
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
        t = model.talker
        # FIX 1 (upstream #120/#188/#384): inference always runs text embeddings through text_projection
        x = t.text_projection(t.model.text_embedding(input_ids[:, :, 0])) * text_mask
        c = t.model.codec_embedding(input_ids[:, :, 1]) * codec_emb_mask
        c[:, 6, :] = spk.to(c.dtype)
        x = x + c
        for i in range(1, 16):
            e = t.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
            x = x + e * codec_mask.unsqueeze(-1)
        out = t(inputs_embeds=x, attention_mask=attention_mask, output_hidden_states=True)
        # FIX 2 (upstream #278/#371): shift exactly once: logits at p predict the codebook-0 label at p + 1
        # (upstream sliced [:-1]/[1:] AND let ForCausalLMLoss shift again = trained on frame t+2, EOS dropped)
        logits = out.logits[:, :-1].float()
        loss0 = ce(logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
        # FIX 3 (#371): the talker hidden that generates frame k sits one position before frame k's input
        h = out.hidden_states[0][-1][:, :-1]
        th = h[codec_mask[:, 1:]]
        cid = codec_ids[codec_mask]
        # sub-talker (code predictor) input as in forward_sub_talker_finetune: [hidden, c0, c1..c14]
        sub_in = [th.unsqueeze(1), t.get_input_embeddings()(cid[:, :1])]
        sub_in += [t.code_predictor.get_input_embeddings()[i - 1](cid[:, i:i + 1]) for i in range(1, 15)]
        sub = t.code_predictor.forward_finetune(inputs_embeds=torch.cat(sub_in, dim=1), labels=None)
        # FIX 4 (#278/#371): position i (1..15) predicts codebook i directly; no extra causal shift of the labels
        sl = sub.logits.float()
        loss1 = ce(sl.reshape(-1, sl.shape[-1]), cid[:, 1:].reshape(-1))
    return loss0, loss1, int(codec_mask.sum())


def save_checkpoint(init_dir: Path, out_dir: Path, model, spk, speaker_name: str, lora: bool, dtype=torch.bfloat16):
    from safetensors.torch import save_file
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in init_dir.iterdir():  # tokenizer files, speech_tokenizer/ (hard links: one copy on disk)
        if f.name in ("model.safetensors", "config.json") or f.name.startswith("."):
            continue
        d = out_dir / f.name
        if f.is_dir():
            shutil.copytree(f, d, copy_function=os.link, dirs_exist_ok=True)
        elif not d.exists():
            shutil.copy2(f, d)
    cfg = json.loads((init_dir / "config.json").read_text(encoding="utf-8"))
    cfg["tts_model_type"] = "custom_voice"
    tc = cfg.setdefault("talker_config", {})
    tc["spk_id"] = {speaker_name: SPK_ROW}
    tc["spk_is_dialect"] = {speaker_name: False}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    m = model.merge_and_unload() if lora else model
    sd = {k: v.detach().to("cpu", dtype) for k, v in m.state_dict().items() if not k.startswith("speaker_encoder")}
    sd["talker.model.codec_embedding.weight"][SPK_ROW] = spk.detach().to("cpu", dtype)
    save_file(sd, str(out_dir / "model.safetensors"))
    return out_dir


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
    ap.add_argument("--spk-clips", type=int, default=64, help="train clips averaged into the speaker vector")
    ap.add_argument("--speaker-name", default="ft_speaker")
    ap.add_argument("--lora-r", type=int, default=0)
    ap.add_argument("--lora-alpha", type=int, default=0)
    ap.add_argument("--save-every-epoch", action="store_true")
    ap.add_argument("--save-final", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = torch.device(a.device)
    load_dtype = torch.bfloat16 if a.precision == "bf16" else torch.float32
    amp = torch.bfloat16 if a.precision == "fp32-autocast" else None
    t_load = time.time()
    q = Qwen3TTSModel.from_pretrained(str(a.init_model), dtype=load_dtype, attn_implementation="sdpa")
    model = q.model.to(dev)
    config = AutoConfig.from_pretrained(str(a.init_model))
    for p in model.speaker_encoder.parameters():
        p.requires_grad_(False)
    if getattr(model, "speech_tokenizer", None) is not None and isinstance(model.speech_tokenizer, torch.nn.Module):
        for p in model.speech_tokenizer.parameters():
            p.requires_grad_(False)
    t_load = time.time() - t_load

    rows = [json.loads(l) for l in a.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    val = [json.loads(l) for l in a.val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()] if a.val_jsonl else []

    # fixed speaker vector: mean x-vector over spk-clips train clips (speaker encoder in FP32, no grad)
    with torch.no_grad():
        pick = random.Random(a.seed).sample(rows, min(a.spk_clips, len(rows)))
        vecs = []
        for r in pick:
            m = mels(sf.read(r["wav"], dtype="float32")[0]).to(dev, load_dtype)
            vecs.append(model.speaker_encoder(m).float())
        spk = torch.cat(vecs).mean(0)
    trainable = model
    if a.lora_r:
        from peft import LoraConfig, get_peft_model
        tgt = r"talker\.(model|code_predictor\.model)\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
        trainable = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha or 2 * a.lora_r,
                                                     target_modules=tgt, lora_dropout=0.0))
    params = [p for p in trainable.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)

    ds = CodesDataset(rows, q.processor, config)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, collate_fn=ds.collate_fn,
                                     generator=torch.Generator().manual_seed(a.seed))
    vds = CodesDataset(val, q.processor, config) if val else None
    total = a.epochs * math.ceil(len(dl) / a.accum)
    if a.max_steps:
        total = min(total, a.max_steps)
    def lr_at(s):
        if a.warmup and s < a.warmup:
            return (s + 1) / a.warmup
        if a.cosine_min > 0:
            p = min(1.0, (s - a.warmup) / max(1, total - a.warmup))
            return a.cosine_min + (1 - a.cosine_min) * 0.5 * (1 + math.cos(math.pi * p))
        return 1.0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    logf = open(a.log, "a", encoding="utf-8") if a.log else None

    def log(d):
        d = {"t": round(time.time(), 1), **d}
        print(json.dumps(d), flush=True)
        if logf:
            logf.write(json.dumps(d) + "\n")
            logf.flush()

    log({"event": "start", "precision": a.precision, "batch": a.batch, "accum": a.accum, "lr": a.lr,
         "lora_r": a.lora_r, "trainable_params": n_train, "train_clips": len(rows), "val_clips": len(val),
         "steps_planned": total, "load_s": round(t_load, 1), "mem_mb": mem_mb()})

    def evaluate():
        if not vds:
            return None
        trainable.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(vds), a.batch):
                b = vds.collate_fn([vds[j] for j in range(i, min(i + a.batch, len(vds)))])
                l0, l1, nf = compute_loss(model, b, spk, dev, amp)
                tot += float(l0 + 0.3 * l1) * nf
                n += nf
        trainable.train()
        return tot / max(1, n)

    trainable.train()
    step, peak_drv = 0, 0
    t_prev = time.time()
    frames = 0
    done = False
    for ep in range(a.epochs):
        for i, b in enumerate(dl):
            l0, l1, nf = compute_loss(model, b, spk, dev, amp)
            loss = l0 + 0.3 * l1
            (loss / a.accum).backward()
            frames += nf
            if (i + 1) % a.accum:
                continue
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if dev.type == "mps":
                torch.mps.synchronize()
            step += 1
            now = time.time()
            drv, cur = mem_mb()
            peak_drv = max(peak_drv, drv or 0)
            log({"step": step, "epoch": ep, "loss": round(float(loss), 4), "loss_c0": round(float(l0), 4),
                 "loss_sub": round(float(l1), 4), "lr": sched.get_last_lr()[0], "grad_norm": round(float(gn), 3), "step_s": round(now - t_prev, 3),
                 "frames": frames, "frames_per_s": round(frames / (now - t_prev), 1), "mps_driver_mb": drv,
                 "mps_alloc_mb": cur})
            t_prev, frames = now, 0
            if a.max_steps and step >= a.max_steps:
                done = True
                break
        vl = evaluate()
        if vl is not None:
            log({"event": "val", "epoch": ep, "step": step, "val_loss": round(vl, 4)})
        if a.save_every_epoch or (a.save_final and (done or ep == a.epochs - 1)):
            t = time.time()
            d = save_checkpoint(a.init_model, a.out / f"checkpoint-epoch-{ep}", trainable, spk, a.speaker_name,
                                bool(a.lora_r))
            log({"event": "save", "dir": str(d), "save_s": round(time.time() - t, 1)})
        if done:
            break
    log({"event": "end", "steps": step, "peak_mps_driver_mb": peak_drv})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

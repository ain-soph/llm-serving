#!/usr/bin/env python3
"""Teacher-forced CE of the STOCK Qwen3-TTS Base model on real clips under the upstream finetune alignment vs the fixed
one (train.py). The alignment that matches generation gives the low CE on an untrained model; a misaligned target
gives a high one. Forward passes only (no training).

  check_alignment.py --init-model DIR --codes CODES.jsonl [--n 8] [--device cpu|mps]
Prints one JSON line of mean CE per variant (no text).
"""
import argparse
import json
import random
import sys
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train  # noqa: E402  (CodesDataset, mels, upstream path setup)
from transformers import AutoConfig  # noqa: E402
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel  # noqa: E402

ce = torch.nn.functional.cross_entropy


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", required=True)
    ap.add_argument("--codes", required=True, type=Path)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    q = Qwen3TTSModel.from_pretrained(a.init_model, dtype=torch.float32, attn_implementation="sdpa")
    model = q.model.to(dev).eval()
    cfg = AutoConfig.from_pretrained(a.init_model)
    rows = [json.loads(l) for l in a.codes.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = random.Random(0).sample(rows, min(a.n, len(rows)))
    ds = train.CodesDataset(rows, q.processor, cfg)
    t = model.talker
    same_dim = t.model.text_embedding.weight.shape[1] == t.model.codec_embedding.weight.shape[1]
    acc = {}

    def add(k, v):
        acc.setdefault(k, []).append(float(v))

    with torch.no_grad():
        for i, r in enumerate(rows):
            b = ds.collate_fn([ds[i]])
            # speaker vector of the clip itself (zero-shot clone conditioning, as the Base model is used)
            spk = model.speaker_encoder(train.mels(sf.read(r["wav"], dtype="float32")[0]).to(dev)).float()[0]
            ids, cids = b["input_ids"].to(dev), b["codec_ids"].to(dev)
            tm, cem = b["text_embedding_mask"].to(dev), b["codec_embedding_mask"].to(dev)
            am, lab, cm = b["attention_mask"].to(dev), b["codec_0_labels"].to(dev), b["codec_mask"].to(dev)
            for proj in ([True, False] if same_dim else [True]):
                te = t.model.text_embedding(ids[:, :, 0])
                x = (t.text_projection(te) if proj else te) * tm
                c = t.model.codec_embedding(ids[:, :, 1]) * cem
                c[:, 6, :] = spk
                x = x + c
                for j in range(1, 16):
                    x = x + t.code_predictor.get_input_embeddings()[j - 1](cids[:, :, j]) * cm.unsqueeze(-1)
                out = t(inputs_embeds=x, attention_mask=am, output_hidden_states=True)
                lg = out.logits.float()
                tag = "proj" if proj else "noproj"
                # fixed: logits at p -> label at p+1
                add(f"talker_shift1_{tag}", ce(lg[0, :-1], lab[0, 1:], ignore_index=-100))
                # upstream: inputs[:-1], labels[1:], then ForCausalLMLoss shifts again -> logits at p -> label p+2
                add(f"talker_shift2_upstream_{tag}", ce(lg[0, :-2], lab[0, 2:], ignore_index=-100))
                if not proj:
                    continue
                h = out.hidden_states[0][-1]
                cid = cids[cm]
                for hname, hs in (("hidden_p-1_fixed", h[:, :-1][cm[:, 1:]]), ("hidden_p_upstream", h[cm])):
                    sub_in = [hs.unsqueeze(1), t.get_input_embeddings()(cid[:, :1])]
                    sub_in += [t.code_predictor.get_input_embeddings()[j - 1](cid[:, j:j + 1]) for j in range(1, 15)]
                    sl = t.code_predictor.forward_finetune(inputs_embeds=torch.cat(sub_in, 1), labels=None).logits.float()
                    add(f"sub_{hname}_labels_direct", ce(sl.reshape(-1, sl.shape[-1]), cid[:, 1:].reshape(-1)))
                    # upstream ForCausalLMLoss on the 15 heads: head i scored against codebook i+2
                    add(f"sub_{hname}_labels_shifted_upstream",
                        ce(sl[:, :-1].reshape(-1, sl.shape[-1]), cid[:, 2:].reshape(-1)))
    print(json.dumps({"model": a.init_model, "clips": len(rows), "device": a.device,
                      **{k: round(sum(v) / len(v), 3) for k, v in acc.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

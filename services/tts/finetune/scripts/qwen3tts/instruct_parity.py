#!/usr/bin/env python3
"""Instruct-path parity (lead 14): the trainer's layout (train.CodesDataset with a row `instruct`) vs upstream
inference (Qwen3TTSModel.generate_custom_voice, non_streaming_mode=True, the layout the trainer uses) on a stock
CustomVoice checkpoint with a preset speaker, fp32 on CPU.

Per case (no instruction / short / long):
  1. capture upstream's talker prefill (talker.generate is replaced by a capture that stops generation);
  2. extend it teacher-forced with F frames as the generation loop feeds them (sum of the 16 codebook embeddings +
     the trailing text hidden, = tts_pad in non-streaming mode);
  3. build the training embeddings for the same text/codes/instruction exactly as compute_loss does;
  4. compare: prefill length, embeddings (max |diff|), talker logits at every position (max |diff|), and the
     codebook-0 CE of the inference logits vs train.compute_loss's loss_c0 on the same targets.
  5. KV-cached decode (prefill with use_cache, then one frame per step) == the full forward's logits;
  6. talker hidden states at the codec positions (the sub-talker's input) match; n1 == frames.
Batch checks: [none, short, long] in one training batch (pad_multiple 32) == each row alone, on the default and the
sync-free / causal-no-mask / no-kv-cache loss paths; upstream's LEFT-padded batched prefill == each single prefill;
an instruction changes the first codec logits; gradients reach the active speaker row only (other preset rows 0).
Not covered here: the MLX serving path (checked by the q8 parity gate at deploy).
Prints one JSON line per check and a summary (no text content). Exit 1 if any check fails.

  instruct_parity.py --model DIR --codes CODES.jsonl [--speaker vivian] [--frames 24]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train  # noqa: E402
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel  # noqa: E402
from transformers import AutoConfig  # noqa: E402

TEXT = "今天天气很好，我们一起去公园散步吧。"
CASES = [("none", None), ("short", "说得慢一点"),
         ("long", "用非常开心、兴奋的语气，语速稍微快一点，声音大一点，句尾上扬地说这句话")]
EMB_TOL, LOGIT_TOL, CE_TOL = 1e-5, 1e-3, 1e-4


class Captured(Exception):
    pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--codes", required=True, type=Path, help="any prep codes JSONL; the first row's codes are used")
    ap.add_argument("--speaker", default="vivian")
    ap.add_argument("--frames", type=int, default=24)
    a = ap.parse_args(argv)
    torch.manual_seed(0)
    q = Qwen3TTSModel.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa")
    model = q.model.to("cpu").eval()
    cfg = AutoConfig.from_pretrained(a.model)
    t = model.talker
    spk_row = cfg.talker_config.spk_id[a.speaker]
    row0 = json.loads(a.codes.read_text(encoding="utf-8").splitlines()[0])
    codes = row0["audio_codes"][:a.frames]
    F = len(codes)
    cap = {}

    def capture(**kw):
        cap.update(kw)
        raise Captured

    t.generate = capture
    ok_all = True
    first_logits, singles = {}, {}
    for name, ins in CASES:
        cap.clear()
        try:
            q.generate_custom_voice(text=TEXT, speaker=a.speaker, language="auto", instruct=ins,
                                    non_streaming_mode=True)
        except Captured:
            pass
        pre = cap["inputs_embeds"]                                  # [1, P, d]
        P = pre.shape[1]
        with torch.no_grad():
            c = torch.tensor(codes, dtype=torch.long)               # [F, 16]
            frame = t.get_input_embeddings()(c[:, :1]).squeeze(1)
            for i in range(1, 16):
                frame = frame + t.code_predictor.get_input_embeddings()[i - 1](c[:, i])
            trail = cap["tts_pad_embed"].reshape(1, -1)               # non-streaming: trailing text = tts_pad
            x_inf = torch.cat([pre, (frame + trail).unsqueeze(0)], dim=1)   # [1, P + F, d]

            row = {"text": TEXT, "audio_codes": codes, **({"instruct": ins} if ins else {})}
            ds = train.CodesDataset([row], q.processor, cfg, pad_multiple=1, spk_row=spk_row)
            batch = ds.collate_fn([ds[0]])
            ids = batch["input_ids"]
            x = t.text_projection(t.model.text_embedding(ids[:, :, 0])) * batch["text_embedding_mask"]
            x = x + t.model.codec_embedding(ids[:, :, 1]) * batch["codec_embedding_mask"]
            for i in range(1, 16):
                x = x + t.code_predictor.get_input_embeddings()[i - 1](batch["codec_ids"][:, :, i]) \
                    * batch["codec_mask"].unsqueeze(-1)
            n_valid = int(batch["attention_mask"].sum())
            first_frame = int(batch["codec_mask"][0].nonzero()[0])
            x_tr = x[:, :P + F]
            emb_diff = float((x_tr - x_inf).abs().max())
            lg_inf = t(inputs_embeds=x_inf, output_hidden_states=False).logits.float()
            lg_tr = t(inputs_embeds=x[:, :n_valid], output_hidden_states=False).logits.float()
            logit_diff = float((lg_tr[:, :P + F] - lg_inf).abs().max())
            targets = torch.cat([c[:, 0], torch.tensor([cfg.talker_config.codec_eos_token_id])])
            ce_inf = float(torch.nn.functional.cross_entropy(lg_inf[0, P - 1:P + F], targets))
            l0, _, n0, _ = train.compute_loss(model, batch, torch.device("cpu"), None, reduction="mean")
            hid_tr = t(inputs_embeds=x[:, :n_valid], output_hidden_states=True).hidden_states[0][-1]
            hid_inf = t(inputs_embeds=x_inf, output_hidden_states=True).hidden_states[0][-1]
            hid_diff = float((hid_tr[:, P - 1:P + F] - hid_inf[:, P - 1:P + F]).abs().max())
            kv_diff = None
            try:
                # Teacher-forced KV-cached decode with generate()'s own position logic: the prefill goes through
                # talker.forward with an attention mask (sets rope_deltas, cache_position 0..P-1); each decode step
                # then uses position = cache_position + rope_deltas (talker.forward's generate branch, which samples
                # the sub-codebooks itself, so the step runs the inner model + codec_head on the known frame embed).
                t.rope_deltas = None
                o = t(inputs_embeds=x_inf[:, :P], attention_mask=torch.ones(1, P, dtype=torch.long), use_cache=True,
                      cache_position=torch.arange(P))
                steps, past = [o.logits[:, -1:]], o.past_key_values
                for k in range(F):
                    cp = torch.tensor([P + k])
                    pos = (torch.arange(1).view(1, -1) + cp[0] + t.rope_deltas).unsqueeze(0).expand(3, -1, -1)
                    om = t.model(inputs_embeds=x_inf[:, P + k:P + k + 1], attention_mask=torch.ones(1, P + k + 1,
                                 dtype=torch.long), position_ids=pos, past_key_values=past, use_cache=True,
                                 cache_position=cp)
                    steps.append(t.codec_head(om.last_hidden_state))
                    past = om.past_key_values
                kv_diff = float((torch.cat(steps, 1).float() - lg_inf[:, P - 1:P + F]).abs().max())
            except Exception as e:  # noqa: BLE001 - report, do not hide
                kv_diff = f"error {type(e).__name__}: {e}"[:200]
            _, _, _, n1 = train.compute_loss(model, batch, torch.device("cpu"), None, reduction="mean")
        first_logits[name] = lg_inf[0, P - 1]
        res = {"case": name, "instruct_tokens": 0 if ds[0]["instruct_ids"] is None else int(ds[0]["instruct_ids"].shape[1]),
               "prefill_inf": P, "first_frame_train": first_frame, "frames": F, "n0_train": n0,
               "emb_maxdiff": emb_diff, "logit_maxdiff": logit_diff, "ce0_inf": round(ce_inf, 6),
               "ce0_train": round(float(l0), 6), "hidden_maxdiff": hid_diff, "kv_decode_maxdiff": kv_diff, "n1": n1}
        res["pass"] = bool(first_frame == P and n0 == F + 1 and n1 == F and emb_diff <= EMB_TOL
                           and logit_diff <= LOGIT_TOL and hid_diff <= LOGIT_TOL and abs(ce_inf - float(l0)) <= CE_TOL
                           and isinstance(kv_diff, float) and kv_diff <= LOGIT_TOL)
        singles[name] = (pre, ds, row)
        ok_all &= res["pass"]
        print(json.dumps(res), flush=True)
    # ---- batch checks
    names = [n for n, _ in CASES]
    rows = [singles[n][2] for n in names]
    ds = train.CodesDataset(rows, q.processor, cfg, pad_multiple=32, spk_row=spk_row)
    batch = ds.collate_fn([ds[i] for i in range(len(rows))])
    with torch.no_grad():
        ref = [train.compute_loss(model, singles[n][1].collate_fn([singles[n][1][0]]), torch.device("cpu"), None,
                                  reduction="sum") for n in names]
        tot = [sum(float(r[k]) for r in ref) for k in (0, 1)]
        paths = {}
        for label, kw in (("default", {}), ("fast", {"sync_free": True, "causal_no_mask": True, "no_kv_cache": True})):
            l0, l1, n0, n1 = train.compute_loss(model, batch, torch.device("cpu"), None, reduction="sum", **kw)
            paths[label] = {"l0_rel": abs(float(l0) - tot[0]) / tot[0], "l1_rel": abs(float(l1) - tot[1]) / tot[1],
                            "n0": n0, "n1": n1}
        ok_b = all(v["l0_rel"] <= 1e-5 and v["l1_rel"] <= 1e-5 and v["n0"] == 3 * (F + 1) and v["n1"] == 3 * F
                   for v in paths.values())
        print(json.dumps({"check": "train batch [none, short, long] == singles", **paths, "pass": ok_b}))
        cap.clear()
        try:
            q.generate_custom_voice(text=[TEXT] * 3, speaker=[a.speaker] * 3, language=["auto"] * 3,
                                    instruct=[ins or "" for _, ins in CASES], non_streaming_mode=True)
        except Captured:
            pass
        emb, am = cap["inputs_embeds"], cap["attention_mask"]
        lp = []
        for i, n in enumerate(names):
            pre = singles[n][0]
            pad = emb.shape[1] - pre.shape[1]
            lp.append(float((emb[i, pad:] - pre[0]).abs().max()) if int(am[i, :pad].sum()) == 0 else float("inf"))
        ok_l = max(lp) <= EMB_TOL
        print(json.dumps({"check": "left-padded batched prefill == singles", "maxdiff": lp, "pass": ok_l}))
        eff = float((first_logits["short"] - first_logits["none"]).abs().max())
        ok_e = eff > 1e-3
        print(json.dumps({"check": "instruction changes the first codec logits", "maxdiff": eff, "pass": ok_e}))
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        l0, l1, _, _ = train.compute_loss(model, batch, torch.device("cpu"), None, reduction="mean")
        (l0 + 0.3 * l1).backward()
    g = t.model.codec_embedding.weight.grad
    others = [r for r in cfg.talker_config.spk_id.values() if r != spk_row]
    ok_g = bool(g[spk_row].abs().sum() > 0 and all(float(g[r].abs().sum()) == 0.0 for r in others))
    print(json.dumps({"check": "speaker-row gradient isolation", "active_row_grad": float(g[spk_row].abs().sum()),
                      "other_preset_rows_grad": [float(g[r].abs().sum()) for r in others], "pass": ok_g}))
    ok_all &= ok_b and ok_l and ok_e and ok_g
    print(json.dumps({"parity": "PASS" if ok_all else "FAIL"}))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())

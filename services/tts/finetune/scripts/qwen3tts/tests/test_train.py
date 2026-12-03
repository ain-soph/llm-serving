"""Synthetic CPU-only unit tests for services/tts/finetune/scripts/qwen3tts/train.py."""
import contextlib
import copy
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train  # noqa: E402


TEXT_VOCAB = 64
CODEC_VOCAB = 3072
SUB_VOCAB = 64
HIDDEN = 16


def make_mock_config():
    talker_cfg = types.SimpleNamespace(
        vocab_size=CODEC_VOCAB,
        hidden_size=HIDDEN,
        text_vocab_size=TEXT_VOCAB,
        text_hidden_size=HIDDEN,
        num_code_groups=16,
        codec_nothink_id=2990,
        codec_think_bos_id=2991,
        codec_think_eos_id=2992,
        codec_pad_id=2993,
        codec_bos_id=2994,
        codec_eos_token_id=2995,
    )
    return types.SimpleNamespace(
        tts_model_type="base",
        tts_pad_token_id=6,
        tts_bos_token_id=7,
        tts_eos_token_id=8,
        talker_config=talker_cfg,
    )


class MockProcessor:
    """Deterministic character tokenizer producing length >= 9 so text_ids[:, :-5] has >= 4 tokens."""

    def __call__(self, text, return_tensors="pt", padding=True):
        body_len = max(1, len(text.splitlines()[1]) if "\n" in text else len(text))
        body = [10 + ((ord(ch) + i) % 50) for i, ch in enumerate(text[:body_len])]
        ids = [1, 2, 3] + body + [4, 5, 1, 2, 3]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


class MockSelfAttention(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dim)
        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device)).unsqueeze(0)
        if attention_mask is not None:
            valid_k = attention_mask.bool().unsqueeze(1)
            mask = causal & valid_k
        else:
            mask = causal.expand(bsz, -1, -1)
        scores = scores.float().masked_fill(~mask, -1e9)
        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        return self.o_proj(torch.matmul(probs, v))


class MockMLP(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.up_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.down_proj = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MockLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = MockSelfAttention(hidden)
        self.post_attention_layernorm = nn.LayerNorm(hidden)
        self.mlp = MockMLP(hidden)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), attention_mask=attention_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class MockCodePredictorModel(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.codec_embedding = nn.ModuleList([nn.Embedding(SUB_VOCAB, hidden) for _ in range(15)])
        self.layers = nn.ModuleList([MockLayer(hidden)])
        self.norm = nn.LayerNorm(hidden)

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        x = inputs_embeds
        for layer in self.layers:
            x = layer(x, attention_mask=None)
        return self.norm(x)


class MockCodePredictor(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.model = MockCodePredictorModel(hidden)
        self.lm_head = nn.ModuleList([nn.Linear(hidden, SUB_VOCAB, bias=False) for _ in range(15)])

    def get_input_embeddings(self):
        return self.model.codec_embedding

    def forward_finetune(self, inputs_embeds: torch.Tensor, labels=None, use_cache=None):
        h = self.model(inputs_embeds=inputs_embeds)
        logits = torch.stack([self.lm_head[i - 1](h[:, i]) for i in range(1, 16)], dim=1)
        return types.SimpleNamespace(logits=logits, loss=None)


class MockTalkerModel(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.text_embedding = nn.Embedding(TEXT_VOCAB, hidden)
        self.codec_embedding = nn.Embedding(CODEC_VOCAB, hidden)
        self.layers = nn.ModuleList([MockLayer(hidden)])
        self.norm = nn.LayerNorm(hidden)


class MockTalker(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.model = MockTalkerModel(hidden)
        self.text_projection = nn.Linear(hidden, hidden, bias=True)
        self.codec_head = nn.Linear(hidden, CODEC_VOCAB, bias=False)
        self.code_predictor = MockCodePredictor(hidden)

    def get_input_embeddings(self):
        return self.model.codec_embedding

    def forward(self, inputs_embeds: torch.Tensor, attention_mask=None, output_hidden_states: bool = True, use_cache=None):
        x = inputs_embeds
        for layer in self.layers_iter():
            x = layer(x, attention_mask=attention_mask)
        x = self.model.norm(x)
        logits = self.codec_head(x)
        return types.SimpleNamespace(logits=logits, hidden_states=((x,), None))

    def layers_iter(self):
        return self.model.layers


class MockSpeakerEncoder(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(128, hidden)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.proj(mel.mean(dim=1))


class MockQwen3TTSModel(nn.Module):
    def __init__(self, *, with_speaker_encoder: bool = True, with_speech_tokenizer: bool = False):
        super().__init__()
        self.talker = MockTalker(HIDDEN)
        self.speaker_encoder = MockSpeakerEncoder(HIDDEN) if with_speaker_encoder else None
        self.speech_tokenizer = nn.Linear(4, 4) if with_speech_tokenizer else None


def write_synthetic_init_dir(init_dir: Path, config) -> None:
    init_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = {
        "tts_model_type": config.tts_model_type,
        "tts_pad_token_id": config.tts_pad_token_id,
        "tts_bos_token_id": config.tts_bos_token_id,
        "tts_eos_token_id": config.tts_eos_token_id,
        "talker_config": {
            "vocab_size": config.talker_config.vocab_size,
            "hidden_size": config.talker_config.hidden_size,
            "text_vocab_size": config.talker_config.text_vocab_size,
            "text_hidden_size": config.talker_config.text_hidden_size,
            "num_code_groups": config.talker_config.num_code_groups,
            "codec_nothink_id": config.talker_config.codec_nothink_id,
            "codec_think_bos_id": config.talker_config.codec_think_bos_id,
            "codec_think_eos_id": config.talker_config.codec_think_eos_id,
            "codec_pad_id": config.talker_config.codec_pad_id,
            "codec_bos_id": config.talker_config.codec_bos_id,
            "codec_eos_token_id": config.talker_config.codec_eos_token_id,
        },
    }
    (init_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    (init_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    st_dir = init_dir / "speech_tokenizer"
    st_dir.mkdir(exist_ok=True)
    (st_dir / "config.json").write_text("{}", encoding="utf-8")


def write_synthetic_wav(path: Path, freq_hz: float, amp: float = 0.25, n_samples: int = 4800) -> Path:
    t = np.arange(n_samples, dtype=np.float32) / 24000.0
    wav = amp * np.sin(2.0 * math.pi * freq_hz * t).astype(np.float32)
    sf.write(str(path), wav, 24000, subtype="FLOAT")
    return path


def make_synthetic_rows(tmp_path: Path, lengths: list[int], *, nick_flags: list[bool] | None = None) -> list[dict]:
    rows = []
    texts = ["hello", "你好", "hello world", "你好世界", "hi", "test clip", "synthetic"]
    for i, n_frames in enumerate(lengths):
        wav = write_synthetic_wav(tmp_path / f"clip_{i}.wav", freq_hz=220.0 + 40.0 * i)
        codes = [[((i * 7 + f + c) % 40) + 1 for c in range(16)] for f in range(n_frames)]
        row = {
            "clip_id": f"clip_{i}",
            "wav": str(wav),
            "text": texts[i % len(texts)],
            "audio_codes": codes,
            "n_frames": n_frames,
            "has_nick": bool(nick_flags[i]) if nick_flags is not None else False,
        }
        rows.append(row)
    return rows


class OracleCodePredictor(nn.Module):
    """Deterministic oracle: maps talker hidden[0] (one-hot frame c0) at slot 0 to codebook j = (c0 + j) % 32."""

    def __init__(self):
        super().__init__()
        self.codec_emb = nn.ModuleList([nn.Embedding(SUB_VOCAB, 32) for _ in range(15)])
        with torch.no_grad():
            for emb in self.codec_emb:
                emb.weight.zero_()

    def get_input_embeddings(self):
        return self.codec_emb

    def forward_finetune(self, inputs_embeds: torch.Tensor, labels=None, use_cache=None):
        # inputs_embeds[:, 0, :] carries the one-hot c0 indicator from the talker hidden state at p - 1.
        base_c0 = inputs_embeds[:, 0, :32].argmax(dim=-1)  # (N,)
        logits = torch.full((inputs_embeds.shape[0], 15, SUB_VOCAB), -100.0, dtype=torch.float32)
        batch_idx = torch.arange(inputs_embeds.shape[0])
        for j in range(1, 16):
            target = (base_c0 + j) % 32
            logits[batch_idx, j - 1, target] = 100.0
        return types.SimpleNamespace(logits=logits, loss=None)


class OracleTalker(nn.Module):
    """Causal Markov oracle for codec sequence bos(2994) -> 5 -> 6 -> 7 -> 8 -> eos(2995)."""

    def __init__(self, config):
        super().__init__()
        self.cfg = config.talker_config
        self.model = nn.Module()
        self.model.text_embedding = nn.Embedding(TEXT_VOCAB, 32)
        self.model.codec_embedding = nn.Embedding(CODEC_VOCAB, 32)
        with torch.no_grad():
            self.model.text_embedding.weight.zero_()
            self.model.codec_embedding.weight.zero_()
            # Encode identity of bos and Markov states 5, 6, 7, 8 directly into embeddings.
            self.model.codec_embedding.weight[self.cfg.codec_bos_id, 0] = 1.0
            for c0 in (5, 6, 7, 8):
                self.model.codec_embedding.weight[c0, c0] = 1.0
        self.text_projection = nn.Identity()
        self.code_predictor = OracleCodePredictor()

    def get_input_embeddings(self):
        return self.model.codec_embedding

    def forward(self, inputs_embeds: torch.Tensor, attention_mask=None, output_hidden_states: bool = True, use_cache=None):
        # Causal rule using only inputs_embeds[:, p, :] (no label access):
        #   bos(dim 0) -> predict c0=5; c0=5 -> 6; c0=6 -> 7; c0=7 -> 8; c0=8 -> eos.
        bsz, seq_len, _ = inputs_embeds.shape
        logits = torch.full((bsz, seq_len, CODEC_VOCAB), -100.0, dtype=torch.float32)
        hidden = torch.zeros((bsz, seq_len, 32), dtype=torch.float32)
        for b in range(bsz):
            for p in range(seq_len):
                if attention_mask is not None and attention_mask[b, p] == 0:
                    continue
                vec = inputs_embeds[b, p]
                if vec[0] > 0.5:
                    next_c0 = 5
                elif vec[5] > 0.5:
                    next_c0 = 6
                elif vec[6] > 0.5:
                    next_c0 = 7
                elif vec[7] > 0.5:
                    next_c0 = 8
                elif vec[8] > 0.5:
                    next_c0 = self.cfg.codec_eos_token_id
                else:
                    next_c0 = self.cfg.codec_pad_id
                logits[b, p, next_c0] = 100.0
                if next_c0 < 32:
                    hidden[b, p, next_c0] = 1.0
                else:
                    hidden[b, p, 31] = 1.0
        return types.SimpleNamespace(logits=logits, hidden_states=((hidden,), None))


class OracleAlignmentModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.talker = OracleTalker(config)
        self.speaker_encoder = None


class TestQwen3TTSTrainer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.cfg = make_mock_config()
        self.proc = MockProcessor()

    def test_alignment_oracle_fixed_vs_bugs(self):
        model = OracleAlignmentModel(self.cfg)
        codes = [[c0] + [(c0 + j) % 32 for j in range(1, 16)] for c0 in (5, 6, 7, 8)]
        ds = train.CodesDataset(
            [{"text": "hello", "audio_codes": codes}],
            self.proc,
            self.cfg,
            pad_multiple=1,
        )
        batch = ds.collate_fn([ds[0]])

        l0, l1, n0, n1 = train.compute_loss(model, batch, torch.device("cpu"), None, reduction="mean")
        self.assertEqual(n0, 5)
        self.assertEqual(n1, 4)
        self.assertLess(float(l0), 1e-6)
        self.assertLess(float(l1), 1e-6)

        # Verify buggy variants fail with large CE on the exact same oracle output.
        with torch.no_grad():
            t = model.talker
            ids = batch["input_ids"]
            cids = batch["codec_ids"]
            am = batch["attention_mask"]
            labels = batch["codec_0_labels"]
            cm = batch["codec_mask"]
            x = t.text_projection(t.model.text_embedding(ids[:, :, 0])) * batch["text_embedding_mask"]
            x = x + t.model.codec_embedding(ids[:, :, 1]) * batch["codec_embedding_mask"]
            out = t(inputs_embeds=x, attention_mask=am, output_hidden_states=True)
            lg = out.logits.float()

            # Bug A: double-shifted talker (upstream logits[:-2] vs labels[2:])
            double_shift_ce = F.cross_entropy(
                lg[:, :-2].reshape(-1, lg.shape[-1]),
                labels[:, 2:].reshape(-1),
                ignore_index=-100,
            )
            self.assertGreater(float(double_shift_ce), 5.0)

            # Bug B: leaked-hidden sub-talker (upstream h[codec_mask] instead of h[:, :-1][codec_mask[:, 1:]])
            h = out.hidden_states[0][-1]
            cid = cids[cm]
            sub_leaked = t.code_predictor.forward_finetune(inputs_embeds=h[cm].unsqueeze(1))
            leaked_ce = F.cross_entropy(sub_leaked.logits.reshape(-1, SUB_VOCAB), cid[:, 1:].reshape(-1))
            self.assertGreater(float(leaked_ce), 5.0)

            # Bug C: double-shifted sub-talker labels (upstream sl[:, :-1] vs cid[:, 2:])
            th_fixed = h[:, :-1][cm[:, 1:]]
            sub_fixed = t.code_predictor.forward_finetune(inputs_embeds=th_fixed.unsqueeze(1))
            sub_double_shift_ce = F.cross_entropy(
                sub_fixed.logits[:, :-1].reshape(-1, SUB_VOCAB),
                cid[:, 2:].reshape(-1),
            )
            self.assertGreater(float(sub_double_shift_ce), 5.0)

    def test_grad_accum_remainder_equivalence_and_no_epoch_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_synthetic_rows(Path(tmp), [3, 18, 5, 29, 7, 11, 21])
            ds = train.CodesDataset(rows, self.proc, self.cfg)
            sampler = train.LengthBucketBatchSampler(ds.sample_lengths(), batch_size=2, seed=7)

            for accum in (3, 2):
                torch.manual_seed(11)
                model_acc = MockQwen3TTSModel(with_speaker_encoder=False)
                model_ref = copy.deepcopy(model_acc)
                dev = torch.device("cpu")

                epoch_batches = sampler.batches_for_epoch(0)
                self.assertEqual(len(epoch_batches), 4)  # N=7, bs=2 -> [2,2,2,1]

                step_count = 0
                for start in range(0, len(epoch_batches), accum):
                    group_batches = epoch_batches[start:start + accum]
                    group_indices = [idx for b in group_batches for idx in b]
                    micro_batches = [ds.collate_fn([ds[idx] for idx in b]) for b in group_batches]
                    full_batch = ds.collate_fn([ds[idx] for idx in group_indices])

                    model_acc.zero_grad(set_to_none=True)
                    model_ref.zero_grad(set_to_none=True)

                    acc_loss, acc_l0, acc_l1, frames = train.accumulate_step(model_acc, micro_batches, dev, None)
                    ref_l0, ref_l1, _n0, ref_n1 = train.compute_loss(model_ref, full_batch, dev, None, reduction="mean")
                    (ref_l0 + 0.3 * ref_l1).backward()

                    self.assertEqual(frames, ref_n1)
                    self.assertAlmostEqual(acc_l0, float(ref_l0.detach()), delta=1e-5)
                    self.assertAlmostEqual(acc_l1, float(ref_l1.detach()), delta=1e-5)
                    self.assertAlmostEqual(acc_loss, float((ref_l0 + 0.3 * ref_l1).detach()), delta=1e-5)

                    for (n_a, p_a), (n_r, p_r) in zip(model_acc.named_parameters(), model_ref.named_parameters()):
                        self.assertEqual(n_a, n_r)
                        if p_r.grad is None:
                            self.assertIsNone(p_a.grad)
                        else:
                            max_diff = float((p_a.grad - p_r.grad).abs().max())
                            self.assertLess(max_diff, 1e-5, msg=f"grad mismatch on {n_a} (accum={accum}, step={step_count})")

                    step_count += 1
                self.assertEqual(step_count, math.ceil(len(epoch_batches) / accum))

            # Verify no gradient leaks across epoch boundary: epoch 0 remainder is flushed, epoch 1 starts fresh.
            with tempfile.TemporaryDirectory() as run_tmp:
                run_dir = Path(run_tmp)
                init_dir = run_dir / "init"
                write_synthetic_init_dir(init_dir, self.cfg)
                train_jsonl = run_dir / "train.jsonl"
                train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                log_path = run_dir / "train.jsonl.log"

                def _fake_from_pretrained(*args, **kwargs):
                    torch.manual_seed(123)
                    return types.SimpleNamespace(
                        model=MockQwen3TTSModel(with_speaker_encoder=True),
                        processor=self.proc,
                    )

                with mock.patch.object(train.Qwen3TTSModel, "from_pretrained", side_effect=_fake_from_pretrained), \
                     mock.patch.object(train.AutoConfig, "from_pretrained", return_value=self.cfg):
                    rc = train.main([
                        "--init-model", str(init_dir),
                        "--train-jsonl", str(train_jsonl),
                        "--out", str(run_dir / "out"),
                        "--log", str(log_path),
                        "--device", "cpu",
                        "--precision", "fp32",
                        "--batch", "2",
                        "--accum", "3",
                        "--epochs", "2",
                        "--seed", "7",
                    ])
                self.assertEqual(rc, train.EXIT_COMPLETE)
                events = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                step_events = [e for e in events if "step" in e and "event" not in e]
                self.assertEqual(len(step_events), 4)  # 2 steps in epoch 1 (flush tail), 2 steps in epoch 2
                self.assertEqual([e["epoch"] for e in step_events], [1, 1, 2, 2])
                self.assertEqual([e["frames"] for e in step_events], [
                    sum(rows[i]["n_frames"] for b in sampler.batches_for_epoch(0)[:3] for i in b),
                    sum(rows[i]["n_frames"] for b in sampler.batches_for_epoch(0)[3:] for i in b),
                    sum(rows[i]["n_frames"] for b in sampler.batches_for_epoch(1)[:3] for i in b),
                    sum(rows[i]["n_frames"] for b in sampler.batches_for_epoch(1)[3:] for i in b),
                ])

    def test_speed_flags_match_default_path(self):
        """--host-sync / --no-kv-cache / --causal-no-mask / --log-every change no numbers beyond rounding."""
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_synthetic_rows(Path(tmp), [3, 18, 5, 29, 7, 11, 21])
            ds = train.CodesDataset(rows, self.proc, self.cfg)
            dev = torch.device("cpu")
            batch = ds.collate_fn([ds[i] for i in (1, 3, 5)])
            torch.manual_seed(5)
            m_a = MockQwen3TTSModel(with_speaker_encoder=False)
            m_b = copy.deepcopy(m_a)
            ra = train.compute_loss(m_a, batch, dev, None, reduction="sum")
            rb = train.compute_loss(m_b, batch, dev, None, reduction="sum", sync_free=True)
            self.assertEqual(ra[2:], rb[2:])
            self.assertEqual(float(ra[0]), float(rb[0]))
            self.assertEqual(float(ra[1]), float(rb[1]))
            (ra[0] + 0.3 * ra[1]).backward()
            (rb[0] + 0.3 * rb[1]).backward()
            for (n, pa), (_, pb) in zip(m_a.named_parameters(), m_b.named_parameters()):
                if pa.grad is None:
                    self.assertIsNone(pb.grad, n)
                else:
                    self.assertTrue(torch.equal(pa.grad, pb.grad), n)

            m_c = copy.deepcopy(m_a)
            m_c.zero_grad(set_to_none=True)
            rc = train.compute_loss(m_c, batch, dev, None, reduction="sum", sync_free=True, no_kv_cache=True,
                                    causal_no_mask=True)
            self.assertEqual(ra[2:], rc[2:])
            self.assertAlmostEqual(float(ra[0]), float(rc[0]), delta=1e-4)
            self.assertAlmostEqual(float(ra[1]), float(rc[1]), delta=1e-4)
            (rc[0] + 0.3 * rc[1]).backward()
            for (n, pa), (_, pc) in zip(m_a.named_parameters(), m_c.named_parameters()):
                if pa.grad is not None:
                    self.assertTrue(torch.allclose(pa.grad, pc.grad, rtol=1e-4, atol=1e-6), n)

            micro = [ds.collate_fn([ds[i] for i in (0, 2)]), ds.collate_fn([ds[i] for i in (4, 6)])]
            m_a.zero_grad(set_to_none=True)
            m_b.zero_grad(set_to_none=True)
            la = train.accumulate_step(m_a, micro, dev, None)
            lb = train.accumulate_step(m_b, micro, dev, None, sync_free=True)
            self.assertEqual(la[3], lb[3])
            for x, y in zip(la[:3], lb[:3]):
                self.assertAlmostEqual(x, float(y), delta=1e-6)
            m_b.zero_grad(set_to_none=True)
            lc = train.accumulate_step(m_b, micro, dev, None, sync_free=True, lazy=False)
            self.assertEqual(la[3], lc[3])
            for x, y in zip(la[:3], lc[:3]):
                self.assertIsInstance(y, float)
                self.assertAlmostEqual(x, y, delta=1e-6)

            run_dir = Path(tmp) / "runs"
            init_dir = run_dir / "init"
            write_synthetic_init_dir(init_dir, self.cfg)
            train_jsonl = run_dir / "train.jsonl"
            train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            finals, logs = {}, {}
            variants = {
                "default": [],
                "lean": ["--host-sync", "per-micro", "--no-kv-cache", "--causal-no-mask"],
                "lazy": ["--host-sync", "per-step", "--no-kv-cache", "--causal-no-mask", "--log-every", "2"],
            }
            for name, extra in variants.items():
                made = []

                def _fake_from_pretrained(*args, **kwargs):
                    torch.manual_seed(123)
                    made.append(MockQwen3TTSModel(with_speaker_encoder=True))
                    return types.SimpleNamespace(model=made[-1], processor=self.proc)

                log_path = run_dir / f"{name}.log"
                with mock.patch.object(train.Qwen3TTSModel, "from_pretrained", side_effect=_fake_from_pretrained), \
                     mock.patch.object(train.AutoConfig, "from_pretrained", return_value=self.cfg):
                    rc = train.main([
                        "--init-model", str(init_dir), "--train-jsonl", str(train_jsonl),
                        "--out", str(run_dir / name), "--log", str(log_path), "--device", "cpu",
                        "--precision", "fp32", "--batch", "2", "--accum", "2", "--epochs", "2", "--seed", "7",
                        "--lr", "1e-3", *extra,
                    ])
                self.assertEqual(rc, train.EXIT_COMPLETE)
                finals[name] = {n: p.detach().clone() for n, p in made[-1].named_parameters()}
                logs[name] = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines()
                              if '"step_s"' in l]
            self.assertEqual(len(logs["default"]), 4)
            self.assertEqual(len(logs["lean"]), 4)
            self.assertEqual([e["step"] for e in logs["lazy"]], [2, 4])
            for a, b in zip(logs["default"], logs["lean"]):
                self.assertAlmostEqual(a["loss"], b["loss"], delta=1e-5)
                self.assertAlmostEqual(a["grad_norm"], b["grad_norm"], delta=1e-3)
                self.assertEqual(a["frames"], b["frames"])
            for name in ("lean", "lazy"):
                for n, ref in finals["default"].items():
                    diff = float((finals[name][n] - ref).abs().max())
                    self.assertLess(diff, 1e-6, msg=f"{name}: {n}")

    def test_causal_no_mask_attention_scope(self):
        """--causal-no-mask: real HF causal mask is skipped only inside the talker forward; left padding is refused."""
        from transformers import AttentionInterface
        from transformers.masking_utils import create_causal_mask

        from transformers import PretrainedConfig

        cfg = PretrainedConfig()
        cfg._attn_implementation = "sdpa"
        layer = types.SimpleNamespace(self_attn=types.SimpleNamespace(config=cfg))
        talker = types.SimpleNamespace(model=types.SimpleNamespace(config=cfg, layers=[layer, layer]))
        with train._talker_causal_no_mask(talker, True):
            self.assertEqual(cfg._attn_implementation, train._NOMASK_ATTN)
            self.assertIn(train._NOMASK_ATTN, AttentionInterface._global_mapping)
        self.assertEqual(cfg._attn_implementation, "sdpa")
        with self.assertRaises(RuntimeError):
            with train._talker_causal_no_mask(talker, True):
                raise RuntimeError("boom")
        self.assertEqual(cfg._attn_implementation, "sdpa")
        with train._talker_causal_no_mask(talker, False):
            self.assertEqual(cfg._attn_implementation, "sdpa")
        # the registered name makes transformers skip mask creation even with position_ids and no cache
        hf = PretrainedConfig()
        hf._attn_implementation_internal = train._NOMASK_ATTN
        x = torch.zeros(2, 5, 4)
        m = create_causal_mask(config=hf, input_embeds=x, attention_mask=None, cache_position=torch.arange(5),
                               past_key_values=None, position_ids=torch.arange(5)[None].expand(2, -1))
        self.assertIsNone(m)

        with tempfile.TemporaryDirectory() as tmp:
            rows = make_synthetic_rows(Path(tmp), [3, 18, 5])
            ds = train.CodesDataset(rows, self.proc, self.cfg)
            batch = ds.collate_fn([ds[i] for i in (0, 1, 2)])
            batch["attention_mask"] = batch["attention_mask"].flip(1)  # left padding
            with self.assertRaises(ValueError):
                train.compute_loss(MockQwen3TTSModel(with_speaker_encoder=False), batch, torch.device("cpu"), None,
                                   reduction="sum", causal_no_mask=True)

    def test_lora_save_every_epoch_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            init_dir = tmp_path / "init"
            write_synthetic_init_dir(init_dir, self.cfg)
            rows = make_synthetic_rows(tmp_path, [4, 6])
            ds = train.CodesDataset(rows, self.proc, self.cfg)
            batch = ds.collate_fn([ds[0], ds[1]])

            torch.manual_seed(0)
            model = MockQwen3TTSModel(with_speaker_encoder=True)
            train.prepare_model_for_training(model, "fp32-autocast")
            trainable = train.apply_lora(model, lora_r=4, lora_alpha=8)
            base_keys = sorted(
                k for k in MockQwen3TTSModel(with_speaker_encoder=False).state_dict().keys()
                if not k.startswith("speaker_encoder")
            )

            groups = train.build_param_groups(trainable, 0.01)
            self.assertEqual(len(groups), 2)
            self.assertIn(
                id(trainable.get_base_model().talker.model.codec_embedding.weight),
                {id(p) for p in groups[1]["params"]},
            )
            opt = torch.optim.AdamW(groups, lr=1e-2)
            for ep in (1, 2):
                opt.zero_grad(set_to_none=True)
                l0, l1, _, _ = train.compute_loss(trainable, batch, torch.device("cpu"), torch.bfloat16)
                (l0 + 0.3 * l1).backward()
                if ep == 1:
                    row_grad = trainable.get_base_model().talker.model.codec_embedding.weight.grad[train.SPK_ROW]
                    self.assertGreater(float(row_grad.abs().sum()), 0.0)
                opt.step()

                ckpt_dir = tmp_path / f"checkpoint-epoch-{ep}"
                train.save_checkpoint(init_dir, ckpt_dir, trainable, "test_speaker", lora=True, dtype=torch.bfloat16)

                saved = load_file(str(ckpt_dir / "model.safetensors"))
                self.assertEqual(sorted(saved.keys()), base_keys)
                self.assertFalse(any(".lora_" in k or ".base_layer." in k or k.startswith("base_model.") for k in saved))

                ref_merged = copy.deepcopy(trainable).merge_and_unload()
                ref_sd = {
                    k: v.detach().to("cpu", torch.bfloat16)
                    for k, v in ref_merged.state_dict().items()
                    if not k.startswith("speaker_encoder")
                }
                for k in ref_sd:
                    self.assertTrue(torch.equal(saved[k], ref_sd[k]), msg=f"mismatch at epoch {ep} key {k}")

                # Adapters must remain unmerged and trainable after save_checkpoint.
                self.assertFalse(any(getattr(m, "merged", False) for m in trainable.modules()))
                lora_params = [p for n, p in trainable.named_parameters() if "lora_" in n]
                self.assertTrue(lora_params and all(p.requires_grad for p in lora_params))
                if ep == 1:
                    ep1_lora_b = [p.detach().clone() for n, p in trainable.named_parameters() if "lora_B" in n]
                else:
                    ep2_lora_b = [p.detach().clone() for n, p in trainable.named_parameters() if "lora_B" in n]
                    self.assertTrue(any(not torch.equal(a, b) for a, b in zip(ep1_lora_b, ep2_lora_b)))

    def test_param_groups_text_emb_bf16_row3000_and_speaker_init(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            init_dir = tmp_path / "init"
            write_synthetic_init_dir(init_dir, self.cfg)
            rows = make_synthetic_rows(tmp_path, [4, 5, 6])

            # 1) speaker_encoder present + spk_clips=0 averages ALL train clips + fp32-autocast bf16 text_embedding
            torch.manual_seed(0)
            model = MockQwen3TTSModel(with_speaker_encoder=True, with_speech_tokenizer=True)
            train.prepare_model_for_training(model, "fp32-autocast")
            self.assertEqual(model.talker.model.text_embedding.weight.dtype, torch.bfloat16)
            self.assertFalse(model.talker.model.text_embedding.weight.requires_grad)
            self.assertTrue(all(not p.requires_grad for p in model.speaker_encoder.parameters()))
            self.assertTrue(all(not p.requires_grad for p in model.speech_tokenizer.parameters()))

            groups = train.build_param_groups(model, weight_decay=0.01)
            self.assertEqual(len(groups), 2)
            decay_params, no_decay_params = groups[0]["params"], groups[1]["params"]
            self.assertEqual(groups[0]["weight_decay"], 0.01)
            self.assertEqual(groups[1]["weight_decay"], 0.0)
            no_decay_ids = {id(p) for p in no_decay_params}
            decay_ids = {id(p) for p in decay_params}
            self.assertNotIn(id(model.talker.model.text_embedding.weight), no_decay_ids | decay_ids)
            self.assertIn(id(model.talker.model.codec_embedding.weight), no_decay_ids)
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim < 2 or name == "talker.model.codec_embedding.weight":
                    self.assertIn(id(p), no_decay_ids, msg=f"{name} should have wd=0.0")
                else:
                    self.assertIn(id(p), decay_ids, msg=f"{name} should have wd=0.01")

            spk_init = train.init_speaker_row(model, rows, torch.device("cpu"), spk_clips=0, seed=0)
            with torch.no_grad():
                expected_vecs = [model.speaker_encoder(train.mels(sf.read(r["wav"], dtype="float32")[0])).float() for r in rows]
                expected_mean = torch.cat(expected_vecs, dim=0).mean(0)
            self.assertTrue(torch.allclose(spk_init, expected_mean, atol=1e-6))
            self.assertEqual(model.talker.model.codec_embedding.weight.dtype, torch.float32)

            # Sampling option (--spk-clips 2) differs from full-train mean when clips differ
            spk_sampled = train.init_speaker_row(model, rows, torch.device("cpu"), spk_clips=2, seed=0)
            self.assertFalse(torch.allclose(spk_sampled, expected_mean, atol=1e-6))
            # Restore full-train mean for the remainder of the test
            train.init_speaker_row(model, rows, torch.device("cpu"), spk_clips=0, seed=0)

            # Verify row 3000 receives gradient, updates on step, and is saved without overwrite.
            ds = train.CodesDataset(rows[:2], self.proc, self.cfg)
            batch = ds.collate_fn([ds[0], ds[1]])
            opt = torch.optim.AdamW(groups, lr=1e-2)
            l0, l1, _, _ = train.compute_loss(model, batch, torch.device("cpu"), torch.bfloat16)
            (l0 + 0.3 * l1).backward()
            row_grad = model.talker.model.codec_embedding.weight.grad[train.SPK_ROW].detach().clone()
            self.assertGreater(float(row_grad.abs().sum()), 0.0)
            row_before = model.talker.model.codec_embedding.weight[train.SPK_ROW].detach().clone()
            opt.step()
            row_after = model.talker.model.codec_embedding.weight[train.SPK_ROW].detach().clone()
            self.assertFalse(torch.allclose(row_before, row_after))

            ckpt_dir = tmp_path / "ckpt_row3000"
            train.save_checkpoint(init_dir, ckpt_dir, model, "test_speaker", lora=False, dtype=torch.bfloat16)
            saved = load_file(str(ckpt_dir / "model.safetensors"))
            self.assertTrue(torch.equal(saved["talker.model.codec_embedding.weight"][train.SPK_ROW], row_after.to(torch.bfloat16)))
            cfg_saved = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_saved["tts_model_type"], "custom_voice")
            self.assertEqual(cfg_saved["talker_config"]["spk_id"], {"test_speaker": train.SPK_ROW})

            # 2) speaker_encoder=None guards and works with --spk-init-row and --spk-embed-path (.npy & .pt)
            no_enc = MockQwen3TTSModel(with_speaker_encoder=False)
            with self.assertRaises(ValueError):
                train.init_speaker_row(no_enc, rows, torch.device("cpu"))

            train.init_speaker_row(no_enc, rows, torch.device("cpu"), spk_init_row=42)
            self.assertTrue(
                torch.equal(no_enc.talker.model.codec_embedding.weight[train.SPK_ROW],
                            no_enc.talker.model.codec_embedding.weight[42])
            )

            vec = np.linspace(-0.5, 0.5, HIDDEN, dtype=np.float32)
            npy_path = tmp_path / "spk.npy"
            np.save(npy_path, vec)
            train.init_speaker_row(no_enc, rows, torch.device("cpu"), spk_embed_path=npy_path)
            self.assertTrue(torch.allclose(no_enc.talker.model.codec_embedding.weight[train.SPK_ROW], torch.from_numpy(vec)))

            pt_path = tmp_path / "spk.pt"
            torch.save(torch.from_numpy(vec * 2.0), pt_path)
            train.init_speaker_row(no_enc, rows, torch.device("cpu"), spk_embed_path=pt_path)
            self.assertTrue(torch.allclose(no_enc.talker.model.codec_embedding.weight[train.SPK_ROW], torch.from_numpy(vec * 2.0)))

    def test_resume_mid_epoch_and_epoch_boundary_and_deadlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            init_dir = tmp_path / "init"
            write_synthetic_init_dir(init_dir, self.cfg)
            rows = make_synthetic_rows(tmp_path, [4, 6, 8, 5, 7, 9, 10])
            (tmp_path / "val").mkdir(exist_ok=True)
            val_rows = make_synthetic_rows(tmp_path / "val", [5, 7])

            train_jsonl = tmp_path / "train.jsonl"
            val_jsonl = tmp_path / "val.jsonl"
            train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            val_jsonl.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")

            def _fake_from_pretrained(*args, **kwargs):
                torch.manual_seed(999)
                return types.SimpleNamespace(
                    model=MockQwen3TTSModel(with_speaker_encoder=True),
                    processor=self.proc,
                )

            def _step_records(log_file: Path) -> list[dict]:
                return [
                    json.loads(l)
                    for l in log_file.read_text(encoding="utf-8").splitlines()
                    if l.strip() and "step" in json.loads(l) and "event" not in json.loads(l)
                ]

            # 1) Uninterrupted 2-epoch baseline (N=7, bs=2, accum=2 -> 2 steps/epoch, 4 total steps)
            base_log = tmp_path / "base.jsonl"
            base_out = tmp_path / "base_out"
            with mock.patch.object(train.Qwen3TTSModel, "from_pretrained", side_effect=_fake_from_pretrained), \
                 mock.patch.object(train.AutoConfig, "from_pretrained", return_value=self.cfg):
                rc = train.main([
                    "--init-model", str(init_dir),
                    "--train-jsonl", str(train_jsonl),
                    "--val-jsonl", str(val_jsonl),
                    "--out", str(base_out),
                    "--log", str(base_log),
                    "--device", "cpu",
                    "--precision", "fp32",
                    "--batch", "2",
                    "--accum", "2",
                    "--lr", "1e-3",
                    "--warmup", "2",
                    "--cosine-min", "0.1",
                    "--epochs", "2",
                    "--save-epochs", "1,2",
                    "--seed", "5",
                ])
            self.assertEqual(rc, train.EXIT_COMPLETE)
            base_steps = _step_records(base_log)
            self.assertEqual(len(base_steps), 4)
            self.assertTrue((base_out / "checkpoint-epoch-1" / "model.safetensors").is_file())
            self.assertTrue((base_out / "checkpoint-epoch-2" / "model.safetensors").is_file())

            # 2) Mid-epoch interrupt after step 1, then resume to completion
            mid_resume = tmp_path / "mid_resume"
            mid_log = tmp_path / "mid.jsonl"
            mid_out = tmp_path / "mid_out"
            clock = {"t": 1000.0}

            def _fake_now_mid():
                clock["t"] += 1.0
                return clock["t"]

            # Deadline chosen so remaining_s < 300 right after step 1 finishes
            env = {**os.environ, "GPU_LOCK_DEADLINE_EPOCH_S": "1250"}
            with mock.patch.dict(os.environ, env, clear=False), \
                 mock.patch.object(train, "_now", side_effect=_fake_now_mid), \
                 mock.patch.object(train.Qwen3TTSModel, "from_pretrained", side_effect=_fake_from_pretrained), \
                 mock.patch.object(train.AutoConfig, "from_pretrained", return_value=self.cfg):
                rc1 = train.main([
                    "--init-model", str(init_dir),
                    "--train-jsonl", str(train_jsonl),
                    "--val-jsonl", str(val_jsonl),
                    "--out", str(mid_out),
                    "--log", str(mid_log),
                    "--device", "cpu",
                    "--precision", "fp32",
                    "--batch", "2",
                    "--accum", "2",
                    "--lr", "1e-3",
                    "--warmup", "2",
                    "--cosine-min", "0.1",
                    "--epochs", "2",
                    "--save-epochs", "1,2",
                    "--resume", str(mid_resume),
                    "--deadline-margin-s", "300",
                    "--seed", "5",
                ])
            self.assertEqual(rc1, train.EXIT_DEADLINE)
            self.assertTrue((mid_resume / "state.pt").is_file())
            self.assertEqual([p.name for p in tmp_path.glob(".mid_resume.*")], [])
            self.assertEqual(len(_step_records(mid_log)), 1)

            # Resume without deadline -> completes steps 2..4, exits 10
            clean_env = {k: v for k, v in os.environ.items() if k != "GPU_LOCK_DEADLINE_EPOCH_S"}
            with mock.patch.dict(os.environ, clean_env, clear=True), \
                 mock.patch.object(train.Qwen3TTSModel, "from_pretrained", side_effect=_fake_from_pretrained), \
                 mock.patch.object(train.AutoConfig, "from_pretrained", return_value=self.cfg):
                rc2 = train.main([
                    "--init-model", str(init_dir),
                    "--train-jsonl", str(train_jsonl),
                    "--val-jsonl", str(val_jsonl),
                    "--out", str(mid_out),
                    "--log", str(mid_log),
                    "--device", "cpu",
                    "--precision", "fp32",
                    "--batch", "2",
                    "--accum", "2",
                    "--lr", "1e-3",
                    "--warmup", "2",
                    "--cosine-min", "0.1",
                    "--epochs", "2",
                    "--save-epochs", "1,2",
                    "--resume", str(mid_resume),
                    "--seed", "5",
                ])
            self.assertEqual(rc2, train.EXIT_COMPLETE)
            self.assertTrue(train.is_resume_finished(mid_resume))
            self.assertFalse((mid_resume / "state.pt").exists())

            mid_steps = _step_records(mid_log)
            self.assertEqual(len(mid_steps), 4)
            for bs, ms in zip(base_steps, mid_steps):
                self.assertEqual(bs["step"], ms["step"])
                self.assertAlmostEqual(bs["loss"], ms["loss"], delta=1e-5)
                self.assertAlmostEqual(bs["lr"], ms["lr"], delta=1e-12)

            # 3) Running --resume on a finished state exits 10 immediately without loading the model
            with mock.patch.object(train.Qwen3TTSModel, "from_pretrained", side_effect=AssertionError("should not load")):
                rc_done = train.main([
                    "--init-model", str(init_dir),
                    "--train-jsonl", str(train_jsonl),
                    "--out", str(mid_out),
                    "--resume", str(mid_resume),
                ])
            self.assertEqual(rc_done, train.EXIT_COMPLETE)

            # 4) Epoch-boundary interrupt (before_val after step 2) then resume
            ep_resume = tmp_path / "ep_resume"
            ep_log = tmp_path / "ep.jsonl"
            ep_out = tmp_path / "ep_out"
            ep_clock = {"t": 1000.0, "steps": 0}
            orig_acc_step = train.accumulate_step

            def _counting_acc_step(*args, **kwargs):
                ep_clock["steps"] += 1
                res = orig_acc_step(*args, **kwargs)
                if ep_clock["steps"] >= 2:
                    ep_clock["t"] = 1250.0
                return res

            ep_env = {**os.environ, "GPU_LOCK_DEADLINE_EPOCH_S": "1500"}
            with mock.patch.dict(os.environ, ep_env, clear=False), \
                 mock.patch.object(train, "_now", side_effect=lambda: ep_clock["t"]), \
                 mock.patch.object(train, "accumulate_step", side_effect=_counting_acc_step), \
                 mock.patch.object(train.Qwen3TTSModel, "from_pretrained", side_effect=_fake_from_pretrained), \
                 mock.patch.object(train.AutoConfig, "from_pretrained", return_value=self.cfg):
                rc_ep1 = train.main([
                    "--init-model", str(init_dir),
                    "--train-jsonl", str(train_jsonl),
                    "--val-jsonl", str(val_jsonl),
                    "--out", str(ep_out),
                    "--log", str(ep_log),
                    "--device", "cpu",
                    "--precision", "fp32",
                    "--batch", "2",
                    "--accum", "2",
                    "--lr", "1e-3",
                    "--warmup", "2",
                    "--cosine-min", "0.1",
                    "--epochs", "2",
                    "--save-epochs", "1,2",
                    "--resume", str(ep_resume),
                    "--deadline-margin-s", "300",
                    "--seed", "5",
                ])
            self.assertEqual(rc_ep1, train.EXIT_DEADLINE)
            ep_events1 = [json.loads(l) for l in ep_log.read_text(encoding="utf-8").splitlines() if l.strip()]
            deadline_ev = [e for e in ep_events1 if e.get("event") == "deadline_exit"][0]
            self.assertEqual(deadline_ev["reason"], "before_val")
            self.assertEqual(deadline_ev["step"], 2)

            with mock.patch.dict(os.environ, clean_env, clear=True), \
                 mock.patch.object(train.Qwen3TTSModel, "from_pretrained", side_effect=_fake_from_pretrained), \
                 mock.patch.object(train.AutoConfig, "from_pretrained", return_value=self.cfg):
                rc_ep2 = train.main([
                    "--init-model", str(init_dir),
                    "--train-jsonl", str(train_jsonl),
                    "--val-jsonl", str(val_jsonl),
                    "--out", str(ep_out),
                    "--log", str(ep_log),
                    "--device", "cpu",
                    "--precision", "fp32",
                    "--batch", "2",
                    "--accum", "2",
                    "--lr", "1e-3",
                    "--warmup", "2",
                    "--cosine-min", "0.1",
                    "--epochs", "2",
                    "--save-epochs", "1,2",
                    "--resume", str(ep_resume),
                    "--seed", "5",
                ])
            self.assertEqual(rc_ep2, train.EXIT_COMPLETE)
            ep_steps = _step_records(ep_log)
            self.assertEqual(len(ep_steps), 4)
            for bs, es in zip(base_steps, ep_steps):
                self.assertAlmostEqual(bs["loss"], es["loss"], delta=1e-5)
                self.assertAlmostEqual(bs["lr"], es["lr"], delta=1e-12)

    def test_bucket_sampler_determinism_and_longest_first(self):
        lengths = [12, 95, 34, 88, 15, 40, 102, 19, 99, 25]
        s1 = train.LengthBucketBatchSampler(lengths, batch_size=3, seed=42, longest_first=False)
        s2 = train.LengthBucketBatchSampler(lengths, batch_size=3, seed=42, longest_first=False)
        s3 = train.LengthBucketBatchSampler(lengths, batch_size=3, seed=99, longest_first=False)

        self.assertEqual(s1.batches_for_epoch(0), s2.batches_for_epoch(0))
        self.assertEqual(s1.batches_for_epoch(1), s2.batches_for_epoch(1))
        self.assertNotEqual(s1.batches_for_epoch(0), s1.batches_for_epoch(1))
        self.assertNotEqual(s1.batches_for_epoch(0), s3.batches_for_epoch(0))

        # Check all indices appear exactly once
        flat = [i for b in s1.batches_for_epoch(0) for i in b]
        self.assertEqual(sorted(flat), list(range(len(lengths))))

        # Longest-first places the 3 longest items (102->idx6, 99->idx8, 95->idx1) in batch 0 of epoch 0
        lf = train.LengthBucketBatchSampler(lengths, batch_size=3, seed=42, longest_first=True)
        b0 = lf.batches_for_epoch(0)[0]
        self.assertEqual(set(b0), {6, 8, 1})

    def test_padding_multiple_of_32_and_spk_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Construct items whose unpadded collated lengths hit non-multiples and exact multiple 32.
            rows = make_synthetic_rows(Path(tmp), [5, 19, 24])
            ds = train.CodesDataset(rows, self.proc, self.cfg, pad_multiple=32)

            b_short = ds.collate_fn([ds[0]])
            self.assertEqual(b_short["input_ids"].shape[1] % 32, 0)
            self.assertEqual(b_short["input_ids"].shape[1], 32)
            self.assertEqual(int(b_short["input_ids"][0, 6, 1]), train.SPK_ROW)
            self.assertTrue(bool(b_short["codec_embedding_mask"][0, 6, 0]))

            unpadded_len = ds.sample_lengths()[0]
            self.assertLess(unpadded_len, 32)
            self.assertTrue(torch.all(b_short["attention_mask"][0, unpadded_len:] == 0))
            self.assertTrue(torch.all(b_short["codec_0_labels"][0, unpadded_len:] == -100))
            self.assertFalse(bool(b_short["text_embedding_mask"][0, unpadded_len:].any()))
            self.assertFalse(bool(b_short["codec_embedding_mask"][0, unpadded_len:].any()))
            self.assertFalse(bool(b_short["codec_mask"][0, unpadded_len:].any()))

            # Check exact multiple of 32 is not over-padded to 64
            exact_text = "hi"
            exact_tlen = self.proc(f"<|im_start|>assistant\n{exact_text}<|im_end|>\n<|im_start|>assistant\n")["input_ids"].shape[1] - 5
            needed_codes = 32 - exact_tlen - 8
            exact_row = make_synthetic_rows(Path(tmp), [needed_codes])[0]
            exact_row["text"] = exact_text
            ds_exact = train.CodesDataset([exact_row], self.proc, self.cfg, pad_multiple=32)
            b_exact = ds_exact.collate_fn([ds_exact[0]])
            self.assertEqual(b_exact["input_ids"].shape[1], 32)

            # Longer batch pads to 64
            b_long = ds.collate_fn([ds[2]])
            self.assertEqual(b_long["input_ids"].shape[1], 64)

    def test_nick_oversample_counts_and_save_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            init_dir = tmp_path / "init"
            write_synthetic_init_dir(init_dir, self.cfg)
            rows = make_synthetic_rows(tmp_path, [4, 5, 6], nick_flags=[True, False, True])
            (tmp_path / "val").mkdir(exist_ok=True)
            val_rows = make_synthetic_rows(tmp_path / "val", [4, 5], nick_flags=[True, False])

            expanded = train.expand_nick_oversample(rows, 3)
            self.assertEqual(len(expanded), 7)  # 3 + 1 + 3
            self.assertEqual(sum(1 for r in expanded if r["clip_id"] == "clip_0"), 3)
            self.assertEqual(sum(1 for r in expanded if r["clip_id"] == "clip_1"), 1)
            self.assertEqual(sum(1 for r in expanded if r["clip_id"] == "clip_2"), 3)

            train_jsonl = tmp_path / "train.jsonl"
            val_jsonl = tmp_path / "val.jsonl"
            train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            val_jsonl.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")
            out_dir = tmp_path / "out"
            log_path = tmp_path / "run.jsonl"

            def _fake_from_pretrained(*args, **kwargs):
                torch.manual_seed(0)
                return types.SimpleNamespace(
                    model=MockQwen3TTSModel(with_speaker_encoder=True),
                    processor=self.proc,
                )

            with mock.patch.object(train.Qwen3TTSModel, "from_pretrained", side_effect=_fake_from_pretrained), \
                 mock.patch.object(train.AutoConfig, "from_pretrained", return_value=self.cfg):
                rc = train.main([
                    "--init-model", str(init_dir),
                    "--train-jsonl", str(train_jsonl),
                    "--val-jsonl", str(val_jsonl),
                    "--out", str(out_dir),
                    "--log", str(log_path),
                    "--device", "cpu",
                    "--precision", "fp32",
                    "--batch", "2",
                    "--accum", "1",
                    "--epochs", "4",
                    "--save-epochs", "2,4",
                    "--nick-oversample", "3",
                ])
            self.assertEqual(rc, train.EXIT_COMPLETE)

            events = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            start_ev = [e for e in events if e.get("event") == "start"][0]
            self.assertEqual(start_ev["train_clips"], 3)
            self.assertEqual(start_ev["train_clips_effective"], 7)
            self.assertEqual(start_ev["val_clips"], 2)  # val never oversampled

            val_events = [e for e in events if e.get("event") == "val"]
            self.assertEqual([e["epoch"] for e in val_events], [1, 2, 3, 4])

            save_events = [e for e in events if e.get("event") == "save"]
            self.assertEqual([e["epoch"] for e in save_events], [2, 4])
            self.assertFalse((out_dir / "checkpoint-epoch-1").exists())
            self.assertTrue((out_dir / "checkpoint-epoch-2" / "model.safetensors").is_file())
            self.assertFalse((out_dir / "checkpoint-epoch-3").exists())
            self.assertTrue((out_dir / "checkpoint-epoch-4" / "model.safetensors").is_file())


    def test_stop_after_epoch_equals_full_run_prefix(self):
        """--stop-after-epoch 2 on a 4-epoch schedule: exit 10 after epoch 2's val + save, no later epochs, resume marked
        finished; the epoch-2 checkpoint and the logged lr/loss of steps 1..k are identical to the full 4-epoch run's."""
        from safetensors.torch import load_file
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            init_dir = tmp_path / "init"
            write_synthetic_init_dir(init_dir, self.cfg)
            rows = make_synthetic_rows(tmp_path, [4, 5, 6, 4], nick_flags=[False, False, True, False])
            (tmp_path / "val").mkdir(exist_ok=True)
            val_rows = make_synthetic_rows(tmp_path / "val", [4, 5], nick_flags=[False, False])
            train_jsonl = tmp_path / "train.jsonl"
            val_jsonl = tmp_path / "val.jsonl"
            train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            val_jsonl.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")

            def _fake_from_pretrained(*args, **kwargs):
                torch.manual_seed(0)
                return types.SimpleNamespace(model=MockQwen3TTSModel(with_speaker_encoder=True), processor=self.proc)

            def run(name, extra):
                out_dir = tmp_path / name
                log_path = tmp_path / f"{name}.jsonl"
                with mock.patch.object(train.Qwen3TTSModel, "from_pretrained", side_effect=_fake_from_pretrained), \
                     mock.patch.object(train.AutoConfig, "from_pretrained", return_value=self.cfg):
                    rc = train.main([
                        "--init-model", str(init_dir), "--train-jsonl", str(train_jsonl), "--val-jsonl", str(val_jsonl),
                        "--out", str(out_dir), "--log", str(log_path), "--device", "cpu", "--precision", "fp32",
                        "--batch", "2", "--accum", "1", "--epochs", "4", "--warmup", "1", "--cosine-min", "0.1",
                        "--lr", "1e-3", "--save-epochs", "1,2,4", "--nick-oversample", "2", "--seed", "3",
                        "--resume", str(out_dir / "resume"), *extra])
                events = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                return rc, out_dir, events

            rc_full, full_dir, ev_full = run("full", [])
            rc_stop, stop_dir, ev_stop = run("stop", ["--stop-after-epoch", "2"])
            self.assertEqual(rc_full, train.EXIT_COMPLETE)
            self.assertEqual(rc_stop, train.EXIT_COMPLETE)
            self.assertEqual([e["epoch"] for e in ev_stop if e.get("event") == "val"], [1, 2])
            self.assertEqual([e["epoch"] for e in ev_stop if e.get("event") == "save"], [1, 2])
            self.assertEqual([e["epoch"] for e in ev_stop if e.get("event") == "stop_after_epoch"], [2])
            self.assertFalse(any(e.get("event") == "resume_save" and e["epoch"] > 2 for e in ev_stop))
            self.assertFalse((stop_dir / "checkpoint-epoch-3").exists())
            self.assertFalse((stop_dir / "checkpoint-epoch-4").exists())
            self.assertTrue(train.is_resume_finished(stop_dir / "resume"))
            self.assertEqual(train.read_resume_meta(stop_dir / "resume")["epoch"], 2)
            self.assertEqual(train.read_resume_meta(full_dir / "resume")["epoch"], 4)
            # identical prefix: same steps, same lr schedule position, same losses, same epoch-2 weights
            steps_stop = [(e["step"], e["lr"], e["loss"]) for e in ev_stop if "step" in e and "lr" in e]
            steps_full = [(e["step"], e["lr"], e["loss"]) for e in ev_full if "step" in e and "lr" in e]
            self.assertGreater(len(steps_stop), 0)
            self.assertEqual(steps_stop, steps_full[:len(steps_stop)])
            self.assertLess(len(steps_stop), len(steps_full))
            a = load_file(str(stop_dir / "checkpoint-epoch-2" / "model.safetensors"))
            b = load_file(str(full_dir / "checkpoint-epoch-2" / "model.safetensors"))
            self.assertEqual(sorted(a), sorted(b))
            for k in a:
                self.assertTrue(torch.equal(a[k], b[k]), k)
            # an out-of-range value is a usage error
            with self.assertRaises(SystemExit):
                train.main(["--init-model", str(init_dir), "--train-jsonl", str(train_jsonl), "--out", str(tmp_path / "x"),
                            "--epochs", "2", "--stop-after-epoch", "3"])

    def test_freeze_text_projection(self):
        """--freeze-text-projection: text_projection is excluded from the optimizer and saved unchanged; everything else
        that trains without the flag still trains; the flag is refused together with LoRA."""
        from safetensors.torch import load_file
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            init_dir = tmp_path / "init"
            write_synthetic_init_dir(init_dir, self.cfg)
            rows = make_synthetic_rows(tmp_path, [4, 5, 6, 4], nick_flags=[False, False, True, False])
            train_jsonl = tmp_path / "train.jsonl"
            train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            def _fake_from_pretrained(*args, **kwargs):
                torch.manual_seed(0)
                return types.SimpleNamespace(model=MockQwen3TTSModel(with_speaker_encoder=True), processor=self.proc)

            torch.manual_seed(0)
            init = {k: v.detach().clone() for k, v in MockQwen3TTSModel(with_speaker_encoder=True).state_dict().items()}

            def run(name, extra):
                out_dir = tmp_path / name
                log_path = tmp_path / f"{name}.jsonl"
                with mock.patch.object(train.Qwen3TTSModel, "from_pretrained", side_effect=_fake_from_pretrained), \
                     mock.patch.object(train.AutoConfig, "from_pretrained", return_value=self.cfg):
                    rc = train.main([
                        "--init-model", str(init_dir), "--train-jsonl", str(train_jsonl),
                        "--out", str(out_dir), "--log", str(log_path), "--device", "cpu", "--precision", "fp32",
                        "--batch", "2", "--accum", "1", "--epochs", "2", "--warmup", "1", "--cosine-min", "0.1",
                        "--lr", "1e-3", "--save-epochs", "2", "--seed", "3", *extra])
                events = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                return rc, load_file(str(out_dir / "checkpoint-epoch-2" / "model.safetensors")), events

            rc_f, ck_f, ev_f = run("frozen", ["--freeze-text-projection"])
            rc_n, ck_n, ev_n = run("normal", [])
            self.assertEqual(rc_f, train.EXIT_COMPLETE)
            self.assertEqual(rc_n, train.EXIT_COMPLETE)
            tp = [k for k in ck_f if ".text_projection." in k]
            self.assertTrue(tp)
            n_tp = sum(init[k].numel() for k in init if ".text_projection." in k)
            start_f = next(e for e in ev_f if e.get("event") == "start")
            start_n = next(e for e in ev_n if e.get("event") == "start")
            self.assertTrue(start_f["freeze_text_projection"])
            self.assertEqual(start_n["trainable_params"] - start_f["trainable_params"], n_tp)
            for k in tp:
                self.assertTrue(torch.equal(ck_f[k], init[k].to(ck_f[k].dtype)), k)
                self.assertFalse(torch.equal(ck_n[k], init[k].to(ck_n[k].dtype)), k)
            moved = [k for k in ck_n if k in init and not torch.equal(ck_n[k], init[k].to(ck_n[k].dtype))]
            self.assertTrue(all(not torch.equal(ck_f[k], init[k].to(ck_f[k].dtype)) for k in moved if k not in tp))
            with self.assertRaises(SystemExit):
                train.main(["--init-model", str(init_dir), "--train-jsonl", str(train_jsonl), "--out", str(tmp_path / "x"),
                            "--lora-r", "4", "--freeze-text-projection"])


class TestInstructPath(unittest.TestCase):
    """Lead 14: optional per-row `instruct` prepended as upstream inference places it (prepend_instruct)."""

    def setUp(self):
        torch.manual_seed(0)
        self.cfg = make_mock_config()
        self.proc = MockProcessor()
        self.codes = [[c0] + [(c0 + j) % 32 for j in range(1, 16)] for c0 in (5, 6, 7, 8)]

    def ds(self, rows):
        return train.CodesDataset(rows, self.proc, self.cfg, pad_multiple=1)

    def test_build_instruct_text_matches_upstream(self):
        from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
        for x in ("快一点", "用温柔的语气说"):
            self.assertEqual(train.build_instruct_text(x), Qwen3TTSModel._build_instruct_text(None, x))

    def test_empty_instruct_is_bit_identical(self):
        a = self.ds([{"text": "hello", "audio_codes": self.codes}])
        b = self.ds([{"text": "hello", "audio_codes": self.codes, "instruct": ""}])
        ba, bb = a.collate_fn([a[0]]), b.collate_fn([b[0]])
        for k in train.INSTRUCT_KEYS:
            self.assertTrue(torch.equal(ba[k], bb[k]), k)

    def test_shifted_layout_and_mixed_batch(self):
        rows = [{"text": "hello", "audio_codes": self.codes},
                {"text": "hello there", "audio_codes": self.codes, "instruct": "slowly"}]
        ds = self.ds(rows)
        plain = self.ds([dict(rows[1], instruct="")])
        ref1 = plain.collate_fn([plain[0]])                       # row 1 without its instruction
        ref0 = ds.collate_fn([ds[0]])                             # row 0 alone
        out = ds.collate_fn([ds[0], ds[1]])
        ins = ds[1]["instruct_ids"]
        n = int(ins.shape[1])
        t1 = int(ref1["attention_mask"][0].sum())
        t0 = int(ref0["attention_mask"][0].sum())
        # row 1: instruction tokens on the text channel only, then the old layout shifted by n
        self.assertTrue(torch.equal(out["input_ids"][1, :n, 0], ins[0]))
        self.assertTrue(bool(out["text_embedding_mask"][1, :n].all()))
        self.assertFalse(bool(out["codec_embedding_mask"][1, :n].any()))
        self.assertFalse(bool(out["codec_mask"][1, :n].any()))
        self.assertTrue(bool((out["codec_0_labels"][1, :n] == -100).all()))
        self.assertTrue(bool((out["input_ids"][1, :n, 1] == 0).all()))
        for k in train.INSTRUCT_KEYS:
            self.assertTrue(torch.equal(out[k][1, n:n + t1], ref1[k][0, :t1]), k)
            self.assertTrue(torch.equal(out[k][0, :t0], ref0[k][0, :t0]), k)   # the plain row is unchanged
        self.assertEqual(int(out["input_ids"][1, 6 + n, 1]), train.SPK_ROW)
        self.assertTrue(bool(out["codec_embedding_mask"][1, 6 + n]))
        # right padding: valid positions contiguous from 0; labels count unchanged
        for i, length in ((0, t0), (1, n + t1)):
            am = out["attention_mask"][i]
            self.assertEqual(int(am.sum()), length)
            self.assertTrue(bool(am[:length].all()))
        self.assertEqual(int((out["codec_0_labels"][1] != -100).sum()), int((ref1["codec_0_labels"][0] != -100).sum()))
        # bucketing length == collated valid length; the buffer is no longer than the longest sample
        self.assertEqual(ds.sample_lengths(), [t0, n + t1])
        self.assertEqual(out["input_ids"].shape[1], max(t0, n + t1))

    def test_per_row_speaker(self):
        ds = self.ds([{"text": "hello", "audio_codes": self.codes, "instruct": "softly", "spk_row": 2985},
                      {"text": "hello", "audio_codes": self.codes}])
        out = ds.collate_fn([ds[0], ds[1]])
        n = int(ds[0]["instruct_ids"].shape[1])
        self.assertEqual((int(out["input_ids"][0, 6 + n, 1]), int(out["input_ids"][1, 6, 1])), (2985, train.SPK_ROW))

    def test_oracle_loss_with_instruct(self):
        model = OracleAlignmentModel(self.cfg)
        ds = self.ds([{"text": "hello", "audio_codes": self.codes, "instruct": "softly"},
                      {"text": "hello", "audio_codes": self.codes}])
        batch = ds.collate_fn([ds[0], ds[1]])
        l0, l1, n0, n1 = train.compute_loss(model, batch, torch.device("cpu"), None, reduction="mean")
        self.assertEqual((n0, n1), (10, 8))
        self.assertLess(float(l0), 1e-6)
        self.assertLess(float(l1), 1e-6)
        for no_mask in (False, True):          # the sync-free / causal-no-mask paths see the same targets
            r = train.compute_loss(model, batch, torch.device("cpu"), None, reduction="mean", sync_free=True,
                                   causal_no_mask=no_mask)
            self.assertEqual((r[2], r[3]), (10, 8))

    def test_keep_preset_speakers_on_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            init_dir = Path(tmp) / "init"
            write_synthetic_init_dir(init_dir, self.cfg)
            cfg = json.loads((init_dir / "config.json").read_text())
            cfg["talker_config"]["spk_id"] = {"vivian": 2990 - 5, "serena": 2990 - 4}
            cfg["talker_config"]["spk_is_dialect"] = {"vivian": False, "serena": False}
            (init_dir / "config.json").write_text(json.dumps(cfg))
            model = MockQwen3TTSModel(with_speaker_encoder=False)
            d = train.save_checkpoint(init_dir, Path(tmp) / "a", model, "ft_speaker", False, keep_preset_speakers=True)
            tc = json.loads((d / "config.json").read_text())["talker_config"]
            self.assertEqual(tc["spk_id"], {"vivian": 2985, "serena": 2986, "ft_speaker": train.SPK_ROW})
            d = train.save_checkpoint(init_dir, Path(tmp) / "b", model, "ft_speaker", False)
            self.assertEqual(json.loads((d / "config.json").read_text())["talker_config"]["spk_id"],
                             {"ft_speaker": train.SPK_ROW})
            cfg["talker_config"]["spk_id"]["bad"] = train.SPK_ROW
            (init_dir / "config.json").write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                train.save_checkpoint(init_dir, Path(tmp) / "c", model, "ft_speaker", False, keep_preset_speakers=True)
            with self.assertRaises(ValueError):
                train.save_checkpoint(init_dir, Path(tmp) / "d", model, "FT_Speaker", False, keep_preset_speakers=True)

    def test_instruct_strip_matches_serving(self):
        a = self.ds([{"text": "hello", "audio_codes": self.codes, "instruct": "slowly"}])
        b = self.ds([{"text": "hello", "audio_codes": self.codes, "instruct": "  slowly \n"}])
        c = self.ds([{"text": "hello", "audio_codes": self.codes, "instruct": "   "}])
        d = self.ds([{"text": "hello", "audio_codes": self.codes}])
        self.assertTrue(torch.equal(a[0]["instruct_ids"], b[0]["instruct_ids"]))
        self.assertIsNone(c[0]["instruct_ids"])
        bc, bd = c.collate_fn([c[0]]), d.collate_fn([d[0]])
        for k in train.INSTRUCT_KEYS:
            self.assertTrue(torch.equal(bc[k], bd[k]), k)

    def test_instruct_choices_per_epoch(self):
        choices = ["slowly", "very slowly please", "take it slow"]
        rows = [{"text": "hello", "audio_codes": self.codes, "instruct_choices": choices} for _ in range(400)]
        ds = train.CodesDataset(rows, self.proc, self.cfg, pad_multiple=1, instruct_dropout=0.25, instruct_seed=2)
        e0 = [ds.instruct_for(i) for i in range(len(rows))]
        frac_none = sum(x is None for x in e0) / len(e0)
        self.assertTrue(0.18 < frac_none < 0.32, frac_none)                      # ~25 % without an instruction
        self.assertEqual({x for x in e0 if x}, set(choices))                     # every paraphrase is used
        ds2 = train.CodesDataset(rows, self.proc, self.cfg, pad_multiple=1, instruct_dropout=0.25, instruct_seed=2)
        self.assertEqual(e0, [ds2.instruct_for(i) for i in range(len(rows))])   # deterministic (resume-safe)
        ds.set_epoch(1)
        e1 = [ds.instruct_for(i) for i in range(len(rows))]
        self.assertNotEqual(e0, e1)                                              # re-drawn per epoch
        ds.set_epoch(0)
        self.assertEqual(e0, [ds.instruct_for(i) for i in range(len(rows))])
        # __getitem__ uses the epoch's pick; the collated layout equals a fixed-instruct row with that pick
        i = next(k for k, x in enumerate(e0) if x)
        fixed = self.ds([{"text": "hello", "audio_codes": self.codes, "instruct": e0[i]}])
        self.assertTrue(torch.equal(ds[i]["instruct_ids"], fixed[0]["instruct_ids"]))
        j = next(k for k, x in enumerate(e0) if x is None)
        self.assertIsNone(ds[j]["instruct_ids"])
        # dropout 0 -> always an instruction; dropout 1 -> never
        all_in = train.CodesDataset(rows[:50], self.proc, self.cfg, instruct_dropout=0.0)
        self.assertTrue(all(all_in.instruct_for(k) for k in range(50)))
        none_in = train.CodesDataset(rows[:50], self.proc, self.cfg, instruct_dropout=1.0)
        self.assertTrue(all(none_in.instruct_for(k) is None for k in range(50)))
        with self.assertRaises(ValueError):
            train.CodesDataset(rows[:1], self.proc, self.cfg, instruct_dropout=1.5)
        bad = train.CodesDataset([{"text": "hello", "audio_codes": self.codes, "instruct_choices": ["ok", ""]}],
                                 self.proc, self.cfg)
        with self.assertRaises(ValueError):
            bad.instruct_for(0)

    def test_instruct_choices_nick_copies_independent(self):
        row = {"text": "hello", "audio_codes": self.codes, "has_nick": True,
               "instruct_choices": [f"variant {k}" for k in range(8)]}
        rows = train.expand_nick_oversample([row] * 10, 4)               # 40 references to ONE dict
        ds = train.CodesDataset(rows, self.proc, self.cfg, instruct_dropout=0.25, instruct_seed=2)
        picks = [ds.instruct_for(i) for i in range(len(rows))]
        self.assertGreater(len(set(picks)), 5)                           # copies draw independently
        self.assertEqual(row["instruct_choices"], [f"variant {k}" for k in range(8)])   # never mutated

    def test_bucket_lengths_ignore_instruct_choices(self):
        base = [{"text": "hello", "audio_codes": self.codes}, {"text": "hello there", "audio_codes": self.codes}]
        with_ch = [dict(r, instruct_choices=["slowly", "a much longer instruction"]) for r in base]
        a = self.ds(base).sample_lengths()
        b = train.CodesDataset(with_ch, self.proc, self.cfg, pad_multiple=1, instruct_dropout=0.25).sample_lengths()
        self.assertEqual(a, b)
        self.assertEqual(train.LengthBucketBatchSampler(a, 1, seed=2).batches_for_epoch(3),
                         train.LengthBucketBatchSampler(b, 1, seed=2).batches_for_epoch(3))

    def test_main_instruct_choices_resume_mid_epoch(self):
        """End to end through main(): per-epoch instruction picks survive a mid-epoch deadline + resume (same losses as
        an uninterrupted run), the instruct_epoch events report the split, and the loss differs from no instructions."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            init_dir = tmp_path / "init"
            write_synthetic_init_dir(init_dir, self.cfg)
            rows = make_synthetic_rows(tmp_path, [4, 6, 8, 5, 7, 9, 10])
            for i, r in enumerate(rows):
                if i != 3:                                   # one row without any instruction data
                    r["instruct_choices"] = ["slowly", f"variant {i}", "a longer instruction text"]
            jl = tmp_path / "train.jsonl"
            jl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            plain = tmp_path / "plain.jsonl"
            plain.write_text("\n".join(json.dumps({k: v for k, v in r.items() if k != "instruct_choices"})
                                       for r in rows) + "\n", encoding="utf-8")

            def fake(*args, **kwargs):
                torch.manual_seed(999)
                return types.SimpleNamespace(model=MockQwen3TTSModel(with_speaker_encoder=True), processor=self.proc)

            def run(train_jsonl, name, extra=(), env=None, now=None):
                log = tmp_path / f"{name}.jsonl"
                ctx = [mock.patch.object(train.Qwen3TTSModel, "from_pretrained", side_effect=fake),
                       mock.patch.object(train.AutoConfig, "from_pretrained", return_value=self.cfg),
                       mock.patch.dict(os.environ, env if env is not None else
                                       {k: v for k, v in os.environ.items() if k != "GPU_LOCK_DEADLINE_EPOCH_S"},
                                       clear=True)]
                if now:
                    ctx.append(mock.patch.object(train, "_now", side_effect=now))
                with contextlib.ExitStack() as st:
                    for c in ctx:
                        st.enter_context(c)
                    rc = train.main(["--init-model", str(init_dir), "--train-jsonl", str(train_jsonl),
                                     "--out", str(tmp_path / f"{name}_out"), "--log", str(log), "--device", "cpu",
                                     "--precision", "fp32", "--batch", "2", "--accum", "2", "--lr", "1e-3",
                                     "--warmup", "2", "--cosine-min", "0.1", "--epochs", "2", "--save-epochs", "2",
                                     "--seed", "5", "--instruct-dropout", "0.25", *extra])
                recs = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
                return rc, recs

            rc, base = run(jl, "base")
            self.assertEqual(rc, train.EXIT_COMPLETE)
            ev = [r for r in base if r.get("event") == "instruct_epoch"]
            self.assertEqual([r["epoch"] for r in ev], [1, 2])
            self.assertTrue(all(r["with"] + r["without"] == 7 and r["without"] >= 1 for r in ev))
            start = next(r for r in base if r.get("event") == "start")
            self.assertEqual((start["rows_instruct_choices"], start["instruct_dropout"]), (6, 0.25))
            steps = [r for r in base if "step" in r and "event" not in r]
            clock = {"t": 1000.0}

            def tick():
                clock["t"] += 1.0
                return clock["t"]
            res = tmp_path / "res"
            rc1, _ = run(jl, "mid", ("--resume", str(res), "--deadline-margin-s", "300"),
                         env={**os.environ, "GPU_LOCK_DEADLINE_EPOCH_S": "1250"}, now=tick)
            self.assertEqual(rc1, train.EXIT_DEADLINE)
            rc2, _ = run(jl, "mid", ("--resume", str(res)))
            self.assertEqual(rc2, train.EXIT_COMPLETE)
            mid = [json.loads(x) for x in (tmp_path / "mid.jsonl").read_text().splitlines() if x.strip()]
            mid_steps = [r for r in mid if "step" in r and "event" not in r]
            self.assertEqual([r["step"] for r in mid_steps], [r["step"] for r in steps])
            for a, b in zip(steps, mid_steps):
                self.assertAlmostEqual(a["loss"], b["loss"], delta=1e-5)
            _, pl = run(plain, "plain")
            pl_steps = [r for r in pl if "step" in r and "event" not in r]
            self.assertGreater(max(abs(a["loss"] - b["loss"]) for a, b in zip(steps, pl_steps)), 1e-6)


class TestRowWeights(unittest.TestCase):
    """Per-row `repeat` and `loss_weight` (instruct arm I2, lead 3)."""

    def setUp(self):
        torch.manual_seed(7)
        self.cfg = make_mock_config()
        self.proc = MockProcessor()

    def test_repeat_expansion(self):
        rows = [{"id": 0}, {"id": 1, "has_nick": True}, {"id": 2, "repeat": 3}, {"id": 3, "has_nick": True, "repeat": 2}]
        self.assertEqual([r["id"] for r in train.expand_nick_oversample(rows, 1)], [0, 1, 2, 2, 2, 3, 3])
        self.assertEqual([r["id"] for r in train.expand_nick_oversample(rows, 4)], [0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3])
        plain = [{"id": 0}, {"id": 1, "has_nick": True}]
        self.assertEqual(train.expand_nick_oversample(plain, 1), plain)
        for bad in (0, 1.5, True, "2"):
            with self.assertRaises(ValueError):
                train.expand_nick_oversample([{"repeat": bad}], 1)

    def test_loss_weight_validation_and_collate(self):
        for bad in (0, -1, float("nan"), True, "1"):
            with self.assertRaises(ValueError):
                train.row_loss_weight({"loss_weight": bad})
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_synthetic_rows(Path(tmp), [5, 9, 7])
            ds = train.CodesDataset(rows, self.proc, self.cfg)
            self.assertNotIn("row_weight", ds.collate_fn([ds[i] for i in range(3)]))
            rows[1]["loss_weight"] = 1.0
            self.assertNotIn("row_weight", ds.collate_fn([ds[i] for i in range(3)]))
            rows[1]["loss_weight"] = 0.5
            b = ds.collate_fn([ds[i] for i in range(3)])
            self.assertTrue(torch.equal(b["row_weight"], torch.tensor([1.0, 0.5, 1.0])))

    def test_weighted_loss_equals_weighted_sum_of_rows(self):
        """loss with weights == sum_i w_i * loss_sum_i / sum_i w_i * n_i (per-row single batches), grads too; weights 1
        are bit-identical to no weights; sync_free path agrees."""
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_synthetic_rows(Path(tmp), [6, 13, 9])
            w = [1.0, 0.5, 0.25]
            for r, x in zip(rows, w):
                r["loss_weight"] = x
            ds = train.CodesDataset(rows, self.proc, self.cfg, pad_multiple=1)
            batch = ds.collate_fn([ds[i] for i in range(3)])
            m = MockQwen3TTSModel(with_speaker_encoder=False)
            m_ref = copy.deepcopy(m)
            l0, l1, n0, n1 = train.compute_loss(m, batch, dev, None, reduction="sum")
            s0 = s1 = c0 = c1 = 0.0
            for i, x in enumerate(w):
                rows_i = [dict(rows[i], loss_weight=1.0)]
                ds_i = train.CodesDataset(rows_i, self.proc, self.cfg, pad_multiple=1)
                a0, a1, k0, k1 = train.compute_loss(m_ref, ds_i.collate_fn([ds_i[0]]), dev, None, reduction="sum")
                s0, s1, c0, c1 = s0 + x * a0, s1 + x * a1, c0 + x * k0, c1 + x * k1
            self.assertAlmostEqual(n0, c0, places=5)
            self.assertAlmostEqual(n1, c1, places=5)
            self.assertAlmostEqual(float(l0), float(s0), delta=1e-4 * abs(float(s0)))
            self.assertAlmostEqual(float(l1), float(s1), delta=1e-4 * abs(float(s1)))
            (l0 / n0 + 0.3 * l1 / n1).backward()
            (s0 / c0 + 0.3 * s1 / c1).backward()
            for (n, pa), (_, pb) in zip(m.named_parameters(), m_ref.named_parameters()):
                if pa.grad is not None:
                    self.assertTrue(torch.allclose(pa.grad, pb.grad, rtol=1e-4, atol=1e-7), n)
            m_s = copy.deepcopy(m_ref)
            r_sf = train.compute_loss(m_s, batch, dev, None, reduction="sum", sync_free=True)
            self.assertAlmostEqual(float(r_sf[0]), float(l0), delta=1e-5 * abs(float(l0)))
            self.assertAlmostEqual(float(r_sf[1]), float(l1), delta=1e-5 * abs(float(l1)))
            # weights all 1: identical to the unweighted batch (no row_weight key, same numbers)
            for r in rows:
                r["loss_weight"] = 1.0
            b1 = ds.collate_fn([ds[i] for i in range(3)])
            for r in rows:
                r.pop("loss_weight")
            b0 = ds.collate_fn([ds[i] for i in range(3)])
            self.assertEqual(sorted(b1), sorted(b0))
            ra = train.compute_loss(copy.deepcopy(m_ref), b1, dev, None, reduction="sum")
            rb = train.compute_loss(copy.deepcopy(m_ref), b0, dev, None, reduction="sum")
            self.assertEqual([float(x) for x in ra[:2]], [float(x) for x in rb[:2]])
            self.assertEqual(ra[2:], rb[2:])

    def test_accumulate_weighted_matches_one_big_batch(self):
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_synthetic_rows(Path(tmp), [6, 13, 9, 4])
            for r, x in zip(rows, [1.0, 0.5, 1.0, 0.5]):
                r["loss_weight"] = x
            ds = train.CodesDataset(rows, self.proc, self.cfg, pad_multiple=1)
            m = MockQwen3TTSModel(with_speaker_encoder=False)
            m_ref = copy.deepcopy(m)
            micro = [ds.collate_fn([ds[i] for i in (0, 1)]), ds.collate_fn([ds[i] for i in (2, 3)])]
            loss, a0, a1, frames = train.accumulate_step(m, micro, dev, None)
            full = ds.collate_fn([ds[i] for i in range(4)])
            r0, r1, _, _ = train.compute_loss(m_ref, full, dev, None, reduction="mean")
            (r0 + 0.3 * r1).backward()
            self.assertAlmostEqual(a0, float(r0), delta=1e-5)
            self.assertAlmostEqual(a1, float(r1), delta=1e-5)
            self.assertEqual(frames, int(full["codec_mask"].sum()))
            for (n, pa), (_, pb) in zip(m.named_parameters(), m_ref.named_parameters()):
                if pa.grad is not None:
                    self.assertTrue(torch.allclose(pa.grad, pb.grad, rtol=1e-4, atol=1e-7), n)

    def _rows_with_instruct(self, tmp, weights):
        rows = make_synthetic_rows(Path(tmp), [6, 13, 9, 4, 11])
        rows[1]["instruct"] = "slowly"
        rows[3]["instruct"] = "softly please"
        for r, x in zip(rows, weights):
            if x is not None:
                r["loss_weight"] = x
        return rows

    def test_unweighted_bit_identical_to_pre_row_weight_trainer(self):
        """Review I2 (12-02): the claim is bit-identity with the trainer BEFORE this branch, not only weights 1 == no
        weights inside the new code. Load the parent commit's train.py and compare accumulate_step (losses, frames, every
        grad with torch.equal) on unweighted batches with padding to 32, instructions and an uneven tail micro-batch, in
        both host-sync modes; and expand_nick_oversample on rows without `repeat`."""
        import importlib.util
        import subprocess
        rel = "services/tts/finetune/scripts/qwen3tts/train.py"
        try:
            root = subprocess.run(["git", "-C", str(SCRIPT_DIR), "rev-parse", "--show-toplevel"], capture_output=True,
                                  text=True, check=True).stdout.strip()
            src = subprocess.run(["git", "-C", root, "show", f"0199bf9:{rel}"], capture_output=True, text=True,
                                 check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("pre-row-weight trainer (commit 0199bf9) not available")
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            old_py = Path(tmp) / "train_pre_rw.py"
            old_py.write_text(src, encoding="utf-8")
            spec = importlib.util.spec_from_file_location("train_pre_rw", old_py)
            old = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(old)
            rows = self._rows_with_instruct(tmp, [None, 1.0, None, None, 1.0])   # explicit 1.0 = unweighted too
            plain = [{k: v for k, v in r.items() if k != "loss_weight"} for r in rows]
            for f in (1, 4):
                nick = [dict(r, has_nick=(i % 2 == 1)) for i, r in enumerate(plain)]
                self.assertEqual([r["clip_id"] for r in train.expand_nick_oversample(nick, f)],
                                 [r["clip_id"] for r in old.expand_nick_oversample(nick, f)])
            ds_new = train.CodesDataset(rows, self.proc, self.cfg)
            ds_old = old.CodesDataset(plain, self.proc, self.cfg)
            groups = [(0, 1), (2, 3), (4,)]
            for sync_free in (False, True):
                mb_new = [ds_new.collate_fn([ds_new[i] for i in g]) for g in groups]
                mb_old = [ds_old.collate_fn([ds_old[i] for i in g]) for g in groups]
                for a, b in zip(mb_new, mb_old):
                    self.assertNotIn("row_weight", a)
                    self.assertEqual(sorted(a), sorted(b))
                    for k in a:
                        self.assertTrue(torch.equal(a[k], b[k]), k)
                m_new = MockQwen3TTSModel(with_speaker_encoder=False)
                m_old = copy.deepcopy(m_new)
                rn = train.accumulate_step(m_new, mb_new, dev, None, sync_free=sync_free)
                ro = old.accumulate_step(m_old, mb_old, dev, None, sync_free=sync_free)
                self.assertEqual([float(x) for x in rn[:3]], [float(x) for x in ro[:3]])
                self.assertEqual(rn[3], ro[3])
                for (n, pa), (_, pb) in zip(m_new.named_parameters(), m_old.named_parameters()):
                    self.assertEqual(pa.grad is None, pb.grad is None, n)
                    if pa.grad is not None:
                        self.assertTrue(torch.equal(pa.grad, pb.grad), n)

    def test_mixed_weighted_unweighted_accumulation_with_padding_and_instruct(self):
        """Review I2 (12-02): one optimizer step mixing an unweighted micro-batch (no row_weight: int denominators) with
        weighted ones (float denominators), padding to 32, prepended instructions and an uneven tail; both host-sync
        modes. Expected: loss and grads of sum_i w_i * loss_sum_i / sum_i w_i * n_i over per-row single batches."""
        dev = torch.device("cpu")
        w = [1.0, 0.5, 1.0, 1.0, 0.25]
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._rows_with_instruct(tmp, w)
            ds = train.CodesDataset(rows, self.proc, self.cfg)
            groups = [(0, 2), (1, 3), (4,)]
            m0 = MockQwen3TTSModel(with_speaker_encoder=False)
            m_ref = copy.deepcopy(m0)
            s0 = s1 = c0 = c1 = 0.0
            for i, x in enumerate(w):
                ds_i = train.CodesDataset([dict(rows[i], loss_weight=1.0)], self.proc, self.cfg)
                a0, a1, k0, k1 = train.compute_loss(m_ref, ds_i.collate_fn([ds_i[0]]), dev, None, reduction="sum")
                s0, s1, c0, c1 = s0 + x * a0, s1 + x * a1, c0 + x * k0, c1 + x * k1
            r0, r1 = s0 / c0, s1 / c1
            (r0 + 0.3 * r1).backward()
            for sync_free in (False, True):
                micro = [ds.collate_fn([ds[i] for i in g]) for g in groups]
                self.assertNotIn("row_weight", micro[0])
                self.assertIn("row_weight", micro[1])
                self.assertEqual(micro[0]["input_ids"].shape[1] % 32, 0)
                m = copy.deepcopy(m0)
                loss, a0, a1, frames = train.accumulate_step(m, micro, dev, None, sync_free=sync_free)
                self.assertAlmostEqual(float(a0), float(r0), delta=1e-5 * abs(float(r0)))
                self.assertAlmostEqual(float(a1), float(r1), delta=1e-5 * abs(float(r1)))
                self.assertEqual(frames, sum(int(mb["codec_mask"].sum()) for mb in micro))   # frames stay unweighted
                for (n, pa), (_, pb) in zip(m.named_parameters(), m_ref.named_parameters()):
                    if pa.grad is not None:
                        self.assertTrue(torch.allclose(pa.grad, pb.grad, rtol=1e-4, atol=1e-7), n)


if __name__ == "__main__":
    unittest.main()

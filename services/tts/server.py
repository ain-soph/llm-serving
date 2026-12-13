"""OpenAI-compatible text-to-speech API for Qwen3-TTS via mlx-audio, meant to run behind llama-swap.

Endpoints:
  GET  /health            readiness probe for llama-swap's checkEndpoint (200 once the model is loaded)
  GET  /v1/models         lists the single model ID
  GET  /v1/audio/voices   preset voices (CustomVoice) and the OpenAI voice names mapped onto them
  POST /v1/audio/speech   JSON: model, input, voice, instructions, response_format (wav|flac|pcm|mp3|aac|opus,
                          default wav), speed (0.25-4.0), stream_format (audio|sse); extensions: bitrate (kbit/s for
                          mp3 / aac / opus; default the encoder's highest), language (auto|chinese|english|...),
                          ref_audio (base64 or data: URL, any format ffmpeg reads) + ref_text (Base / clone model),
                          seed (int, reproducible sampling), temperature (0 = greedy), top_p (0-1, nucleus
                          sampling); `stream` is accepted and ignored (audio is always streamed)

The model variant comes from the checkpoint (config.json tts_model_type):
  custom_voice  `voice` picks one of the 9 preset speakers (OpenAI names are mapped); `instructions` sets
                emotion / style.
  voice_design  `instructions` describes the voice to create (required); `voice` is ignored.
  base          voice cloning: `ref_audio` (1-600 s, 3-20 s works best) with its exact transcript `ref_text`; `voice` is ignored.
CosyVoice3 (Fun-CosyVoice3-0.5B via mlx-audio-plus, run from tts/cosyvoice/.venv with --voices):
  `voice` picks a built-in prompt voice (voices.json; OpenAI names map to the first), or send `ref_audio`
  (<= 30 s) with its exact transcript `ref_text` (zero-shot) or without it (cross-lingual);
  `instructions` switches to instruct mode (dialect, emotion, speed, e.g. "请用四川话表达。"), ref_text is then unused.
Fish Audio Drama 3 (config.json model_type fish_drama3, mlx-audio fish_drama3, 2026-11-23):
  the whole input goes to the model, which splits it itself and keeps the first and previous chunk as history (one
  voice across a long text). `ref_audio` + `ref_text` (both required) clone a voice; otherwise `voice` picks a
  built-in prompt voice from --voices (zh / en), and anything else (OpenAI names, none) lets the model choose a
  voice (it varies with the seed). Delivery cues go inline in the text ("[whispers]", "[laughs]"); `instructions`
  is refused. `<|speaker:N|>` tags (0-15) switch speakers. Native rate 44.1 kHz.
  Several references (2026-11-29): `ref_audio` and `ref_text` may be arrays of the same length (one transcript per
  clip). A transcript starting with `<|speaker:k|>` (or `ref_speaker`: an int / an array of ints 0-15, written as
  that prefix) gives the clip to speaker k; untagged clips are speaker 0, so several clips of one voice also work.
  This is the official Drama 3 usage (fish-speech `--reference_speaker`: tags decide the role, order does not
  matter). `voice` may also be an array of built-in names: entry i becomes speaker i. Limits: DRAMA_REF_* below.

Single-voice mode (--voice-config FILE, 2026-12-01): serves one fine-tuned speaker of a custom_voice checkpoint under
  a public voice name. The file is JSON (kept outside the repository with the checkpoint):
    {"voice": "<public voice name>",   the voice's name (`voice` may also be absent, "", "default" or an alias)
     "speaker": "<speaker id>",        the checkpoint's spk_id key (config.json talker_config.spk_id)
     "language": "auto",               used for every request (the request's `language` is ignored)
     "instructions": false,            true only if the checkpoint was trained to follow `instructions`
     "max_chars": 220,                 optional: overrides --max-chars (pieces generated one after another)
     "text_map": [{"pattern": "<regex>", "replace": "<text>", "ignore_case": true}, ...]}
                                       optional: applied to `input` in order before splitting (spelling
                                       normalisation of names the model learned in one written form)
     "punctuation": "prosodic",        optional: map written punctuation to the marks a model trained on pause-placed
                                       text knows (normalize_punctuation: ，= short pause, 。= long pause; 、；：——
                                       -> ，, ……/… -> ，, quotes and book-title marks dropped, ？！。， kept); default
                                       "raw" (unchanged)
     "clause_max_chars": 30,           optional, with "prosodic": a run of more characters without a mark gets ，
                                       before a clause connective (但是, 然后, 所以, ...), keeping runs short
     "inline_tags": "keep",            optional: "keep" (default) passes [breath]-style tags to the model; "drop" removes
                                       them first (a pause mark in prosodic mode), for checkpoints never trained on
                                       tags, which would read the tag word aloud; "canonical" keeps them but moves a
                                       tag that follows punctuation or a space in front of it ("好啦，[breath]晚安" ->
                                       "好啦[breath]，晚安"), the one position a checkpoint trained on text-attached
                                       tags has seen (the tag tokenizes differently after punctuation)
     "duration_guard": {...}}          optional (true = the defaults in GUARD_DEFAULTS): a piece whose audio length is
                                       implausible for its text is generated again with the next seed (request seed
                                       + 1, + 2, ...; unseeded requests just draw again), at most `retries` times.
                                       Implausible = shorter than min_s_per_unit x units (units >= min_units; an early
                                       stop / truncation) or longer than max_base_s + max_s_per_unit x units (a long
                                       silence or runaway). Units = CJK characters + Latin/digit words, inline tags
                                       not counted. The audio itself is never edited; when every attempt is
                                       implausible the one closest to the plausible range is sent. Every retry is
                                       logged. With the guard on, each piece is sent once it is complete (the first
                                       audio arrives after the first piece, not after 0.32 s). temperature 0 (greedy)
                                       skips retries (they would repeat the same audio).
     "refiner": {...}                  optional text refiner (Refiner, REFINER_DEFAULTS): request "refine_only": true
                                       returns the input with pause marks placed (JSON, no audio) for the user to edit;
                                       "refine": true refines then synthesizes; "refine_method" rules|llm. Off unless
                                       asked: the default request synthesizes the raw input. "refine_breath": true
                                       (default refiner.breath, false) also inserts [breath] (insert_breaths) into the
                                       refined text, for a tag-trained checkpoint (not with inline_tags "drop").
     "voice_aliases": {"<name>": {}}   optional: more `voice` names (case-insensitive) for the one voice. Every OpenAI
                                       name (OPENAI_VOICES) is always an alias (2026-12-02: clients such as the
                                       llama-swap Playground always send one); GET /v1/audio/voices maps them in
                                       `openai_voices`. Each value holds per-alias settings (ALIAS_KEYS: none yet), so
                                       an alias's default seed or style can be added later without changing requests;
                                       today every alias is exactly the plain voice.
  Any other `voice`, ref_audio / ref_text / ref_speaker (cloning) and `instructions` (unless enabled) are a 400.

Output formats (user principle 2026-11-29: the default keeps the model's output unchanged; lossy formats are options).
Every model outputs mono float32 samples at its own fixed rate (Qwen3-TTS 24 kHz, Drama 3 44.1 kHz, IndexTTS
22.05 kHz); the rate is never resampled and is not a parameter. X-Sample-Rate / X-Channels / X-Sample-Format headers
say what was sent.
  wav (default)  32-bit IEEE float WAV, the model's samples bit for bit (no clipping, no quantization)
  flac           24-bit integer FLAC (FLAC has no float: samples are clipped to [-1, 1] and rounded to 24 bits)
  pcm            raw s16le at the native rate (OpenAI defines pcm as 24 kHz s16le; here the rate is the model's,
                 never resampled; Content-Type audio/pcm;rate=N;channels=1)
  mp3 / aac / opus  lossy; bitrate (kbit/s) optional, default the highest the encoder takes at the model's rate
                 (max_bitrate: mp3 320 at 32-48 kHz but 160 at 16-24 kHz (MPEG-2 layer III), aac 6144 bits per 1024-sample
                 frame = 144 at 24 kHz / 264 at 44.1 kHz, opus 256; opus resamples to 48 kHz, its full-band rate)
Before 2026-11-29 the default was mp3 128k, wav / flac / pcm were 16-bit and pcm was resampled to 24 kHz.
Audio is streamed as it is generated (chunked transfer). Long input is split into
paragraphs and sentences of at most --max-chars characters, generated one after another; each piece stops after
50 + 6 x its length frames (12.5 frames/s), which bounds a degenerate generation. Inference runs one request
at a time on a single worker thread that owns the MLX model (MLX streams are per thread). `speed` != 1 is applied
with ffmpeg atempo (pitch kept).

Usage: .venv/bin/python services/tts/server.py --port PORT --model DIR --model-id ID [--cache-mb 512] [--max-chars 220]
       [--voice-config FILE]
       (the CosyVoice3 branch, --voices / --s3tokenizer, is kept for a possible return; the entry is retired: docs/tts.md)"""
import argparse
import base64
import concurrent.futures as cf
import json
import logging
import os
import queue
import re
import socketserver
import struct
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import textnorm  # noqa: E402  (services/tts/textnorm.py: spoken-form text normalization, single-voice mode)

log = logging.getLogger("tts-server")
# Local-only debug log of the text clients send (single-voice mode), off by default: set TTS_DEBUG_INPUT_LOG to a file
# path in the entry's env; lines are appended only while that file exists (touch it to start, delete it to stop, no
# reload). JSON lines {t, input, model_input}. The text never leaves the machine; do not leave it on.
DEBUG_INPUT_LOG = os.environ.get("TTS_DEBUG_INPUT_LOG") or ""
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
SR = 24000
REF_MAX_S = 600.0  # Qwen3-TTS clone reference length, seconds (reason in Engine.options)
MAX_INPUT = 20000
DEFAULT_FORMAT = "wav"
CTYPES = {"wav": "audio/wav", "flac": "audio/flac", "pcm": "audio/pcm", "mp3": "audio/mpeg", "aac": "audio/aac",
          "opus": "audio/ogg"}
ENCODE = {"wav": ["-c:a", "pcm_f32le", "-f", "wav"], "flac": ["-c:a", "flac", "-sample_fmt", "s32",
                                                              "-bits_per_raw_sample", "24", "-f", "flac"],
          "pcm": ["-c:a", "pcm_s16le", "-f", "s16le"], "mp3": ["-c:a", "libmp3lame", "-f", "mp3"],
          "aac": ["-c:a", "aac", "-f", "adts"], "opus": ["-c:a", "libopus", "-f", "ogg"]}
# lossy formats: lowest kbit/s the encoder accepts (the highest depends on the sample rate: max_bitrate)
BITRATES = {"mp3": 8, "aac": 8, "opus": 6}
SAMPLE_FORMAT = {"wav": "f32le", "flac": "s24", "pcm": "s16le"}
# OpenAI voice names -> preset speakers (female: Vivian / Serena, male: Ryan / Aiden / Uncle_Fu)
OPENAI_VOICES = {"alloy": "vivian", "coral": "vivian", "marin": "vivian", "nova": "serena", "shimmer": "serena",
                 "sage": "serena", "echo": "ryan", "ash": "ryan", "verse": "ryan", "fable": "aiden",
                 "ballad": "aiden", "cedar": "aiden", "onyx": "uncle_fu"}
LANGUAGES = {"zh": "chinese", "en": "english", "de": "german", "it": "italian", "pt": "portuguese", "es": "spanish",
             "ja": "japanese", "ko": "korean", "fr": "french", "ru": "russian"}
# Drama 3 reference limits (2026-11-29; reports/tts.md, services/tts/eval/out/multiref-1129, dac-chunked-1129).
# Only real constraints are kept (user 2026-11-29). Weights take 42.5 GB; the exclusive pool is 82032 MiB (86 GB).
# - Codec: since mlx-audio 64945c3b the Fish S1 DAC encodes a clip longer than 40 s in 20 s chunks with carried
#   state (and continues its RoPE table past 190.2 s): +2.2 GB whatever the length (measured 30-1800 s; 1800 s
#   encodes in 12.5 s). One clip costs no more than the same audio split into several, so there is no per-clip
#   limit and no clip count limit (the count only bounded ffmpeg decodes; the total bounds memory and time).
# - The prompt (21.5 frames/s; 60 min = 77400 positions of the 262144-position context) costs +1.2 GB + 0.13 GB
#   per minute while it is generated, and each of the 4 voices the model caches keeps 0.068 GB per minute: at
#   60 min 42.5 + 2.2 + 9.0 + 4 x 4.1 = 70 GB, under the pool.
# - Time, the binding constraint: the first call's prefill grows faster than linearly: first audio after 16 s
#   (10 min), 49 s (30 min), 133 s (60 min), 263 s (90 min), encoding included; a repeated voice is cached (first
#   audio 0.2-0.8 s). SWAG gives /v1/ 240 s between reads and the server sends nothing before the first audio, so
#   the total stays at 60 min (90 min would time out remote clients).
# - Minimum 1 s per clip (unchanged). 10-30 s per voice is what fish-speech recommends and is enough; longer
#   references only slow the first call.
DRAMA_REF_MIN_S = 1.0
DRAMA_REF_TOTAL_S = 3600.0


class BadRequest(Exception):
    pass


def decode_audio(raw: bytes, sr: int = SR) -> np.ndarray:
    """Any container ffmpeg reads -> mono float32 at `sr` (24 kHz by default)."""
    p = subprocess.run([FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1",
                        "-ar", str(sr), "-f", "f32le", "pipe:1"], input=raw, capture_output=True)
    if p.returncode != 0 or not p.stdout:
        raise BadRequest("could not decode ref_audio: " + p.stderr.decode(errors="replace")[-300:])
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def atempo(speed: float) -> str:
    """atempo takes 0.5-2.0 per stage; chain stages for 0.25-4.0."""
    stages = []
    while speed > 2.0:
        stages.append(2.0)
        speed /= 2.0
    while speed < 0.5:
        stages.append(0.5)
        speed /= 0.5
    stages.append(speed)
    return ",".join(f"atempo={s:.6f}" for s in stages)


_SENTENCE = re.compile(r"(?<=[。！？!?；;…])|(?<=[.](?=\s))")
_CLAUSE = re.compile(r"(?<=[，,、：:])")


# Inline tags such as [breath] or [laugh] pass through the normalizer and the chunker untouched (never mapped to
# pauses, never cut in half), so tag-trained checkpoints and user-edited refined text keep working.
_TAG = re.compile(r"\[[A-Za-z][A-Za-z0-9_ -]{0,31}\]")


def _tag_safe_cut(clause: str, limit: int) -> int:
    """Cut position <= limit that does not fall inside an inline tag (a tag longer than limit is cut after it)."""
    for m in textnorm.PROTECT.finditer(clause):
        if m.start() < limit < m.end():
            return m.start() if m.start() > 0 else m.end()
    return limit


def split_text(text: str, limit: int) -> list[str]:
    """Paragraphs, then sentences packed up to `limit` characters; an over-long sentence is cut at commas."""
    pieces = []
    for para in [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]:
        if len(para) <= limit:
            pieces.append(para)
            continue
        units = []
        for sent in [s for s in _SENTENCE.split(para) if s.strip()]:
            if len(sent) <= limit:
                units.append(sent)
                continue
            for clause in [c for c in _CLAUSE.split(sent) if c.strip()]:
                while len(clause) > limit:
                    cut = _tag_safe_cut(clause, limit)
                    units.append(clause[:cut])
                    clause = clause[cut:]
                units.append(clause)
        current = ""
        for unit in units:
            if current and len(current) + len(unit) > limit:
                pieces.append(current.strip())
                current = ""
            current += unit
        if current.strip():
            pieces.append(current.strip())
    return pieces


# Written -> prosodic punctuation (single-voice mode, "punctuation": "prosodic"). Models fine-tuned on transcripts
# punctuated from measured pauses only know ，(short pause) 。(long pause) ？！ and ～; other marks are rare in that
# training text, so they are mapped to the nearest pause mark or dropped (quotes, book-title marks).
_PUNCT_TO_COMMA = re.compile(r"……|…|\.{3,}|——|—|–|[、；;：（）()【】\[\]]|(?<!\d):|:(?!\d)")
_PUNCT_DROP = re.compile(r"[《》“”「」『』〈〉‘’\"]|(?<![A-Za-z])'|'(?![A-Za-z])")
_PUNCT_ASCII = {",": "，", "?": "？", "!": "！"}
_PUNCT_RUN = re.compile(r"[，。？！]{2,}")
_CONNECTIVES = ("但是", "可是", "然后", "所以", "因为", "如果", "虽然", "而且", "不过", "于是", "并且", "否则", "只要",
                "要是", "其实")
_CONNECTIVE = re.compile("|".join(_CONNECTIVES))
_MARKS = "，。？！～~\n"


def _collapse(run: str) -> str:
    """A run of marks -> one: the strongest (？！ over 。 over ，), so "，。" -> "。" and "？，" -> "？"."""
    for m in "？！。":
        if m in run:
            return m
    return "，"


def _split_long(text: str, limit: int) -> str:
    """，before a clause connective inside runs of more than `limit` characters without a mark (never within the
    first or last 4 characters of a run)."""
    out, start = [], 0
    for m in re.finditer(f"[{_MARKS}]", text + "\n"):
        run, start = text[start:m.start()], m.end()
        out.append(_split_run(run, limit))
        out.append(text[m.start():m.end()] if m.start() < len(text) else "")
    return "".join(out)


def _split_run(run: str, limit: int) -> str:
    if len(run) <= limit:
        return run
    cands = [m.start() for m in _CONNECTIVE.finditer(run) if 4 <= m.start() <= len(run) - 4]
    cuts, last = [], 0
    while len(run) - last > limit:
        inside = [c for c in cands if last + 4 <= c <= last + limit]
        after = [c for c in cands if c > last + limit]
        c = inside[-1] if inside else (after[0] if after else None)
        if c is None:
            break
        cuts.append(c)
        last = c
    for c in reversed(cuts):
        run = run[:c] + "，" + run[c:]
    return run


_TAG_AFTER_MARK = re.compile(r"([\s，。？！、；：,.?!;:…—～~]+)((?:\[[A-Za-z][A-Za-z0-9_ -]{0,31}\])+)")


def canonicalize_tags(text: str) -> str:
    """Move inline tags that follow punctuation or whitespace in front of it: "X，[breath]Y" -> "X[breath]，Y",
    "X [breath] Y" -> "X[breath] Y". A tag at the very start stays. Other characters and their order are kept."""
    prev = None
    while prev != text:
        prev = text
        text = _TAG_AFTER_MARK.sub(lambda m: m.group(2) + m.group(1) if m.start() > 0 else m.group(0), text)
    return re.sub(r"(?<=\])[ \t]{2,}", " ", text)   # "X [tag] Y" -> "X[tag]  Y" -> one space


def normalize_punctuation(text: str, clause_max: int | None = None) -> str:
    """Written punctuation -> the prosodic marks (see _PUNCT_*): ， short pause, 。 long pause, ？！ kept.
    Inline tags (_TAG, e.g. [breath]) are kept verbatim."""
    tags = []

    def hold(m):
        tags.append(m.group(0))
        return chr(0xE000 + len(tags) - 1)

    if not re.search("[\ue000-\uefff]", text) and len(_TAG.findall(text)) <= 0x1000:
        text = _TAG.sub(hold, text)
    text = _PUNCT_DROP.sub("", text)
    text = _PUNCT_TO_COMMA.sub("，", text)
    text = re.sub(r"[,?!]", lambda m: _PUNCT_ASCII[m.group(0)], text)
    text = re.sub(r"(?<![A-Za-z0-9])\.|\.(?![A-Za-z0-9])", "。", text)
    text = _PUNCT_RUN.sub(lambda m: _collapse(m.group(0)), text)
    text = re.sub(r"[ \t]*([，。？！])[ \t]*", r"\1", text)
    text = re.sub(r"(?m)^[\s，。]+", "", text)
    text = re.sub(r"(?m)，$", "。", text)        # a trailing ……/：/—— ends the sentence
    if clause_max:
        text = _split_long(text, clause_max)
    if tags:
        text = re.sub("[\ue000-\uefff]", lambda m: tags[ord(m.group(0)) - 0xE000]
                      if ord(m.group(0)) - 0xE000 < len(tags) else m.group(0), text)
    return text


# Per-alias settings a voice_aliases entry may hold. None yet (the user has not decided on per-alias seeds or styles).
# A key added here becomes a default for requests using that alias: Engine._single_options merges it under the
# request, so a value the request sends still wins and an alias without settings stays the plain voice.
ALIAS_KEYS = frozenset()


def parse_aliases(raw) -> dict:
    """voice_aliases -> {lower-case name: settings}; always contains every OpenAI voice name."""
    aliases = {name: {} for name in OPENAI_VOICES}
    if raw is None:
        return aliases
    if not isinstance(raw, dict):
        raise ValueError("voice config voice_aliases must be an object {name: {settings}}")
    for name, settings in raw.items():
        key = name.strip().lower()
        if not key or key == "default":
            raise ValueError("voice config voice_aliases names must be non-empty and not 'default'")
        settings = {} if settings is None else settings
        if not isinstance(settings, dict):
            raise ValueError("voice config voice_aliases values must be objects")
        unknown = set(settings) - ALIAS_KEYS
        if unknown:
            raise ValueError(f"voice config voice_aliases entry has unknown keys {sorted(unknown)}")
        aliases[key] = dict(settings)
    return aliases


def load_voice_config(path: str) -> dict:
    """Single-voice mode settings (module docstring); errors name the key, never the values."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("voice config must be a JSON object")
    for key in ("voice", "speaker"):
        if not isinstance(cfg.get(key), str) or not cfg[key].strip():
            raise ValueError(f"voice config needs a non-empty string {key!r}")
    unknown = set(cfg) - {"voice", "speaker", "language", "instructions", "max_chars", "text_map", "punctuation",
                          "clause_max_chars", "duration_guard", "inline_tags", "refiner", "voice_aliases",
                          "normalize", "tags"}
    if unknown:
        raise ValueError(f"voice config has unknown keys {sorted(unknown)}")
    rules = []
    for i, rule in enumerate(cfg.get("text_map") or []):
        if not isinstance(rule, dict) or not isinstance(rule.get("pattern"), str) or \
                not isinstance(rule.get("replace"), str):
            raise ValueError(f"voice config text_map[{i}] needs string pattern and replace")
        rules.append((re.compile(rule["pattern"], re.IGNORECASE if rule.get("ignore_case") else 0), rule["replace"]))
    max_chars = cfg.get("max_chars")
    if max_chars is not None and (type(max_chars) is not int or max_chars < 1):
        raise ValueError("voice config max_chars must be a positive integer")
    punct = cfg.get("punctuation") or "raw"
    if punct not in ("raw", "prosodic"):
        raise ValueError("voice config punctuation must be 'raw' or 'prosodic'")
    tags = cfg.get("inline_tags") or "keep"
    if tags not in ("keep", "drop", "canonical"):
        raise ValueError("voice config inline_tags must be 'keep', 'drop' or 'canonical'")
    clause_max = cfg.get("clause_max_chars")
    if clause_max is not None and (type(clause_max) is not int or clause_max < 8):
        raise ValueError("voice config clause_max_chars must be an integer >= 8")
    names = cfg.get("tags") or []   # inline tags the checkpoint was trained on, e.g. ["breath"] (listed by /voices)
    if not isinstance(names, list) or not all(isinstance(n, str) and _TAG.fullmatch(f"[{n}]") for n in names):
        raise ValueError("voice config tags must be a list of tag names such as \"breath\" (written [breath])")
    if names and tags == "drop":
        raise ValueError("voice config tags needs inline_tags 'keep' or 'canonical'")
    refiner = parse_refiner(cfg.get("refiner"))
    if refiner and refiner["breath"] and tags == "drop":
        raise ValueError("voice config refiner.breath needs inline_tags 'keep' or 'canonical'")
    return {"voice": cfg["voice"].strip(), "speaker": cfg["speaker"].strip().lower(),
            "language": str(cfg.get("language") or "auto").lower(), "instructions": bool(cfg.get("instructions")),
            "max_chars": max_chars, "text_map": rules, "punctuation": punct, "clause_max_chars": clause_max,
            "duration_guard": parse_guard(cfg.get("duration_guard")), "inline_tags": tags, "refiner": refiner,
            "voice_aliases": parse_aliases(cfg.get("voice_aliases")), "tags": list(dict.fromkeys(names)),
            "normalize": textnorm.parse_options(cfg.get("normalize", True))}


def map_text(text: str, rules) -> str:
    for pattern, replacement in rules:
        text = pattern.sub(replacement, text)
    return text


# Refiner (single-voice mode, "refiner"; 2026-12-02): the first step of a two-step use. `refine_only` returns the text
# with pause marks placed, for the user to read and edit; the edited text is then sent as a normal `input` (synthesis
# applies text_map and the normalizer as for any input, so the refined text never has text_map applied).
# Method "rules" = the prosodic normalizer (what synthesis does anyway, made visible and editable); always available.
# Method "llm" (only when "model" is set) asks a chat model served by llama-swap to place the pause marks: zero-shot by
# default, or few-shot from a private JSONL of {"input": written text, "output": same characters with the speaker's
# measured pauses as marks}. LLM output is accepted per chunk only if every character, Latin word gap, digit-internal
# separator and inline tag (and the tag's position) survive; otherwise that chunk keeps the rules text.
# Deadlock safety: this server is itself behind llama-swap, which waits for in-flight requests before it unloads a
# model. The LLM is therefore only called when GET /running shows it ready (never asks for a load), all calls share
# one deadline below llama-swap's unloadTimeout ("deadline_s"), and the first failed call stops the remaining chunks.
REFINER_DEFAULTS = {"default": "rules", "model": "", "url": "http://127.0.0.1:8081", "api_key_env": "LLAMA_API_KEY",
                    "api_key_file": "", "examples": "", "shots": 0, "timeout_s": 20.0, "deadline_s": 25.0,
                    "chunk_chars": 200, "parallel": 2, "breath": False, "breath_min_units": 20}
REFINE_SYSTEM = ("你负责给语音合成整理文本的停顿。只能增加、删除或替换标点，不得改动、增加或删除任何文字（包括数字、字母、"
                 "语气词）。，表示短停顿，。表示长停顿，问句用？，感叹用！；不用引号、顿号、分号、冒号、省略号、破折号。"
                 "方括号标签（如 [breath]）和花括号读音提示（如 为{wèi}、Qwen{kwen}）原样保留在原位置。"
                 "按说话人的停顿习惯断句，只输出整理后的文本。")


def _removable(c: str) -> bool:
    import unicodedata
    return c.isspace() or c in "～~" or unicodedata.category(c)[0] in "PZ"


def _core_segment(text: str) -> str:
    """Characters that must survive refinement in one tag-free segment: punctuation and spaces removed, except a gap
    between two ASCII letters/digits (kept as one space: "Hello world" != "Helloworld") and a single . : , / between
    two digits (kept verbatim: "3.5" != "35")."""
    out, i, n = [], 0, len(text)
    while i < n:
        if not _removable(text[i]):
            out.append(text[i])
            i += 1
            continue
        j = i
        while j < n and _removable(text[j]):
            j += 1
        a, b, run = text[i - 1] if i else "", text[j] if j < n else "", text[i:j]
        if a.isascii() and a.isdigit() and b.isascii() and b.isdigit() and run in (".", ":", ",", "/"):
            out.append(run)
        elif a.isascii() and a.isalnum() and b.isascii() and b.isalnum():
            out.append(" ")
        i = j
    return "".join(out)


# Breath insertion (refine_breath, 2026-12-02): a rules policy fitted on the [breath] positions of a tagged training
# set (2,451 clips, 2,107 breaths; 67 % sit right before ，, 17 % at the clip start, the rest before 。？！ or
# mid-phrase). Grid over mark set x units since the last breath x next-phrase length, rate-matched (as many breaths as
# the data has): [breath] before a ， once >= breath_min_units speech units (CJK characters + Latin/digit words) have
# passed since the text start or the last [breath], never before the last mark. Validation (134 clips, 100 real
# breaths, exact boundary match): precision 0.28, recall 0.34; the same number of breaths at random ， boundaries
# scores 0.17 / 0.21. Breath placement is only weakly predictable from text, so this stays opt-in.
_BREATH_MARK = re.compile(r"(?<=[^\s，。？！,.?!])，")
_TAG_END = re.compile(_TAG.pattern + r"$")


def insert_breaths(text: str, min_units: int) -> tuple[str, int]:
    """[breath] before a ， after >= min_units units since the start or the last [breath] (existing tags count),
    when more speech follows and no tag already sits there. Returns (text, number added); removing the added tags
    gives back `text`."""
    out, pos, since, added = [], 0, 0, 0
    for m in _BREATH_MARK.finditer(text):
        seg, pos = text[pos:m.start()], m.start()
        breaths = [t for t in _TAG.finditer(seg) if t.group() == "[breath]"]
        since = speech_units(seg[breaths[-1].end():]) if breaths else since + speech_units(seg)
        out.append(seg)
        if since >= min_units and not _TAG_END.search(seg) and speech_units(text[pos:]) > 0:
            out.append("[breath]")
            since, added = 0, added + 1
    out.append(text[pos:])
    return "".join(out), added


def text_core(text: str) -> list[str]:
    """What refinement must keep: the inline tags and pronunciation hints (textnorm.PROTECT) in order and, between
    them, the _core_segment of each piece (so a tag or hint cannot move to another position either)."""
    spans = [m.group(0) for m in textnorm.PROTECT.finditer(text)]
    return [_core_segment(s) for s in textnorm.PROTECT.sub("\x00", text).split("\x00")] + spans


def refine_chunks(text: str, limit: int) -> list[str]:
    """Lines (newline runs kept as their own items), each packed from whole sentences up to `limit` characters; an
    over-long sentence is cut at clause marks, then hard at `limit` (never inside a tag). "".join() == text."""
    out = []
    for line in re.split(r"(\n+)", text):
        if not line or line.startswith("\n"):
            out.append(line)
            continue
        units = []
        for sent in [s for s in _SENTENCE.split(line) if s]:
            for clause in ([sent] if len(sent) <= limit else [c for c in _CLAUSE.split(sent) if c]):
                while len(clause) > limit:
                    cut = _tag_safe_cut(clause, limit)
                    units.append(clause[:cut])
                    clause = clause[cut:]
                units.append(clause)
        current = ""
        for unit in units:
            if current and len(current) + len(unit) > limit:
                out.append(current)
                current = ""
            current += unit
        if current:
            out.append(current)
    return out


def parse_refiner(value) -> dict | None:
    if value in (None, False):
        return None
    if value is True:
        value = {}
    if not isinstance(value, dict) or set(value) - set(REFINER_DEFAULTS):
        raise ValueError(f"voice config refiner must be true or an object with keys {sorted(REFINER_DEFAULTS)}")
    r = dict(REFINER_DEFAULTS, **value)
    for k in ("model", "url", "api_key_env", "api_key_file", "examples"):
        if not isinstance(r[k], str):
            raise ValueError(f"voice config refiner.{k} must be a string")
    if r["default"] not in ("rules", "llm"):
        raise ValueError("voice config refiner.default must be 'rules' or 'llm'")
    if r["default"] == "llm" and not r["model"]:
        raise ValueError("voice config refiner.default llm needs refiner.model")
    for k in ("shots", "chunk_chars", "parallel", "breath_min_units"):
        if type(r[k]) is not int or r[k] < (0 if k == "shots" else 1) or (k == "parallel" and r[k] > 16):
            raise ValueError(f"voice config refiner.{k} must be a positive integer (parallel <= 16)")
    if type(r["breath"]) is not bool:
        raise ValueError("voice config refiner.breath must be true or false")
    if r["api_key_file"] and not os.access(Path(r["api_key_file"]).expanduser(), os.R_OK):
        raise ValueError("voice config refiner.api_key_file is not readable")
    for k in ("timeout_s", "deadline_s"):
        if type(r[k]) not in (int, float) or not 0 < r[k] <= 600:
            raise ValueError(f"voice config refiner.{k} must be a number of seconds in (0, 600]")
    r["example_rows"] = []
    if r["shots"]:
        if not r["examples"]:
            raise ValueError("voice config refiner.shots > 0 needs refiner.examples")
        rows = [json.loads(line) for line in Path(r["examples"]).read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows or not all(isinstance(x, dict) and isinstance(x.get("input"), str) and isinstance(x.get("output"), str)
                   and text_core(x["input"]) == text_core(x["output"]) for x in rows):
            raise ValueError("voice config refiner.examples: every row needs input/output with the same characters")
        r["example_rows"] = rows[:r["shots"]]
    return r


class Refiner:
    """Raw text -> refined text (see REFINER_DEFAULTS). `refine` returns (text, info). One bounded thread pool is
    shared by all requests."""

    def __init__(self, cfg: dict, voice: dict):
        self.cfg, self.voice = cfg, voice
        self.pool = cf.ThreadPoolExecutor(cfg["parallel"], thread_name_prefix="refine") if cfg["model"] else None

    @property
    def methods(self) -> list[str]:
        return ["rules", "llm"] if self.cfg["model"] else ["rules"]

    def rules(self, text: str) -> str:
        """Prosodic punctuation (TN, if on, has already run in refine)."""
        if self.voice.get("punctuation") == "prosodic":
            return normalize_punctuation(text, self.voice.get("clause_max_chars"))
        return text

    def refine(self, text: str, method: str | None = None, breath: bool | None = None,
               normalize: bool = True) -> tuple[str, dict]:
        """`method` rules|llm (default cfg default); `breath` inserts [breath] afterwards (default cfg breath). The
        LLM never places breaths: its output is checked against the input before insert_breaths runs. With the
        voice's `normalize` on (and `normalize` not false), the spoken form (textnorm.normalize, with visible hints)
        is made first, so the user sees and can edit exactly what synthesis will read."""
        t0 = time.time()
        method = method or self.cfg["default"]
        info = {"method": "rules", "fallback": None}
        if normalize and self.voice.get("normalize"):
            text = textnorm.normalize(text, self.voice["normalize"])
            info["normalized"] = True
        if method == "llm":
            reason = self._llm_unavailable(t0 + self.cfg["deadline_s"])
            if reason:
                info["fallback"] = reason
            else:
                text, info = self._llm(text, t0 + self.cfg["deadline_s"])
        refined = self.rules(text)
        if self.cfg["breath"] if breath is None else breath:
            refined, info["breaths_added"] = insert_breaths(refined, self.cfg["breath_min_units"])
        info["seconds"] = round(time.time() - t0, 3)
        return refined, info

    def _llm(self, text: str, deadline: float) -> tuple[str, dict]:
        chunks = refine_chunks(text, self.cfg["chunk_chars"])
        work = [i for i, c in enumerate(chunks) if c.strip() and not c.startswith("\n")]
        stop = threading.Event()
        futures = [self.pool.submit(self._chunk, chunks[i], deadline, stop) for i in work]
        results, wait_until = [], deadline + 0.5      # one shared bound for the whole request
        for k, f in enumerate(futures):
            try:
                results.append(f.result(timeout=max(0.0, wait_until - time.time())))
            except (Exception, cf.CancelledError) as e:  # noqa: BLE001 - stuck, failed or cancelled: give up
                stop.set()
                for g in futures[k + 1:]:
                    g.cancel()
                results.append((None, f"llm request failed ({type(e).__name__})"))
        failed = [why for _, why in results if why]
        for i, (new, why) in zip(work, results):
            if not why:
                chunks[i] = new
        info = {"method": "llm" if len(failed) < len(work) else "rules", "chunks": len(work),
                "fallback_chunks": len(failed), "fallback": "; ".join(sorted(set(failed))) or None}
        return "".join(chunks), info

    def _api_key(self) -> str:
        if self.cfg["api_key_file"]:
            try:
                return Path(self.cfg["api_key_file"]).expanduser().read_text().strip()
            except OSError:
                return ""
        return os.environ.get(self.cfg["api_key_env"] or "", "")

    def _request(self, path: str, body: dict | None, timeout: float):
        import urllib.error
        import urllib.request
        headers = {"Content-Type": "application/json"}
        key = self._api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(self.cfg["url"].rstrip("/") + path, headers=headers,
                                     data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(req, timeout=max(0.1, timeout)) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            e.close()
            raise

    def _llm_unavailable(self, deadline: float) -> str | None:
        if not self.cfg["model"]:
            return "the voice has no LLM refiner configured"
        try:
            running = self._request("/running", None, min(5.0, deadline - time.time())).get("running") or []
        except Exception as e:  # noqa: BLE001 - any failure means: use the rules
            return f"llm status unavailable ({type(e).__name__})"
        if not any(m.get("model") == self.cfg["model"] and m.get("state") == "ready" for m in running):
            return f"llm not loaded ({self.cfg['model']})"     # named: a retired/on-demand model shows in the reply
        return None

    def _chunk(self, chunk: str, deadline: float, stop: threading.Event) -> tuple[str | None, str | None]:
        """One chunk through the LLM: (refined chunk, None) or (None, reason) when it cannot be used."""
        left = min(self.cfg["timeout_s"], deadline - time.time())
        if stop.is_set() or left <= 0.5:
            return None, "llm skipped after an earlier failure or the deadline"
        messages = [{"role": "system", "content": REFINE_SYSTEM}]
        for x in self.cfg["example_rows"]:
            messages += [{"role": "user", "content": x["input"]}, {"role": "assistant", "content": x["output"]}]
        lead, trail = chunk[:len(chunk) - len(chunk.lstrip())], chunk[len(chunk.rstrip()):]
        messages.append({"role": "user", "content": chunk.strip()})
        try:
            resp = self._request("/v1/chat/completions", {
                "model": self.cfg["model"], "messages": messages, "temperature": 0, "max_tokens": 4 * len(chunk) + 64,
                "chat_template_kwargs": {"enable_thinking": False}}, left)
            out = (resp["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:  # noqa: BLE001
            stop.set()
            return None, f"llm request failed ({type(e).__name__})"
        if text_core(out) != text_core(chunk):
            return None, "llm changed the text"
        return lead + out + trail, None


CLONE_KEYS = ("ref_audio", "ref_text", "ref_speaker")

# Duration guard (single-voice mode, "duration_guard"). Defaults tuned 2026-12-02 on validation gens only (val + b sets,
# 4,780 gens of 7 Qwen3-TTS fine-tunes, every piece <= 80 characters): 2 of 4,695 good gens fall outside the range
# (0.04 %); 8 of 9 early stops and 10 of 28 gens with a long silence (> 3.5 s inside or > 2 s at the end) do.
GUARD_DEFAULTS = {"min_s_per_unit": 0.13, "min_units": 4, "max_base_s": 4.0, "max_s_per_unit": 0.4, "retries": 2}
_UNIT = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]|[a-z0-9']+")


def speech_units(text: str) -> int:
    """CJK/kana characters + Latin/digit words of a piece, inline tags ([breath]) not counted."""
    return len(_UNIT.findall(_TAG.sub(" ", text).lower()))


def guard_verdict(seconds: float, units: int, guard: dict) -> float:
    """0 = plausible; otherwise how far outside the range (ratio - 1, > 0) the piece's audio length is."""
    if units >= guard["min_units"] and seconds < guard["min_s_per_unit"] * units:
        return guard["min_s_per_unit"] * units / max(seconds, 1e-3) - 1.0
    hi = guard["max_base_s"] + guard["max_s_per_unit"] * units
    return seconds / hi - 1.0 if seconds > hi else 0.0


def parse_guard(value) -> dict | None:
    if value in (None, False):
        return None
    if value is True:
        return dict(GUARD_DEFAULTS)
    if not isinstance(value, dict) or set(value) - set(GUARD_DEFAULTS):
        raise ValueError(f"voice config duration_guard must be true or an object with keys {sorted(GUARD_DEFAULTS)}")
    g = dict(GUARD_DEFAULTS, **value)
    for k, v in g.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            raise ValueError(f"voice config duration_guard.{k} must be a number >= 0")
    if type(g["retries"]) is not int or type(g["min_units"]) is not int:
        raise ValueError("voice config duration_guard retries and min_units must be integers")
    return g


class Engine:
    def __init__(self, model_dir: str, cache_mb: int, max_chars: int, voices: str = None, s3tokenizer: str = None,
                 voice_config: dict = None):
        self.model_dir, self.cache_mb, self.max_chars = model_dir, cache_mb, max_chars
        self.voices_file, self.s3tokenizer = voices, s3tokenizer
        self.single = voice_config
        self.refiner = Refiner(voice_config.get("refiner") or parse_refiner(True), voice_config) \
            if voice_config else None
        if voice_config and voice_config.get("max_chars"):
            self.max_chars = voice_config["max_chars"]
        self.ready = False
        self.sr = SR   # replaced by the model's own rate once it is loaded
        self.pool = cf.ThreadPoolExecutor(1)
        self.pool.submit(self._load).result()

    def _load(self):
        import mlx.core as mx

        if self.s3tokenizer:  # CosyVoice3's speech tokenizer is fetched from the Hub unless pointed at a local copy
            import mlx_audio.codec.models.s3tokenizer.model_v3 as s3v3
            s3v3.fetch_from_hub = lambda repo: Path(self.s3tokenizer)
        from mlx_audio.tts.utils import load_model

        mx.set_cache_limit(self.cache_mb << 20)
        t = time.time()
        self.model = load_model(self.model_dir)
        if getattr(self.model.config, "model_type", None) == "cosyvoice3":
            self.kind = "cosyvoice3"
            spec = json.loads(Path(self.voices_file).read_text())
            self.prompts = {name: (decode_audio((Path(self.voices_file).parent / v["wav"]).read_bytes()), v["text"])
                            for name, v in spec.items()}
            self.speakers = list(self.prompts)
        elif getattr(self.model.config, "model_type", None) == "fish_drama3":
            self.kind = "fish_drama3"
            self.sr = int(self.model.sample_rate)
            self.prompts = {}
            if self.voices_file:
                spec = json.loads(Path(self.voices_file).read_text())
                self.prompts = {name: (decode_audio((Path(self.voices_file).parent / v["wav"]).read_bytes(), self.sr),
                                       v["text"]) for name, v in spec.items()}
            self.speakers = list(self.prompts)
        else:
            self.kind = getattr(self.model.config, "tts_model_type", "base")
            self.speakers = sorted(s.lower() for s in (self.model.supported_speakers or []))
            self.sr = int(getattr(self.model, "sample_rate", None) or SR)   # 24 kHz (12 Hz tokenizer)
        if self.single and (self.kind != "custom_voice" or self.single["speaker"] not in self.speakers):
            raise SystemExit("--voice-config needs a custom_voice checkpoint whose speakers include the configured "
                             f"speaker (checkpoint: {self.kind}, {len(self.speakers)} speakers)")
        mx.clear_cache()
        log.info("loaded %s (%s, %d Hz) in %.1f s, speakers %s", self.model_dir, self.kind, self.sr, time.time() - t,
                 self.speakers)
        self.ready = True

    def options(self, req: dict) -> dict:
        text = req.get("input")
        if not isinstance(text, str) or not text.strip():
            raise BadRequest("input is required")
        if len(text) > MAX_INPUT:
            raise BadRequest(f"input is longer than {MAX_INPUT} characters")
        if self.single:
            return self._single_options(req, text)
        opts = {"pieces": split_text(text, self.max_chars), "instruct": (req.get("instructions") or "").strip() or None}
        if self.kind == "fish_drama3":
            return self._drama_options(req, text, opts)
        lang = str(req.get("language") or "auto").lower()
        opts["language"] = LANGUAGES.get(lang, lang)
        if self.kind == "custom_voice":
            voice = req.get("voice") or "vivian"
            if isinstance(voice, dict):
                voice = voice.get("id") or voice.get("name") or "vivian"
            voice = str(voice).lower()
            voice = OPENAI_VOICES.get(voice, voice)
            if voice not in self.speakers:
                raise BadRequest(f"unknown voice {voice!r}; presets: {', '.join(self.speakers)}; "
                                 f"OpenAI names: {', '.join(OPENAI_VOICES)}")
            opts["voice"] = voice
        elif self.kind == "voice_design":
            if not opts["instruct"]:
                raise BadRequest("this model creates a voice from `instructions` (a description of the voice)")
        elif self.kind == "cosyvoice3":
            if req.get("ref_audio"):
                ref = req["ref_audio"]
                if ref.startswith("data:"):
                    ref = ref.split(",", 1)[1]
                try:
                    audio = decode_audio(base64.b64decode(ref, validate=False))
                except ValueError:
                    raise BadRequest("ref_audio is not valid base64")
                if not 1.0 <= len(audio) / SR <= 30.0:
                    raise BadRequest("ref_audio must be 1-30 s long")
                opts["ref_audio"], opts["ref_text"] = audio, (req.get("ref_text") or "").strip() or None
            else:
                voice = req.get("voice") or self.speakers[0]
                if isinstance(voice, dict):
                    voice = voice.get("id") or voice.get("name") or self.speakers[0]
                voice = str(voice).lower()
                if voice in OPENAI_VOICES:
                    voice = self.speakers[0]
                if voice not in self.prompts:
                    raise BadRequest(f"unknown voice {voice!r}; voices: {', '.join(self.speakers)} "
                                     "(or send ref_audio, optionally with ref_text)")
                opts["ref_audio"], opts["ref_text"] = self.prompts[voice]
            if opts["instruct"]:
                opts["ref_text"] = None
        else:
            ref, ref_text = req.get("ref_audio"), (req.get("ref_text") or "").strip()
            if not ref or not ref_text:
                raise BadRequest("this model clones a voice: send ref_audio (base64 / data URL) and ref_text")
            if ref.startswith("data:"):
                ref = ref.split(",", 1)[1]
            try:
                raw = base64.b64decode(ref, validate=False)
            except ValueError:
                raise BadRequest("ref_audio is not valid base64")
            audio = decode_audio(raw)
            # Up to REF_MAX_S (2026-11-30, reports/tts.md): the speech-tokenizer encoder runs in 10 s chunks, so
            # memory no longer grows with the reference (wired peak +4594 MiB at 600 s, first audio 2.5 s); the limit
            # is the talker: a 1200 s reference made it run away (33.8 s of audio for a 4 s sentence) and its
            # context is 32768 positions (12.5 per second of reference + the transcript).
            if not 1.0 <= len(audio) / SR <= REF_MAX_S:
                raise BadRequest(f"ref_audio must be 1-{REF_MAX_S:.0f} s long (3-20 s works best)")
            opts["ref_audio"], opts["ref_text"] = audio, ref_text
        return self._sampling(req, opts)

    @staticmethod
    def _sampling(req: dict, opts: dict) -> dict:
        speed = float(req.get("speed") or 1.0)
        if not 0.25 <= speed <= 4.0:
            raise BadRequest("speed must be between 0.25 and 4.0")
        opts["speed"] = speed
        if req.get("temperature") is not None:
            opts["temperature"] = float(req["temperature"])
        if req.get("top_p") is not None:
            top_p = float(req["top_p"])
            if not 0.0 < top_p <= 1.0:
                raise BadRequest("top_p must be in (0, 1]")
            opts["top_p"] = top_p
        if req.get("seed") is not None:
            opts["seed"] = int(req["seed"])
        return opts

    def _single_options(self, req: dict, text: str) -> dict:
        """Single-voice mode (--voice-config): one public voice name, no cloning, optional instructions."""
        cfg = self.single
        sent = [k for k in CLONE_KEYS if req.get(k) not in (None, "", [])]
        if sent:
            raise BadRequest(f"this model has one built-in voice and does not clone: remove {', '.join(sent)}")
        voice = req.get("voice")
        if isinstance(voice, dict):
            voice = voice.get("id") or voice.get("name")
        name = "" if voice is None else str(voice).strip()
        if name not in ("", "default", cfg["voice"]):
            aliases = cfg.get("voice_aliases") or parse_aliases(None)
            if name.lower() not in aliases:
                raise BadRequest(f"this model has one voice: {cfg['voice']!r} (or leave `voice` out; "
                                 "OpenAI voice names are aliases of it)")
            defaults = aliases[name.lower()]
            if defaults:   # per-alias defaults (ALIAS_KEYS; none yet): the request's own values win
                req = dict(defaults, **{k: v for k, v in req.items() if v is not None})
        instruct = (req.get("instructions") or "").strip() or None
        if instruct and not cfg["instructions"]:
            raise BadRequest("this model's voice does not take `instructions`")
        flag = req.get("normalize")
        if flag is not None and type(flag) is not bool:
            raise BadRequest("normalize must be true or false")
        raw = text
        # text_map first (it unifies spellings of names to the form the checkpoint learned), then TN, so TN never
        # rewrites a name before the map sees it (e.g. an all-caps name with a doubled letter would be spelled)
        text = map_text(text, cfg["text_map"])
        if cfg.get("normalize") and flag is not False:
            text = textnorm.model_text(text, cfg["normalize"])
        if DEBUG_INPUT_LOG and os.path.exists(DEBUG_INPUT_LOG):
            try:
                with open(DEBUG_INPUT_LOG, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"t": round(time.time(), 3), "input": raw, "model_input": text},
                                       ensure_ascii=False) + "\n")
            except OSError:
                pass
        if cfg.get("inline_tags") == "drop":
            text = _TAG.sub("，" if cfg.get("punctuation") == "prosodic" else "", text)
        if cfg.get("punctuation") == "prosodic":
            text = normalize_punctuation(text, cfg.get("clause_max_chars"))
        if cfg.get("inline_tags") == "canonical":
            text = canonicalize_tags(text)
        opts = {"pieces": split_text(text, self.max_chars), "instruct": instruct,
                "language": cfg["language"], "voice": cfg["speaker"]}
        if cfg.get("duration_guard"):
            opts["guard"] = cfg["duration_guard"]
        return self._sampling(req, opts)

    def _drama_options(self, req: dict, text: str, opts: dict) -> dict:
        if opts["instruct"]:
            raise BadRequest("Drama 3 takes delivery cues inline in the text, e.g. [whispers], not `instructions`")
        opts["pieces"] = [text.strip()]  # the model chunks long text itself, keeping one voice
        opts["ref_audio"] = opts["ref_text"] = None
        if req.get("ref_audio"):
            opts["ref_audio"], opts["ref_text"] = self._drama_refs(req)
        elif isinstance(req.get("voice"), list):
            # one built-in voice per speaker: entry i is speaker i
            names = [str(v or "").lower() for v in req["voice"]]
            unknown = [v for v in names if v not in self.prompts]
            if not names or unknown or len(names) > 16:
                raise BadRequest(f"voice as an array takes 1-16 built-in voices ({', '.join(self.speakers) or 'none'})"
                                 f", entry i = speaker i" + (f"; unknown: {unknown}" if unknown else ""))
            opts["ref_audio"] = [self.prompts[v][0] for v in names]
            opts["ref_text"] = [f"<|speaker:{i}|> {self.prompts[v][1]}" for i, v in enumerate(names)]
        else:
            voice = req.get("voice")
            if isinstance(voice, dict):
                voice = voice.get("id") or voice.get("name")
            voice = str(voice or "").lower()
            if voice in self.prompts:
                opts["ref_audio"], opts["ref_text"] = self.prompts[voice]
            elif voice not in ("", "none", "auto") and voice not in OPENAI_VOICES:
                raise BadRequest(f"unknown voice {voice!r}; built-in: {', '.join(self.speakers) or 'none'}; "
                                 "or send ref_audio + ref_text; OpenAI names and none let the model choose")
        return self._sampling(req, opts)

    def _drama_refs(self, req: dict):
        """ref_audio / ref_text (/ ref_speaker) -> (audio, transcript), or lists of them when ref_audio is an array."""
        from mlx_audio.tts.models.fish_drama3.chunking import SPEAKER_TAG, validate_text

        refs, texts, speakers = req["ref_audio"], req.get("ref_text"), req.get("ref_speaker")
        single = isinstance(refs, str)
        if single:
            refs = [refs]
        if not isinstance(refs, list) or not all(isinstance(r, str) and r for r in refs):
            raise BadRequest("ref_audio must be a base64 / data URL string or an array of them")
        if not single and not refs:
            raise BadRequest("ref_audio is an empty array")
        if texts is None or isinstance(texts, str):
            texts = [texts]
        if not isinstance(texts, list) or len(texts) != len(refs):
            raise BadRequest(f"ref_audio has {len(refs)} clip(s) but ref_text has "
                             f"{len(texts) if isinstance(texts, list) else 'no'} transcript(s); each clip needs its "
                             "exact transcript")
        if speakers is not None:
            speakers = [speakers] if isinstance(speakers, int) else speakers
            if (not isinstance(speakers, list) or len(speakers) != len(refs)
                    or not all(type(k) is int and 0 <= k <= 15 for k in speakers)):
                raise BadRequest("ref_speaker must be an int 0-15, or an array of them as long as ref_audio")
        audios, out, total = [], [], 0.0
        for i, (ref, text) in enumerate(zip(refs, texts)):
            where = "ref_audio" if single else f"ref_audio[{i}]"
            text = (text or "").strip() if isinstance(text, str) or text is None else None
            if not text:
                raise BadRequest(f"{where} needs its exact transcript in ref_text")
            if speakers is not None:
                tag = SPEAKER_TAG.match(text)
                if tag and int(tag.group(1)) != speakers[i]:
                    raise BadRequest(f"{where}: ref_text starts with {tag.group(0)} but ref_speaker is {speakers[i]}")
                if not tag:
                    text = f"<|speaker:{speakers[i]}|> {text}"
            validate_text(text, "ref_text" if single else f"ref_text[{i}]")  # ValueError -> 400
            if ref.startswith("data:"):
                ref = ref.split(",", 1)[1]
            try:
                audio = decode_audio(base64.b64decode(ref, validate=False), self.sr)
            except ValueError:
                raise BadRequest(f"{where} is not valid base64")
            except BadRequest as e:
                raise BadRequest(f"{where}: {e}" if not single else str(e))
            seconds = len(audio) / self.sr
            if seconds < DRAMA_REF_MIN_S:
                raise BadRequest(f"{where} must be at least {DRAMA_REF_MIN_S:g} s long "
                                 f"(got {seconds:.1f} s; 10-30 s per voice works well)")
            total += seconds
            if total > DRAMA_REF_TOTAL_S:
                raise BadRequest(f"the references add up to more than {DRAMA_REF_TOTAL_S:g} s (longer ones would "
                                 "delay the first audio past the proxy's 240 s timeout)")
            audios.append(audio)
            out.append(text)
        return (audios[0], out[0]) if single else (audios, out)

    def _guarded_piece(self, i: int, n: int, piece: str, opts: dict, kw: dict, guard: dict, out: "queue.Queue"):
        """Single-voice duration guard: generate the whole piece, regenerate it with the next seed while its length is
        implausible (guard_verdict), send the first plausible attempt (or the closest one)."""
        import mlx.core as mx

        units = speech_units(piece)
        retries = 0 if opts.get("temperature") == 0 else guard["retries"]
        best = None
        for attempt in range(retries + 1):
            if attempt:
                if "seed" in opts:
                    mx.random.seed(opts["seed"] + attempt)
                opts["guard_retries"] = opts.get("guard_retries", 0) + 1
            audio = [np.array(r.audio, dtype=np.float32) for r in self.model.generate_custom_voice(
                text=piece, speaker=opts["voice"], language=opts["language"], instruct=opts["instruct"], **kw)]
            seconds = sum(len(a) for a in audio) / self.sr
            off = guard_verdict(seconds, units, guard)
            if off:
                log.warning("duration guard: piece %d/%d attempt %d/%d: %.2f s for %d units (%.3f s/unit) is "
                            "implausible%s", i + 1, n, attempt + 1, retries + 1, seconds, units,
                            seconds / max(units, 1), ", retrying with the next seed" if attempt < retries else "")
            if best is None or off < best[0]:
                best = (off, attempt, audio)
            if not off:
                break
        if best[1] or best[0]:
            log.info("duration guard: piece %d/%d sends attempt %d (%s)", i + 1, n, best[1] + 1,
                     "plausible" if not best[0] else "closest, all implausible")
        for a in best[2]:
            out.put(a)

    def stream(self, opts: dict, out: "queue.Queue"):
        """Runs on the worker thread: puts float32 chunks, then None (or an Exception)."""
        import mlx.core as mx

        try:
            if "seed" in opts:
                mx.random.seed(opts["seed"])
            kw = {"stream": True, "streaming_interval": 0.32}
            for key in ("temperature", "top_p"):
                if key in opts:
                    kw[key] = opts[key]
            if self.kind == "fish_drama3":
                kw.pop("max_tokens", None)
                for r in self.model.generate(text=opts["pieces"][0], ref_audio=opts["ref_audio"],
                                             ref_text=opts["ref_text"], **kw):
                    out.put(np.array(r.audio, dtype=np.float32))
                out.put(None)
                return
            guard = opts.get("guard")
            for i, piece in enumerate(opts["pieces"]):
                # 12.5 codec frames/s; normal speech needs <= 3 frames per CJK character and < 1 per Latin letter.
                # The cap stops a degenerate generation (e.g. a clone prompt whose transcript does not match the
                # audio) after a bounded length instead of the 8192-frame (11 min) default.
                kw["max_tokens"] = 50 + 6 * len(piece)
                if guard:
                    self._guarded_piece(i, len(opts["pieces"]), piece, opts, kw, guard, out)
                    continue
                if self.kind == "custom_voice":
                    gen = self.model.generate_custom_voice(text=piece, speaker=opts["voice"],
                                                           language=opts["language"], instruct=opts["instruct"], **kw)
                elif self.kind == "voice_design":
                    gen = self.model.generate_voice_design(text=piece, instruct=opts["instruct"],
                                                           language=opts["language"], **kw)
                elif self.kind == "cosyvoice3":
                    # Speech tokens are capped at 20 x the piece's text tokens inside the model (as upstream), and
                    # the piece is split into sentences there; one result per sentence.
                    gen = self.model.generate(text=piece, ref_audio=mx.array(opts["ref_audio"]),
                                              ref_text=opts["ref_text"], instruct_text=opts["instruct"], verbose=False)
                else:
                    gen = self.model.generate(text=piece, ref_audio=mx.array(opts["ref_audio"]),
                                              ref_text=opts["ref_text"], lang_code=opts["language"], **kw)
                for r in gen:
                    out.put(np.array(r.audio, dtype=np.float32))
            out.put(None)
        except Exception as e:
            log.exception("generation failed")
            out.put(e)
        finally:
            mx.clear_cache()


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        # HTTPServer.server_bind calls socket.getfqdn(), which can block ~35 s on this Mac; the name is unused.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def wav_header(sr: int) -> bytes:
    """Streaming 32-bit float WAV header (sizes unknown: 0xFFFFFFFF, as ffmpeg and OpenAI do): WAVE_FORMAT_IEEE_FLOAT,
    an 18-byte fmt chunk and the fact chunk that non-PCM WAV files carry."""
    return (b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE"
            + b"fmt " + struct.pack("<IHHIIHHH", 18, 3, 1, sr, sr * 4, 4, 32, 0)
            + b"fact" + struct.pack("<II", 4, 0xFFFFFFFF)
            + b"data" + struct.pack("<I", 0xFFFFFFFF))


def f32(chunk: np.ndarray) -> bytes:
    return np.ascontiguousarray(chunk, dtype="<f4").tobytes()


def s16(chunk: np.ndarray) -> bytes:
    return (np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def max_bitrate(fmt: str, sr: int) -> int:
    """The highest mono bitrate (kbit/s) the encoder really produces at sample rate sr (ffmpeg clamps above it)."""
    if fmt == "mp3":   # MPEG-1 layer III (32-48 kHz) up to 320, MPEG-2 (16-24 kHz) 160, MPEG-2.5 (8-12 kHz) 64
        return 320 if sr >= 32000 else 160 if sr >= 16000 else 64
    if fmt == "aac":   # ffmpeg's aac: at most 6144 bits per channel per 1024-sample frame
        return 6144 * sr // 1024 // 1000
    return 256         # libopus: 256 kbit/s per channel


def parse_bitrate(req: dict, fmt: str, sr: int):
    """kbit/s for a lossy format: the request's `bitrate` ("192", 192, "192k"), else the encoder's highest."""
    value = req.get("bitrate")
    if fmt not in BITRATES:
        if value not in (None, ""):
            raise BadRequest(f"bitrate applies to {', '.join(BITRATES)}; {fmt} is not compressed lossily")
        return None
    low, high = BITRATES[fmt], max_bitrate(fmt, sr)
    if value in (None, ""):
        return high
    try:
        kbps = int(str(value).lower().rstrip("k"))
    except ValueError:
        raise BadRequest("bitrate must be a number of kbit/s")
    if not low <= kbps <= high:
        raise BadRequest(f"{fmt} bitrate must be {low}-{high} kbit/s at this model's {sr} Hz")
    return kbps


class Handler(BaseHTTPRequestHandler):
    server_version = "local-tts-server"
    protocol_version = "HTTP/1.1"

    def _send(self, status, ctype, body):
        if not isinstance(body, (bytes, str)):
            body = json.dumps(body, ensure_ascii=False)
        if isinstance(body, str):
            body = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, message, kind="invalid_request_error"):
        self._send(status, "application/json", {"error": {"message": message, "type": kind}})

    def do_GET(self):
        engine = self.server.engine
        path = self.path.split("?", 1)[0]  # llama-swap routes GETs by ?model=
        if path == "/health":
            self._send(200 if engine.ready else 503, "application/json",
                       {"status": "ok" if engine.ready else "loading"})
        elif path == "/v1/models":
            self._send(200, "application/json", {"object": "list", "data": [
                {"id": self.server.model_id, "object": "model", "owned_by": "local"}]})
        elif path == "/v1/audio/voices" and engine.single:
            aliases = engine.single.get("voice_aliases") or parse_aliases(None)
            extra = {k: engine.single["voice"] for k in aliases if k not in OPENAI_VOICES}
            self._send(200, "application/json", {"kind": "single", "voices": [engine.single["voice"]],
                                                 "openai_voices": {k: engine.single["voice"] for k in OPENAI_VOICES},
                                                 **({"aliases": extra} if extra else {}),
                                                 "instructions": engine.single["instructions"],
                                                 "inline_tags": engine.single["inline_tags"],
                                                 "tags": engine.single.get("tags") or [],
                                                 "normalize": bool(engine.single.get("normalize")), "refine": {
                                                     "default": engine.refiner.cfg["default"],
                                                     "breath": engine.refiner.cfg["breath"],
                                                     "methods": engine.refiner.methods}})
        elif path == "/v1/audio/voices":
            mapped = ({k: engine.speakers[0] for k in OPENAI_VOICES} if engine.kind == "cosyvoice3"
                      else {k: "(model's choice)" for k in OPENAI_VOICES} if engine.kind == "fish_drama3"
                      else OPENAI_VOICES if engine.speakers else {})
            self._send(200, "application/json", {"kind": engine.kind, "voices": engine.speakers,
                                                 "openai_voices": mapped})
        else:
            self._error(404, f"unknown path {self.path}")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path != "/v1/audio/speech":
            return self._error(404, f"unknown path {self.path}")
        try:
            req = json.loads(body or b"{}")
            if not isinstance(req, dict):
                raise BadRequest("body must be a JSON object")
            fmt = str(req.get("response_format") or DEFAULT_FORMAT).lower()
            if fmt not in CTYPES:
                raise BadRequest(f"response_format must be one of {', '.join(CTYPES)}")
            sse = str(req.get("stream_format") or "audio").lower() == "sse"
            for flag in ("refine_only", "refine", "refine_breath", "normalize"):
                if req.get(flag) is not None and type(req.get(flag)) is not bool:
                    raise BadRequest(f"{flag} must be true or false")
            if req.get("refine_breath") and not (req.get("refine_only") or req.get("refine")):
                raise BadRequest("refine_breath needs refine_only or refine")
            if req.get("refine_only"):
                return self._send(200, "application/json", self._refine(req))
            opts = self.server.engine.options(req)           # validate everything before a refine call
            opts["bitrate"] = parse_bitrate(req, fmt, self.server.engine.sr)
            if req.get("refine") and self.server.engine.ready:
                req = dict(req, input=self._refine(req)["refined"])
                opts = self.server.engine.options(req)
                opts["bitrate"] = parse_bitrate(req, fmt, self.server.engine.sr)
        except (BadRequest, ValueError, TypeError) as e:
            return self._error(400, str(e))
        if not self.server.engine.ready:
            return self._error(503, "model is still loading", "server_error")
        self._speech(opts, fmt, sse)

    def _refine(self, req: dict) -> dict:
        """refine_only / refine: the refined text (Refiner) of `input`; refine_method rules|llm overrides the config."""
        refiner = self.server.engine.refiner
        if refiner is None:
            raise BadRequest("refine needs a single-voice model (--voice-config)")
        text = req.get("input")
        if not isinstance(text, str) or not text.strip():
            raise BadRequest("input is required")
        if len(text) > MAX_INPUT:
            raise BadRequest(f"input is longer than {MAX_INPUT} characters")
        method = req.get("refine_method")
        if method not in (None, "", "rules", "llm"):
            raise BadRequest("refine_method must be 'rules' or 'llm'")
        breath = req.get("refine_breath")
        if breath and self.server.engine.single.get("inline_tags") == "drop":
            raise BadRequest("refine_breath: this voice drops inline [tags] (inline_tags 'drop')")
        refined, info = refiner.refine(text, method or None, breath, req.get("normalize") is not False)
        out = {"object": "audio.speech.refined", "model": self.server.model_id, "input": text, "refined": refined,
               **info}
        if self.server.engine.single.get("inline_tags") == "drop" and _TAG.search(refined):
            out["note"] = "this voice drops inline [tags] at synthesis (a short pause in prosodic mode)"
        log.info("refine: %d -> %d chars, %s%s in %.2f s", len(text), len(refined), info["method"],
                 f" (fallback: {info['fallback']})" if info.get("fallback") else "", info["seconds"])
        return out

    def _speech(self, opts, fmt, sse):
        chunks = queue.Queue()
        t0 = time.time()
        self.server.engine.pool.submit(self.server.engine.stream, opts, chunks)
        first = chunks.get()
        if isinstance(first, Exception):
            return self._error(500, f"generation failed: {first}", "server_error")
        sr = self.server.engine.sr
        out_sr = 48000 if fmt == "opus" else sr
        ctype = CTYPES[fmt] + (f";rate={sr};channels=1" if fmt == "pcm" else "")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if sse else ctype)
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-First-Chunk-Seconds", f"{time.time() - t0:.3f}")
        self.send_header("X-Sample-Rate", str(out_sr))
        self.send_header("X-Channels", "1")
        self.send_header("X-Sample-Format", SAMPLE_FORMAT.get(fmt, f"{fmt} {opts['bitrate']}k"))
        self.end_headers()

        def write(data: bytes):
            if data:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()

        def emit(data: bytes):
            if sse:
                event = {"type": "speech.audio.delta", "audio": base64.b64encode(data).decode()}
                write(f"data: {json.dumps(event)}\n\n".encode())
            else:
                write(data)

        direct = opts["speed"] == 1.0 and fmt in ("wav", "pcm")
        pack = s16 if fmt == "pcm" and direct else f32   # ffmpeg always gets the float samples
        encoder = reader = None
        if not direct:
            args = [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(sr),
                    "-ac", "1", "-i", "pipe:0"]
            if opts["speed"] != 1.0:
                args += ["-filter:a", atempo(opts["speed"])]
            args += ENCODE[fmt]
            if opts["bitrate"]:
                args += ["-b:a", f"{opts['bitrate']}k"]
            if fmt == "opus":
                args += ["-ar", "48000"]
            encoder = subprocess.Popen(args + ["pipe:1"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

            def pump():
                gone = False
                while data := encoder.stdout.read1(16384):
                    if gone:
                        continue  # keep draining so ffmpeg never blocks
                    try:
                        emit(data)
                    except (BrokenPipeError, ConnectionResetError):
                        gone = True
            reader = threading.Thread(target=pump, daemon=True)
            reader.start()
        elif fmt == "wav":
            emit(wav_header(sr))
        samples, chunk, failed = 0, first, None
        try:
            while chunk is not None:
                if isinstance(chunk, Exception):
                    failed = chunk
                    break
                samples += len(chunk)
                if direct:
                    emit(pack(chunk))
                else:
                    encoder.stdin.write(pack(chunk))
                    encoder.stdin.flush()
                chunk = chunks.get()
        except (BrokenPipeError, ConnectionResetError):
            failed = "client disconnected"
            while chunk is not None and not isinstance(chunk, Exception):
                chunk = chunks.get()  # let the worker finish this request
        finally:
            if encoder is not None:
                encoder.stdin.close()
                reader.join()
                encoder.wait()
        try:
            if sse and failed is None:
                write(f"data: {json.dumps({'type': 'speech.audio.done'})}\n\n".encode())
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        log.info("speech: %d pieces, %.2f s audio in %.2f s%s%s", len(opts["pieces"]), samples / sr, time.time() - t0,
                 f", duration guard retries {opts['guard_retries']}" if opts.get("guard_retries") else "",
                 f" FAILED: {failed}" if failed else "")

    def log_message(self, fmt, *args):
        log.info("%s %s", self.address_string(), fmt % args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--cache-mb", type=int, default=512)
    ap.add_argument("--max-chars", type=int, default=220)
    ap.add_argument("--voices", help="CosyVoice3 / Drama 3: JSON of built-in prompt voices {name: {wav, text}}")
    ap.add_argument("--s3tokenizer", help="CosyVoice3: local speech_tokenizer_v3 MLX directory")
    ap.add_argument("--voice-config", help="single-voice mode: JSON settings file (module docstring)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stderr)
    server = Server((a.host, a.port), Handler)
    server.model_id = a.model_id
    server.engine = Engine(a.model, a.cache_mb, a.max_chars, a.voices, a.s3tokenizer,
                           load_voice_config(a.voice_config) if a.voice_config else None)
    log.info("serving %s on %s:%d", a.model_id, a.host, a.port)
    server.serve_forever()


if __name__ == "__main__":
    main()

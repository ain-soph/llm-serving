"""Serve MOSS audio understanding checkpoints through OpenAI chat completions.

Requests are batched: HTTP threads decode audio and render the chat, one scheduler thread owns the model and runs
mlx-audio's continuous-batching generator (moss_music.batch.BatchGenerator), so concurrent requests share every
decode step. A request alone in the batch runs exactly the single-sequence path (bit-identical tokens)."""

import argparse
import base64
import json
import logging
import math
import os
import queue
import resource
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import uuid

import mlx.core as mx
from mlx_audio.lm.generate import StreamingDetokenizer
from mlx_audio.lm.sample_utils import make_logits_processors
from mlx_audio.stt.models.moss_music.batch import BatchGenerator, GenerationRequest
from mlx_audio.stt.models.moss_music.processor import ProcessorOutput
from mlx_audio.utils import base_load_model
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "asr"))
from http_api import BadRequest, Handler as AudioHandler, Server


LOG = logging.getLogger("moss")
AUDIO_SPAN = "<|audio_bos|><|AUDIO|><|audio_eos|>"
SAMPLE_RATE = 16000
# The only limits are real ones (user 2026-11-29: no artificial API caps):
# - CONTEXT: the language model's max_position_embeddings (40960), read from the checkpoint at startup.
# - Audio: the encoder emits 12.5 tokens per second (100 mel frames/s, three stride-2 convolutions) plus
#   time-marker digits, so more than CONTEXT / 12.5 seconds (~3277 s) per request can never fit the context;
#   decoding stops there instead of holding hours of samples in memory. The exact token count is checked later.
# - MAX_BODY: room for that much audio as base64 uncompressed 48 kHz stereo 16-bit WAV (~0.84 GiB).
CONTEXT = 40960
AUDIO_TOKENS_PER_SECOND = 12.5
MAX_BODY = 1024 * 1024 * 1024
DEFAULT_MAX_TOKENS = 1024
DECODE_TIMEOUT = 600
# Batching defaults (benchmark in reports/moss-8b.md). The KV budget is one full context: rows x longest row
# (prompt + max_tokens) <= CONTEXT positions, which bounds the memory of any batch (measured peak 26.3 GB MLX).
# 64 rows gave the best continuous throughput on 30 s windows (5.4 windows/s vs 1.0 alone); more rows only fit
# when prompt + max_tokens is under 640 positions and did not help.
MAX_BATCH = 64


def max_audio_samples():
    return math.ceil(CONTEXT / AUDIO_TOKENS_PER_SECOND) * SAMPLE_RATE


def decode_audio(part, remaining_samples):
    if part.get("type") == "input_audio":
        source = part.get("input_audio")
        encoded = source.get("data") if isinstance(source, dict) else None
    else:
        source = part.get("audio_url")
        url = source.get("url") if isinstance(source, dict) else source
        encoded = None
        if isinstance(url, str):
            header, sep, data = url.partition(",")
            if sep and header.startswith("data:audio/") and header.endswith(";base64"):
                encoded = data
    if not isinstance(encoded, str) or not encoded:
        raise BadRequest("audio must be supplied as base64 input_audio or an audio data URL")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise BadRequest("invalid base64 audio") from exc
    try:
        result = subprocess.run(
            [
                os.environ.get("FFMPEG", "ffmpeg"), "-nostdin", "-loglevel", "error",
                "-protocol_whitelist", "pipe", "-threads", "1", "-i", "pipe:0",
                "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
                "-t", str((remaining_samples + SAMPLE_RATE // 10) / SAMPLE_RATE),
                "-f", "f32le", "pipe:1",
            ],
            input=raw, capture_output=True, timeout=DECODE_TIMEOUT, check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise BadRequest("could not decode audio") from exc
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if len(samples) > remaining_samples:
        raise BadRequest(
            f"audio longer than {max_audio_samples() // SAMPLE_RATE} seconds per request cannot fit the "
            f"{CONTEXT}-token context ({AUDIO_TOKENS_PER_SECOND} audio tokens per second)"
        )
    if len(samples) < SAMPLE_RATE // 20 or not np.isfinite(samples).all():
        raise BadRequest("audio must contain at least 0.05 seconds of finite samples")
    return samples


def chat_input(messages):
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a nonempty list")
    rendered, audio = [], []
    remaining_samples = max_audio_samples()
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant"):
            raise BadRequest("message role must be system, user or assistant")
        role, content = message["role"], message.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if not isinstance(content, list):
            raise BadRequest("message content must be text or a list of text and audio parts")
        parts = []
        for part in content:
            if not isinstance(part, dict):
                raise BadRequest("message parts must be objects")
            kind = part.get("type")
            if kind == "text" and isinstance(part.get("text"), str):
                value = part["text"]
                if "<|AUDIO|>" in value or "<|audio_bos|>" in value or "<|audio_eos|>" in value:
                    raise BadRequest("supply audio as a separate content part")
                parts.append(value)
            elif kind in ("input_audio", "audio_url") and role == "user":
                waveform = decode_audio(part, remaining_samples)
                audio.append(waveform)
                remaining_samples -= len(waveform)
                parts.append(AUDIO_SPAN)
            else:
                raise BadRequest("expected text or a user audio part")
        rendered.append({"role": role, "content": "\n".join(parts)})
    if not any(message["role"] == "user" for message in rendered):
        raise BadRequest("a user message is required")
    return rendered, audio


def generation_options(body):
    """Sampling options; every field is optional and only its mathematical domain is checked. Without them the
    request is greedy with up to DEFAULT_MAX_TOKENS tokens (fewer when the prompt leaves less context)."""
    max_tokens = body.get("max_completion_tokens")
    if max_tokens is None:
        max_tokens = body.get("max_tokens")
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
        raise BadRequest("max_completion_tokens must be a positive integer")
    options = {"max_tokens": max_tokens}

    def number(key, default, valid, domain):
        value = body.get(key)
        if value is None:
            return default
        if type(value) not in (float, int) or not math.isfinite(value) or not valid(value):
            raise BadRequest(f"{key} must be {domain}")
        return value

    def integer(key, default, low):
        value = body.get(key)
        if value is None:
            return default
        if type(value) is not int or value < low:
            raise BadRequest(f"{key} must be an integer >= {low}")
        return value

    options["temperature"] = number("temperature", 0, lambda v: v >= 0, "a number >= 0")
    options["top_p"] = number("top_p", 1, lambda v: 0 < v <= 1, "in (0, 1]")
    options["min_p"] = number("min_p", 0, lambda v: 0 <= v <= 1, "in [0, 1]")
    options["top_k"] = integer("top_k", 0, 0)
    options["n"] = integer("n", 1, 1)
    seed = body.get("seed")
    if seed is not None and type(seed) is not int:
        raise BadRequest("seed must be an integer")
    options["seed"] = seed
    penalties = {
        "repetition_penalty": number("repetition_penalty", None, lambda v: v > 0, "a number > 0"),
        "presence_penalty": number("presence_penalty", None, lambda v: True, "a finite number"),
        "frequency_penalty": number("frequency_penalty", None, lambda v: True, "a finite number"),
    }
    for key in ("repetition_context_size", "presence_context_size", "frequency_context_size"):
        penalties[key] = integer(key, 20, 1)
    bias = body.get("logit_bias")
    if bias is not None:
        try:
            if not isinstance(bias, dict):
                raise ValueError
            bias = {int(token): float(value) for token, value in bias.items()}
            if not all(math.isfinite(v) for v in bias.values()) or min(bias, default=0) < 0:
                raise ValueError
        except (TypeError, ValueError):
            raise BadRequest("logit_bias must map token ids to finite numbers") from None
    penalties["logit_bias"] = bias or None
    options["penalties"] = penalties
    return options


def load_model(path):
    kind = json.loads((path / "config.json").read_text())["model_type"]
    if kind not in ("moss_audio", "moss_music"):
        raise ValueError(f"unsupported MOSS checkpoint type {kind}")
    mx.set_cache_limit(512 * 1024 * 1024)
    return base_load_model(
        path, category="stt", model_remapping={}, model_type="moss_music", strict=True,
    )


def process(model, messages, audio):
    """Token ids and mel features of a rendered chat (runs on the scheduler thread: it uses the GPU)."""
    processor = model._ensure_processor()
    prompt = processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    if audio:
        return processor(text=prompt, audio=audio)
    ids = mx.array(processor.tokenizer.encode(prompt, add_special_tokens=False), dtype=mx.int32)
    return ProcessorOutput(input_ids=ids, audio_input_mask=ids == model.config.audio_token_id)


def requests_for(model, job, processed):
    """One GenerationRequest per choice, after the context check (fills the default max_tokens)."""
    options = job.options
    prompt_tokens = len(processed.input_ids)
    if prompt_tokens >= CONTEXT:
        raise BadRequest(f"the prompt has {prompt_tokens} tokens; the context holds {CONTEXT}")
    if options["max_tokens"] is None:
        options["max_tokens"] = min(DEFAULT_MAX_TOKENS, CONTEXT - prompt_tokens)
    elif prompt_tokens + options["max_tokens"] > CONTEXT:
        raise BadRequest(
            f"prompt ({prompt_tokens} tokens) and max_completion_tokens exceed the {CONTEXT}-token context"
        )
    vocab = model.config.language_config.vocab_size
    if options["penalties"]["logit_bias"] and max(options["penalties"]["logit_bias"]) >= vocab:
        raise BadRequest(f"logit_bias token ids must be below {vocab}")
    seed = options["seed"]
    return [
        GenerationRequest(
            uid=(job, index), processed=processed, max_tokens=options["max_tokens"],
            temperature=options["temperature"], top_p=options["top_p"], top_k=options["top_k"],
            min_p=options["min_p"], logits_processors=make_logits_processors(**options["penalties"]),
            seed=None if seed is None else seed + index,
        )
        for index in range(options["n"])
    ], prompt_tokens


class Job:
    """One HTTP request: its inputs and the queue the scheduler answers on."""

    def __init__(self, messages, audio, options):
        self.messages, self.audio, self.options = messages, audio, options
        self.events = queue.Queue()
        self.cancelled = False


class Scheduler:
    """Owns the model; every MLX call happens on this thread."""

    def __init__(self, model, max_batch, max_kv_tokens):
        self.model = model
        self.generator = BatchGenerator(
            model, max_batch=max_batch, max_kv_tokens=max_kv_tokens, prefill_step_size=1024,
        )
        self.inbox = queue.Queue()
        threading.Thread(target=self.run, name="moss-scheduler", daemon=True).start()

    def submit(self, job):
        self.inbox.put(("submit", job))

    def cancel(self, job):
        job.cancelled = True
        self.inbox.put(("cancel", job))

    def _take(self, kind, job):
        if kind == "cancel":
            for index in range(job.options["n"]):
                self.generator.cancel((job, index))
            return
        if job.cancelled:
            return
        try:
            processed = process(self.model, job.messages, job.audio)
            job.audio = None
            requests, prompt_tokens = requests_for(self.model, job, processed)
        except (BadRequest, ValueError) as exc:
            job.events.put(("error", 400, str(exc)))
            return
        except Exception:
            LOG.exception("preparing a request failed")
            job.events.put(("error", 500, "chat completion failed"))
            return
        for request in requests:
            self.generator.insert(request)
        job.events.put(("start", prompt_tokens))

    def run(self):
        while True:
            try:
                item = self.inbox.get(block=not self.generator.has_work)
                while True:
                    self._take(*item)
                    item = self.inbox.get_nowait()
            except queue.Empty:
                pass
            if not self.generator.has_work:
                continue
            try:
                events = self.generator.step()
            except Exception:
                LOG.exception("generation step failed")
                jobs = {r.request.uid[0] for r in self.generator.rows}
                jobs |= {r.uid[0] for r in self.generator.pending}
                for job in jobs:
                    job.events.put(("error", 500, "chat completion failed"))
                self.generator = BatchGenerator(
                    self.model, max_batch=self.generator.max_batch,
                    max_kv_tokens=self.generator.max_kv_tokens, prefill_step_size=1024,
                )
                mx.clear_cache()
                continue
            for event in events:
                job, index = event.uid
                job.events.put(("token", index, event.token, event.finish_reason))


class ChoiceText:
    """Text deltas of one choice. <think> / </think> switch between reasoning_content and content; the end of
    sequence token is not counted (finish_reason "stop"); max_tokens gives "length"."""

    def __init__(self, tokenizer):
        self.start, self.end = (tokenizer.convert_tokens_to_ids(tag) for tag in ("<think>", "</think>"))
        self.detokenizer = StreamingDetokenizer(tokenizer, skip_special_tokens=True)
        self.channel = "content"
        self.reason = None
        self.count = 0

    def feed(self, token, finish=None):
        deltas = []
        if token is not None:
            self.count += 1
            if token in (self.start, self.end):
                self.detokenizer.finalize()
                if segment := self.detokenizer.last_segment:
                    deltas.append({self.channel: segment})
                self.detokenizer.reset()
                self.channel = "reasoning_content" if token == self.start else "content"
            else:
                self.detokenizer.add_token(token)
                if segment := self.detokenizer.last_segment:
                    deltas.append({self.channel: segment})
        if finish:
            self.reason = finish
            self.detokenizer.finalize()
            if segment := self.detokenizer.last_segment:
                deltas.append({self.channel: segment})
        return deltas


class Handler(AudioHandler):
    server_version = "local-moss-server"
    timeout = 60

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.close_connection = True
            return self._error(404, "unknown path")
        self.streaming_response = False
        job = None
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY:
                self.close_connection = True
                return self._error(413, f"expected JSON body of at most {MAX_BODY >> 20} MiB")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise BadRequest("expected a JSON object")
            if type(body.get("stream", False)) is not bool:
                raise BadRequest("stream must be a boolean")
            options = generation_options(body)
            messages, audio = chat_input(body.get("messages"))
            job = Job(messages, audio, options)
            self.server.scheduler.submit(job)
            event = job.events.get()
            if event[0] == "error":
                _, status, message = event
                return self._error(status, message, "invalid_request_error" if status == 400 else "server_error")
            self.complete(body, job, event[1])
        except (BadRequest, ValueError) as exc:
            if not self.streaming_response:
                self._error(400, str(exc))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Exception:
            LOG.exception("chat completion failed")
            if not self.streaming_response:
                self._error(500, "chat completion failed", "server_error")
        finally:
            if job is not None:
                self.server.scheduler.cancel(job)

    def complete(self, body, job, prompt_tokens):
        base = {
            "id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time()),
            "model": self.server.model_id,
        }
        stream = body.get("stream", False)
        include_usage = isinstance(body.get("stream_options"), dict) and body["stream_options"].get("include_usage")
        n = job.options["n"]
        texts = [ChoiceText(self.server.tokenizer) for _ in range(n)]
        fields = [{} for _ in range(n)]

        def send_chunk(choices, **extra):
            data = dict(base, object="chat.completion.chunk", choices=choices, **extra)
            self.wfile.write(f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()

        if stream:
            self.streaming_response = True
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            for index in range(n):
                send_chunk([{"index": index, "delta": {"role": "assistant"}, "finish_reason": None}])

        open_choices = n
        while open_choices:
            event = job.events.get()
            if event[0] == "error":
                raise RuntimeError(event[2])
            _, index, token, finish = event
            for delta in texts[index].feed(token, finish):
                if stream:
                    send_chunk([{"index": index, "delta": delta, "finish_reason": None}])
                else:
                    for key, value in delta.items():
                        fields[index].setdefault(key, []).append(value)
            open_choices -= bool(finish)
        reasons = [text.reason for text in texts]
        counts = [text.count for text in texts]
        completion = sum(counts)
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion,
                 "total_tokens": prompt_tokens + completion}
        if stream:
            for index in range(n):
                send_chunk([{"index": index, "delta": {}, "finish_reason": reasons[index]}])
            if include_usage:
                send_chunk([], usage=usage)
            self.wfile.write(b"data: [DONE]\n\n")
            return

        out = []
        for index in range(n):
            message = {"role": "assistant", "content": ""}
            message.update({key: "".join(pieces) for key, pieces in fields[index].items()})
            out.append({"index": index, "message": message, "finish_reason": reasons[index]})
        self._send(200, "application/json", dict(base, object="chat.completion", usage=usage, choices=out))


def raise_open_files():
    """Every request in flight holds a socket and, while its audio decodes, three ffmpeg pipes; launchd's default
    soft limit of 256 descriptors failed 64 concurrent uploads with EMFILE. Raise it towards the hard limit."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    for target in (hard, 65536, 10240):
        if target == resource.RLIM_INFINITY or target <= soft or (hard != resource.RLIM_INFINITY and target > hard):
            continue
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            return target
        except (ValueError, OSError):
            continue
    return soft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--max-batch", type=int, default=MAX_BATCH, help="most sequences decoding together")
    parser.add_argument("--max-kv-tokens", type=int, default=None,
                        help="KV budget in positions (rows x longest row); default: the model context")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    LOG.info("open file limit %d", raise_open_files())
    model = load_model(args.model)
    global CONTEXT
    CONTEXT = int(model.config.language_config.max_position_embeddings)
    with Server(("127.0.0.1", args.port), Handler) as server:
        server.engine = SimpleNamespace(ready=True)
        server.model_id = args.model_id
        server.tokenizer = model._ensure_processor().tokenizer
        server.scheduler = Scheduler(model, args.max_batch, args.max_kv_tokens)
        server.serve_forever()


if __name__ == "__main__":
    main()

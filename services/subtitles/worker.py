"""kikoeru AI-subtitle worker: takes AI-lyric tasks from kikoeru and answers each with a Chinese LRC.

Per task: download the audio (task API), make a 16 kHz mono FLAC, transcribe it with haas-ja-v1.0 through the gateway
(mode "primary", the default; mode "merge" also runs whisper-large-v3 and qwen3-asr-1.7b and merges the three with the
LLM), translate the Japanese lines with the LLM (aisub.pipeline), write the raw SRT(s) and the final .ja.srt / .zh.srt /
.ja.json / .zh.lrc under out_root, and finish the task with the Chinese LRC. A track whose final .zh.lrc already exists (a batch run, an earlier task) is
answered from that file without any model call; existing raw SRTs are reused.

Never leaves a task in "transcribing": a failure after retries finishes it as failed (kikoeru shows it as error; the
user can retry it); SIGTERM puts the running task back to pending (redo) and exits; a crash leaves state.json, and the
next start resumes that task; at start, tasks this worker name holds in "transcribing" that state.json does not name
are put back to pending. While llama-swap is paused for gpu-lock holders (an exclusive share, or gpu-lock's fallback;
shared shares since 2026-12-02 only load placeholder models, and requests that do not fit wait in llama-swap's queue),
tasks that already have a finished .zh.lrc are still answered, others go straight back to pending; a task that runs into an unavailable gateway mid-way also goes back to
pending (no new task for 5 min) instead of being finished with degraded text.
Idle: polls acquire every `poll_s` seconds.

Config (JSON, path in $AISUB_CONFIG, default <repo>/.local/ai-subtitles.json):
  kikoeru_url, credentials_cmd (argv printing KIKOERU_USER= / KIKOERU_PASS= lines), prompt_cmd (argv printing the
  translation prompt), out_root, dlsite_root, api_base, api_key_file, llm_model, worker_name, state_dir, poll_s,
  kikoeru_transport ("auto" | "urllib" | "curl"), mode ("primary" | "merge"), endpoints ({model: base URL} overrides, for tests), task_attempts,
  wait_gpu_lock (default true: no new task while gpu-lock has paused llama-swap: <repo>/.locks/holders not empty and
  <repo>/.locks/ballast/mode = "paused", the same test as bin/health-check)
Usage: worker.py [--once] [--abandon]"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aisub import pipeline as P  # noqa: E402
from aisub.asr import duration, to_flac16k, transcribe  # noqa: E402
from aisub.kikoeru import Client, KikoeruError, WorkDirIndex, id_to_code  # noqa: E402
from aisub.llm import Chat, Unavailable  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULTS = {"api_base": "http://127.0.0.1:8080", "api_key_file": os.path.join(REPO, "platform/llama-swap/.api_key"),
            "llm_model": "qwen3.8-flash-next-uncensored", "worker_name": "studio-aisub", "poll_s": 45,
            "state_dir": os.path.join(REPO, "logs/ai-subtitles"), "mode": "primary", "task_attempts": 3,
            "wait_gpu_lock": True, "gpu_lock_dir": os.path.join(REPO, ".locks")}


def log(msg):
    print(time.strftime("%F %T ") + msg, flush=True)


def run_text(argv):
    """stdout of a helper command (credentials / prompt); a failure carries the command's stderr (never its stdout)."""
    r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    if r.returncode:
        raise RuntimeError(f"{argv[0]} exit {r.returncode}: {' '.join(r.stderr.split())[:300]}")
    return r.stdout


class Stop(Exception):
    pass


class Paused(Unavailable):
    """llama-swap is paused for gpu-lock holders: the task needs models, so it goes back to pending for now."""


class Worker:
    def __init__(self, cfg):
        self.cfg = cfg
        os.makedirs(cfg["state_dir"], exist_ok=True)
        self.state_path = os.path.join(cfg["state_dir"], "state.json")
        self.prompt_cache = os.path.join(cfg["state_dir"], "prompt.cache.txt")
        self.k = Client(cfg["kikoeru_url"], log=log, transport=cfg.get("kikoeru_transport", "auto"))
        self.load_credentials()
        key = open(cfg["api_key_file"]).read().strip() if os.path.exists(cfg["api_key_file"]) else None
        self.api_key = key
        if not key and not cfg.get("endpoints"):
            log(f"warning: no gateway API key ({cfg['api_key_file']} missing); model requests will get 401 and wait")
        self.chat = Chat(self.endpoint(cfg["llm_model"]), cfg["llm_model"], api_key=key, log=log,
                         cache_path=os.path.join(cfg["state_dir"], "llm_cache.jsonl"))
        self.index = WorkDirIndex(cfg["dlsite_root"], os.path.join(cfg["state_dir"], "workdirs.json"), log=log)
        self.current = None
        self.stopping = False
        self.redo_later = []        # task ids whose redo / finish failed (kikoeru unreachable): retried in the loop
        self.backoff_until = 0.0    # after a gateway outage: no new task before this time

    # ------------------------------------------------------------------ helpers
    def load_credentials(self):
        """KIKOERU_USER= / KIKOERU_PASS= lines from credentials_cmd; read again after every failed login."""
        user = pw = None
        try:
            for line in run_text(self.cfg["credentials_cmd"]).splitlines():
                k, _, v = line.partition("=")
                if k.strip() == "KIKOERU_USER":
                    user = v.strip()
                elif k.strip() == "KIKOERU_PASS":
                    pw = v.strip()
        except Exception as e:
            log(f"credentials unavailable: {' '.join(str(e).split())[:200]}")
        self.k.user, self.k.password, self.k.token = user, pw, None

    def endpoint(self, model):
        """Base URL for a model: the gateway, unless the config's `endpoints` names a direct server (tests)."""
        return self.cfg.get("endpoints", {}).get(model, self.cfg["api_base"])

    def prompt(self):
        """The translation prompt, read from its source on every task; the last good copy if the source is down."""
        try:
            t = run_text(self.cfg["prompt_cmd"]).strip()
            if t:
                tmp = self.prompt_cache + ".tmp"
                open(tmp, "w", encoding="utf-8").write(t)
                os.replace(tmp, self.prompt_cache)
                return t
        except Exception as e:
            log(f"prompt source unavailable ({e}); using the cached copy")
        return open(self.prompt_cache, encoding="utf-8").read()

    def gateway_paused(self):
        """True while gpu-lock has paused llama-swap for its holders (a paused llama-swap answers every inference
        request with 503): holders present and .locks/ballast/mode = "paused" (exclusive shares, or the fallback when
        llama-swap cannot make room). Shared shares (since 2026-12-02) keep llama-swap running with placeholder
        models: a request that does not fit beside them waits in llama-swap's queue, so the worker goes ahead."""
        if not self.cfg["wait_gpu_lock"]:
            return False
        d = self.cfg["gpu_lock_dir"]
        try:
            if not any(not f.startswith(".") for f in os.listdir(os.path.join(d, "holders"))):
                return False
            with open(os.path.join(d, "ballast", "mode"), encoding="utf-8") as f:
                return f.read().strip() == "paused"
        except OSError:
            return False

    def sweep(self):
        """Tasks this worker name holds in TRANSCRIBING that state.json does not name (a lost state dir, a crash
        before the state was written) go back to pending, so nothing stays in "transcribing"."""
        keep = None
        if os.path.exists(self.state_path):
            keep = int(json.load(open(self.state_path))["id"])
        try:
            for t in self.k.tasks(status=(2,)):
                if t.get("worker_name") == self.cfg["worker_name"] and int(t["id"]) != keep:
                    self.k.redo(t["id"])
                    log(f"task {t['id']}: left in transcribing by an earlier run, back to pending")
        except Exception as e:
            log(f"sweep failed: {e}")

    def save_state(self, st):
        if st is None:
            if os.path.exists(self.state_path):
                os.remove(self.state_path)
            return
        tmp = self.state_path + ".tmp"
        json.dump(st, open(tmp, "w"))
        os.replace(tmp, self.state_path)

    def status(self, text):
        if self.stopping:
            raise Stop()
        t = self.current
        try:
            self.k.status(t["id"], t["secret"], text)
        except Exception as e:
            log(f"status update failed: {e}")
        log(f"task {t['id']}: {text}")

    def rel_stem(self, task):
        """Audio path relative to the dlsite root, without extension (falls back to _kikoeru/<code>/...)."""
        code = id_to_code(task["work_id"])
        ap = task["audio_path"].lstrip("/")
        rel = self.index.locate(code, ap)    # on-disk spelling, so the outputs land where the batch writes them
        if rel:
            return os.path.splitext(rel)[0], True
        safe = "/".join(c for c in ap.split("/") if c not in ("", ".", ".."))
        return os.path.splitext(f"_kikoeru/{code}/{safe}")[0], False

    # ------------------------------------------------------------------ one task
    def handle(self, t):
        cfg = self.cfg
        info = self.k.task(t["id"], t["secret"])
        if not info:   # reset or deleted by the user meanwhile (the secret no longer matches)
            raise KikoeruError(404, "task vanished")
        stem, on_disk = self.rel_stem(info)
        out = cfg["out_root"]
        final = P.final_paths(out, stem)
        if P.is_done(out, stem):
            self.status("已有结果，直接提交")
            return open(final["zh"], encoding="utf-8").read()
        if self.gateway_paused():
            raise Paused("llama-swap paused for gpu-lock holders")
        tmpd = tempfile.mkdtemp(prefix="aisub-", dir=cfg["state_dir"])
        try:
            self.status("下载音频")
            src = os.path.join(tmpd, "audio" + (t.get("audio_ext") or ".bin"))
            self.k.download(t["id"], t["secret"], src)
            flac = os.path.join(tmpd, "a.flac")
            to_flac16k(src, flac)
            dur = duration(flac)
            srts = {}
            models = P.models_for(cfg["mode"])
            for i, m in enumerate(models, 1):
                rp = P.raw_path(out, m, stem)
                if os.path.exists(rp):
                    srts[m] = open(rp, encoding="utf-8").read()
                    continue
                self.status(f"语音识别 {i}/{len(models)} {m}" if len(models) > 1 else "语音识别")
                srt, note = transcribe(self.endpoint(m), m, flac, self.api_key, log=log)
                if note:
                    log(f"{m}: {note}")
                P.atomic_write(rp, srt)
                srts[m] = srt
            self.status("合并、翻译中" if cfg["mode"] == "merge" else "翻译中")
            res = P.process(srts, rel_stem=stem, out_root=out, chat=self.chat, user_prompt=self.prompt(),
                            audio_end=dur, mode=cfg["mode"], log=lambda m: log(f"task {t['id']}: {m}"),
                            extra_meta={"source": "kikoeru", "task_id": t["id"], "work": id_to_code(info["work_id"]),
                                        "audio_path": info["audio_path"], "found_on_disk": on_disk})
            if not res["ok"]:
                raise RuntimeError(f"output checks failed: {res['checks']}")
            if res["failed"]:
                log(f"task {t['id']}: {len(res['failed'])} lines untranslated (marked in the LRC)")
            return res["zh_lrc"]
        finally:
            for f in os.listdir(tmpd):
                os.remove(os.path.join(tmpd, f))
            os.rmdir(tmpd)

    def run_task(self, t):
        self.current = t
        self.save_state(t)
        err = None
        for att in range(1, self.cfg["task_attempts"] + 1):
            try:
                lrc = self.handle(t)
                self.k.finish(t["id"], t["secret"], True, lrc)
                log(f"task {t['id']}: done")
                break
            except Stop:
                log(f"task {t['id']}: stopping, back to pending")
                try:
                    self.k.redo(t["id"])
                    self.save_state(None)
                except Exception as e:
                    log(f"redo failed ({e}); state kept for the next start")
                raise
            except Unavailable as e:
                # the gateway went away (paused for a gpu-lock holder, restarting): no result rather than a degraded
                # one; the task waits in pending and is taken again once the gateway is back
                log(f"task {t['id']}: gateway unavailable ({e}); back to pending")
                self.backoff_until = time.time() + (self.cfg["poll_s"] if isinstance(e, Paused) else 300)
                try:
                    self.k.redo(t["id"])
                except Exception as e2:
                    log(f"redo failed ({e2}); retried later")
                    self.redo_later.append(t["id"])
                break
            except KikoeruError as e:
                if e.code == 404:   # task deleted or reset by the user meanwhile
                    log(f"task {t['id']}: gone ({e})")
                    break
                err = e
            except Exception as e:
                err = e
                log(f"task {t['id']} attempt {att}: {traceback.format_exc(limit=3)}")
            if att < self.cfg["task_attempts"]:
                time.sleep(30 * att)
        else:
            log(f"task {t['id']}: failed: {err}")
            try:
                self.k.finish(t["id"], t["secret"], False, "")
            except Exception as e:
                log(f"finish(failed) error: {e}; the task goes back to pending later")
                self.redo_later.append(t["id"])
        self.current = None
        self.save_state(None)

    def loop(self, once=False):
        self.sweep()
        if os.path.exists(self.state_path):
            t = json.load(open(self.state_path))
            log(f"resuming task {t['id']} from state.json")
            self.run_task(t)
        while not self.stopping:
            for tid in list(self.redo_later):
                try:
                    self.k.redo(tid)
                    self.redo_later.remove(tid)
                    log(f"task {tid}: back to pending")
                except Exception as e:
                    log(f"redo of task {tid} failed again: {e}")
            if time.time() < self.backoff_until:
                if once:
                    return
                while time.time() < self.backoff_until:
                    if self.stopping:
                        return
                    time.sleep(1)
                continue
            try:
                t = self.k.acquire(self.cfg["worker_name"])
            except Exception as e:
                log(f"acquire failed: {e}")
                t = None
                if isinstance(e, KikoeruError) and e.code == 401:
                    self.load_credentials()
                if once:
                    return
            if t:
                log(f"acquired task {t['id']} ({t.get('audio_ext')})")
                self.run_task(t)
                continue
            if once:
                return
            for _ in range(int(self.cfg["poll_s"])):
                if self.stopping:
                    return
                time.sleep(1)

    def abandon(self):
        """For rollback: put the task in state.json back to pending."""
        if os.path.exists(self.state_path):
            t = json.load(open(self.state_path))
            self.k.redo(t["id"])
            self.save_state(None)
            log(f"task {t['id']} back to pending")


def load_config():
    p = os.environ.get("AISUB_CONFIG", os.path.join(REPO, ".local/ai-subtitles.json"))
    cfg = dict(DEFAULTS)
    cfg.update(json.load(open(p)))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="take at most one task, then exit")
    ap.add_argument("--abandon", action="store_true", help="put the interrupted task back to pending and exit")
    a = ap.parse_args()
    w = Worker(load_config())
    if a.abandon:
        w.abandon()
        return

    def on_term(*_):
        # runs between two blocking calls (PEP 475), so a stop does not wait for a long model request
        w.stopping = True
        t = w.current
        log("SIGTERM: stopping" + (f"; task {t['id']} back to pending" if t else ""))
        if t:
            try:
                w.k.redo(t["id"])
                w.save_state(None)
            except Exception as e:
                log(f"redo failed ({e}); state.json kept, the next start resumes the task")
        os._exit(0)
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    log(f"worker {w.cfg['worker_name']} up; kikoeru {w.cfg['kikoeru_url']}, gateway {w.cfg['api_base']}")
    try:
        w.loop(once=a.once)
    except Stop:
        pass
    log("worker stopped")


if __name__ == "__main__":
    main()

"""Batch merge + translation of tracks that already have their three ASR SRTs.

--list TSV (no header): key, audio seconds, haas SRT, whisper SRT, qwen SRT, output stems (' | ' separated; the
audio path relative to the dlsite root without extension; the first stem is processed, the others get copies).
Resumable: a track whose every stem has a valid .zh.lrc is skipped. Stops taking new tracks after --deadline (epoch s,
default $GPU_LOCK_DEADLINE_EPOCH_S - 300). Results are appended to --results (TSV).
Exit 0 = deadline reached with work left, 3 = nothing left."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import shutil
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aisub import pipeline as P  # noqa: E402
from aisub.llm import Chat  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="qwen3.8-flash-next-uncensored")
    ap.add_argument("--api-key-file")
    ap.add_argument("--results", required=True)
    ap.add_argument("--cache")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mode", default="merge")
    ap.add_argument("--gap", default="both")
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    deadline = a.deadline or float(os.environ.get("GPU_LOCK_DEADLINE_EPOCH_S", time.time() + 10 ** 7)) - 300
    rows = [ln.rstrip("\n").split("\t") for ln in open(a.list, encoding="utf-8") if ln.strip()]
    rows = [r for r in rows if not a.only or r[0] in a.only]
    errors = {}
    if os.path.exists(a.results):
        for ln in open(a.results, encoding="utf-8"):
            c = ln.split("\t")
            if len(c) > 1 and c[1] == "error":
                errors[c[0]] = errors.get(c[0], 0) + 1
    # a track that raised twice is not retried automatically (listed in the results as error)
    todo = [r for r in rows if errors.get(r[0], 0) < 2
            and not all(P.is_done(a.out_root, s.strip()) for s in r[5].split(" | "))]
    print(f"{len(todo)} of {len(rows)} tracks to do; deadline in {deadline - time.time():.0f} s", flush=True)
    if not todo:
        return 3
    prompt = open(a.prompt_file, encoding="utf-8").read()
    key = open(a.api_key_file).read().strip() if a.api_key_file else None
    lock = threading.Lock()

    def log(m):
        print(time.strftime("%T ") + m, flush=True)
    chat = Chat(a.url, a.model, api_key=key, cache_path=a.cache, log=log)

    def one(r):
        if time.time() > deadline:
            return None
        key_, dur, sh, sw, sq, stems = r
        stems = [s.strip() for s in stems.split(" | ")]
        t0 = time.time()
        try:
            srts = {P.PRIMARY: open(sh, encoding="utf-8").read(), P.REF_B: open(sw, encoding="utf-8").read(),
                    P.REF_C: open(sq, encoding="utf-8").read()}
            res = P.process(srts, rel_stem=stems[0], out_root=a.out_root, chat=chat, user_prompt=prompt,
                            audio_end=float(dur), mode=a.mode, gap_mode=a.gap, log=lambda m: log(f"{key_}: {m}"),
                            extra_meta={"source": "batch", "key": key_})
            for s in stems[1:]:
                src, dst = P.final_paths(a.out_root, stems[0]), P.final_paths(a.out_root, s)
                for k in ("json", "ja", "zh"):
                    os.makedirs(os.path.dirname(dst[k]), exist_ok=True)
                    shutil.copyfile(src[k], dst[k] + ".tmp")
                    os.replace(dst[k] + ".tmp", dst[k])
            m = res["meta"]
            line = (f"{key_}\t{'ok' if res['ok'] else 'check_failed'}\t{dur}\t{time.time() - t0:.1f}\t{m['lines']}\t"
                    f"{m['added_lines']}\t{len(res['failed'])}\t{len(m['merge_problems'])}\t{len(m['dropped_whisper'])}\t"
                    f"{len(stems)}\t{'; '.join(res['checks']['ja'] + res['checks']['zh'])[:300]}")
        except Exception as e:
            line = f"{key_}\terror\t{dur}\t{time.time() - t0:.1f}\t\t\t\t\t\t{len(stems)}\t{' '.join(repr(e).split())[:300]}"
        with lock:
            with open(a.results, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        log(line[:200])
        return line

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    left = [r for r in todo if not all(P.is_done(a.out_root, s.strip()) for s in r[5].split(" | "))]
    print(f"left: {len(left)}; llm stats {chat.stats}", flush=True)
    return 3 if not left else 0


if __name__ == "__main__":
    sys.exit(main())

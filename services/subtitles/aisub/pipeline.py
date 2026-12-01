"""One track: three ASR SRTs -> merged Japanese lines -> Chinese lines -> .ja.lrc / .zh.lrc / .ja.json.

Outputs go to <out_root>/final/<audio path relative to the dlsite root, without extension>.{ja.lrc,zh.lrc,ja.json};
raw ASR SRTs to <out_root>/<model>/<same stem>.srt. Every file is written to a temporary name and renamed."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict

from . import textproc as T
from .merge import merge_units
from .translate import build_system, translate_lines

PRIMARY, REF_B, REF_C = "haas-ja-v1.0", "whisper-large-v3", "qwen3-asr-1.7b"
ASR_MODELS = (PRIMARY, REF_B, REF_C)
VERSION = "aisub-1"


def atomic_write(path, data: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data)
    os.replace(tmp, path)


def final_paths(out_root, rel_stem):
    base = os.path.join(out_root, "final", rel_stem)
    return {"ja": base + ".ja.lrc", "zh": base + ".zh.lrc", "json": base + ".ja.json"}


def raw_path(out_root, model, rel_stem):
    return os.path.join(out_root, model, rel_stem + ".srt")


def japanese_units(srts, audio_end=None, chat=None, mode="merge", gap_mode="both", log=print):
    """srts: {model: srt text}. mode 'merge' = LLM merge of the three, 'primary' = haas lines as they are."""
    a = T.parse_srt(srts[PRIMARY])
    fb = T.filter_whisper(T.parse_srt(srts.get(REF_B, "")), audio_end)
    fc = T.filter_qwen(T.parse_srt(srts.get(REF_C, "")), audio_end)
    info = {"dropped_b": [[c[0], c[1], c[2], r] for c, r in fb.dropped],
            "dropped_c": [[c[0], c[1], c[2], r] for c, r in fc.dropped], "problems": []}
    if mode == "primary":
        units = T.build_units(a, fb.kept, fc.kept, gap_mode="none")
        for u in units:
            u.text = u.a
    else:
        units = T.build_units(a, fb.kept, fc.kept, gap_mode=gap_mode)
        info["problems"] = merge_units(chat, units, fb.kept, fc.kept, log=log)
    units = [u for u in units if u.text.strip()]
    return units, info


def process(srts, *, rel_stem, out_root, chat, user_prompt, audio_end=None, mode="merge", gap_mode="both",
            log=print, write=True, extra_meta=None):
    """Returns a dict with the outputs and checks. Raises nothing for model failures: untranslated lines are kept
    with a marker and reported in result['failed']."""
    t0 = time.time()
    units, info = japanese_units(srts, audio_end, chat, mode, gap_mode, log)
    t1 = time.time()
    ja = [u.text for u in units]
    zh, failed = translate_lines(chat, build_system(user_prompt), ja, log=log) if units else ([], [])
    for i in failed:
        zh[i] = "【翻译失败】" + ja[i]
    for u, z in zip(units, zh):
        u.zh = z
    t2 = time.time()
    lines_ja = [(u.start, u.end, u.text) for u in units]
    lines_zh = [(u.start, u.end, u.zh) for u in units]
    tags = {"re": VERSION}
    ja_lrc = T.write_lrc(lines_ja, tags)
    zh_lrc = T.write_lrc(lines_zh, tags)
    checks = {"ja": T.check_lrc(ja_lrc, lines_ja), "zh": T.check_lrc(zh_lrc, lines_zh),
              "count_equal": len(lines_ja) == len(lines_zh),
              "empty_zh": sum(1 for z in zh if not z.strip())}
    meta = {"version": VERSION, "mode": mode, "gap_mode": gap_mode, "audio_end": audio_end,
            "lines": len(units), "added_lines": sum(1 for u in units if u.origin != "A"),
            "failed_translation": failed, "merge_problems": info["problems"],
            "seconds": {"merge": round(t1 - t0, 1), "translate": round(t2 - t1, 1)},
            "dropped_whisper": info["dropped_b"], "dropped_qwen": info["dropped_c"],
            "units": [{"start": round(u.start, 3), "end": round(u.end, 3), "origin": u.origin, "a": u.a,
                       "b": [c[2] for c in u.refs_b], "c": [c[2] for c in u.refs_c], "ja": u.text, "zh": u.zh}
                      for u in units]}
    if extra_meta:
        meta.update(extra_meta)
    ok = not checks["ja"] and not checks["zh"] and checks["count_equal"] and not checks["empty_zh"]
    res = {"ok": ok, "failed": failed, "checks": checks, "ja_lrc": ja_lrc, "zh_lrc": zh_lrc, "meta": meta,
           "units": units}
    if write:
        p = final_paths(out_root, rel_stem)
        atomic_write(p["json"], json.dumps(meta, ensure_ascii=False, indent=1))
        atomic_write(p["ja"], ja_lrc)
        atomic_write(p["zh"], zh_lrc)   # written last: its presence marks the track as done
        res["paths"] = p
    return res


def is_done(out_root, rel_stem):
    """A track is done when its .zh.lrc exists and passes the LRC checks."""
    p = final_paths(out_root, rel_stem)["zh"]
    if not os.path.exists(p):
        return False
    try:
        with open(p, encoding="utf-8") as f:
            return not T.check_lrc(f.read())
    except OSError:
        return False

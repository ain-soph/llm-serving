#!/usr/bin/env python3
"""Build the TTS fine-tuning manifest from the dataset index and the frozen session split (stdlib only).

Read-only on the dataset: reads index/segments.jsonl, index/reviews.jsonl and the split json; writes one jsonl per
split into --out. Nothing in the dataset is modified.

Text precedence per included clip (first non-empty):
  1. segments.jsonl transcript_prosodic   (pause-derived punctuation; publishes 2026-12-01)
  2. latest segment review after.transcript_verified, only when its boundaries equal the segment's (s48, e48)
  3. segments.jsonl transcript_normalized (glossary-normalised ASR)
A clip whose latest review is a reject, or whose reviewed boundaries differ from the exported audio, is skipped.
When (1) exists and a review exists, the review's characters already went into (1) (prosody stage rule).
Text overrides (2026-12-02): <dataset-root>/index/text_overrides.jsonl (append-only; ASR fixes the user gave outside a
segment review) is applied to the picked text: latest record per (clip_id, field, old), status "active" only, field =
the picked source field (transcript_prosodic / transcript_verified / transcript_normalized) or "*", `old` replaced only
when it occurs exactly once. A record whose `old` is not found exactly once (the text changed) stops the build unless
--allow-override-miss. Applied/missed override ids (no text) -> <out>/text_overrides_applied.json.

Usage:
  python3 build_manifest.py --dataset-root DIR --split SPLIT_JSON --out OUTDIR [--limit-train N] [--seed S]
Output rows: clip_id, session_id, split, audio (absolute path), duration_s, text, text_source, language, events,
  has_latin, has_nick (text matches --nick-pattern, the 4-letter Latin nickname), reviewed.
Stdout prints aggregates only (no text).
"""
import argparse
import collections
import json
import random
import re
from pathlib import Path

LATIN = re.compile(r"[A-Za-z]")


def jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def latest_reviews(rows):
    out = {}
    for v in rows:
        if v.get("kind") != "segment":
            continue
        o = out.get(v["clip_id"])
        if o is None or v["reviewed_at"] >= o["reviewed_at"]:
            out[v["clip_id"]] = v
    return out


def load_text_overrides(path):
    """clip_id -> active override records (latest per (clip_id, field, old)); {} when the file does not exist."""
    last = {}
    if path and Path(path).exists():
        for r in jsonl(path):
            last[(r["clip_id"], r["field"], r["old"])] = r
    out = {}
    for r in last.values():
        if r.get("status") == "active":
            out.setdefault(r["clip_id"], []).append(r)
    return out


def apply_text_overrides(ovr, clip_id, field, text):
    """-> (text, applied ids, missed ids); missed = `old` not found exactly once."""
    applied, missed = [], []
    for r in ovr.get(clip_id, []):
        if r["field"] not in (field, "*"):
            continue
        if text.count(r["old"]) == 1:
            text = text.replace(r["old"], r["new"])
            applied.append(r["override_id"])
        else:
            missed.append(r["override_id"])
    return text, applied, missed


FIELD_OF = {"prosodic": "transcript_prosodic", "verified": "transcript_verified", "normalized": "transcript_normalized"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True, type=Path)
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit-train", type=int, default=0, help="random subset of train (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nick-pattern", default="", help="regex flagging the nickname (has_nick); kept out of the code")
    ap.add_argument("--require-prosodic", action="store_true", help="fail if any clip lacks transcript_prosodic")
    ap.add_argument("--text-overrides", type=Path, help="default: <dataset-root>/index/text_overrides.jsonl if present")
    ap.add_argument("--no-text-overrides", action="store_true")
    ap.add_argument("--allow-override-miss", action="store_true")
    a = ap.parse_args(argv)

    root = a.dataset_root
    nick = re.compile(a.nick_pattern) if a.nick_pattern else None
    split = json.loads(a.split.read_text())
    sess2split = {s: k for k in ("train", "val", "test") for s in split[k]}
    revs = latest_reviews(jsonl(root / "index" / "reviews.jsonl"))
    ovr = {} if a.no_text_overrides else load_text_overrides(a.text_overrides or root / "index" / "text_overrides.jsonl")
    ov_applied, ov_missed = {}, {}
    rows = {k: [] for k in ("train", "val", "test")}
    skip = collections.Counter()
    src = collections.Counter()
    for r in jsonl(root / "index" / "segments.jsonl"):
        if not (r.get("selection") or {}).get("included"):
            continue
        sp = sess2split.get(r["session_id"])
        if sp is None:
            skip["session_not_in_split"] += 1
            continue
        f = (r.get("files") or {}).get("original") or {}
        if not f.get("path"):
            skip["no_audio_path"] += 1
            continue
        v = revs.get(r["clip_id"])
        if v is not None and v.get("action") == "reject":
            skip["review_reject"] += 1
            continue
        v_ok = v is not None and (v["after"]["s48"], v["after"]["e48"]) == (r["s48"], r["e48"])
        if v is not None and not v_ok:
            skip["review_boundary_changed"] += 1
            continue
        if r.get("transcript_prosodic"):
            text, ts = r["transcript_prosodic"], "prosodic"
        elif v_ok and v["after"].get("transcript_verified"):
            text, ts = v["after"]["transcript_verified"], "verified"
        elif r.get("transcript_normalized"):
            text, ts = r["transcript_normalized"], "normalized"
        else:
            skip["no_text"] += 1
            continue
        if a.require_prosodic and ts != "prosodic":
            raise SystemExit(f"clip {r['clip_id']} has no transcript_prosodic")
        text, ap_ids, miss_ids = apply_text_overrides(ovr, r["clip_id"], FIELD_OF[ts], text)
        if ap_ids:
            ov_applied[r["clip_id"]] = ap_ids
        if miss_ids:
            ov_missed[r["clip_id"]] = miss_ids
        src[(sp, ts)] += 1
        rows[sp].append({
            "clip_id": r["clip_id"], "session_id": r["session_id"], "split": sp,
            "audio": str(root / f["path"]), "duration_s": r["duration_s"], "text": text, "text_source": ts,
            "language": r.get("language"), "events": r.get("events") or [],
            "has_latin": bool(LATIN.search(text)), "has_nick": bool(nick and nick.search(text)), "reviewed": v is not None,
        })
    if ov_missed and not a.allow_override_miss:
        raise SystemExit(f"text overrides not found exactly once (text changed?): {ov_missed}")
    if a.limit_train:
        random.Random(a.seed).shuffle(rows["train"])
        rows["train"] = sorted(rows["train"][: a.limit_train], key=lambda x: x["clip_id"])
    a.out.mkdir(parents=True, exist_ok=True)
    for k, rr in rows.items():
        with open(a.out / f"{k}.jsonl", "w", encoding="utf-8") as fh:
            for x in rr:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        h = sum(x["duration_s"] for x in rr) / 3600
        ev = collections.Counter(e for x in rr for e in x["events"])
        print(f"{k}: {len(rr)} clips {h:.2f} h; latin {sum(x['has_latin'] for x in rr)}, "
              f"nick {sum(x['has_nick'] for x in rr)}, reviewed {sum(x['reviewed'] for x in rr)}, "
              f"laugh {ev.get('laugh', 0)}")
    print("text sources:", dict(sorted(src.items())))
    (a.out / "text_overrides_applied.json").write_text(json.dumps({"applied": ov_applied, "missed": ov_missed}, indent=1))
    print(f"text overrides: {sum(map(len, ov_applied.values()))} applied on {len(ov_applied)} clips, "
          f"{sum(map(len, ov_missed.values()))} missed")
    print("skipped:", dict(skip))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

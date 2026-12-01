"""Register finished batch subtitles in kikoeru: for every stem with a valid final .zh.lrc, create the kikoeru AI-lyric
task of that track (PUT /api/lyric/translate/:work/:seq); the worker then takes it and, finding the existing
.zh.lrc, finishes it with that file (no model call). kikoeru itself refuses a second task for the same (work, audio
path), and tracks that already have a task are skipped here, so running this twice creates nothing twice.

Stems are audio paths relative to the dlsite root without extension; the work is the path component carrying the
RJ code. --stems FILE: one stem per line, or the batch list TSV (stems in column 6).
Usage: import_kikoeru.py --stems F --out-root R [--dry-run] [--results TSV]"""
from __future__ import annotations

import argparse
import os
import posixpath
import sys
import time
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aisub import pipeline as P  # noqa: E402
from aisub.kikoeru import RJ, Client, KikoeruError, code_to_id  # noqa: E402
from worker import load_config  # noqa: E402


def nfc(s):
    return unicodedata.normalize("NFC", s)


def split_stem(stem):
    """-> (RJ code, work folder name, path below it)."""
    parts = stem.split("/")
    for i, p in enumerate(parts):
        m = RJ.search(p)
        if m:
            return m.group(1).upper() + m.group(2), p, "/".join(parts[i + 1:])
    return None, None, None


def same_track(folder, kik_path, rel):
    """kikoeru's track path (relative to the folder it registered for the work, which can sit a few levels below the
    RJ folder: '../<folder>/x.flac', '../../../<circle>/new/<folder>/x.flac') names the same file as <folder>/<rel>
    (rel without extension)."""
    k = posixpath.normpath(posixpath.join(folder, os.path.splitext(kik_path)[0])).split("/")
    while k and k[0] == "..":
        k.pop(0)
    k, want = nfc("/".join(k)), nfc(posixpath.join(folder, rel))
    return k == want or k.endswith("/" + want)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", required=True)
    ap.add_argument("--out-root")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--results")
    a = ap.parse_args()
    cfg = load_config()
    out_root = a.out_root or cfg["out_root"]
    from worker import Worker
    k = Worker(cfg).k
    stems = []
    for ln in open(a.stems, encoding="utf-8"):
        c = ln.rstrip("\n").split("\t")
        stems += [s.strip() for s in (c[5] if len(c) > 5 else c[0]).split(" | ") if s.strip()]
    res = open(a.results, "a", encoding="utf-8") if a.results else None
    tracks, tasks, counts = {}, {}, {}

    def note(stem, what, detail=""):
        counts[what] = counts.get(what, 0) + 1
        if res:
            res.write(f"{time.strftime('%F %T')}\t{what}\t{stem}\t{detail}\n")
            res.flush()

    for stem in stems:
        if not P.is_done(out_root, stem):
            note(stem, "no_final")
            continue
        code, folder, rel = split_stem(stem)
        if not code:
            note(stem, "no_rj_code")
            continue
        wid = code_to_id(code)
        try:
            if wid not in tracks:
                tracks[wid] = k.tracks(wid)
                tasks[wid] = {nfc(t["audio_path"]): t for t in k.tasks(wid)}
        except KikoeruError as e:
            tracks[wid], tasks[wid] = None, {}
            note(stem, "work_not_in_kikoeru", str(e))
            continue
        if tracks[wid] is None:
            note(stem, "work_not_in_kikoeru")
            continue
        hit = [t for t in tracks[wid] if same_track(folder, t["path"], rel)]
        if not hit:
            note(stem, "track_not_found", rel)
            continue
        t = hit[0]
        old = tasks[wid].get(nfc(t["path"]))
        if old:
            note(stem, f"exists_status{old['status']}", str(old["id"]))
            continue
        if a.dry_run:
            note(stem, "would_create", f"{wid}/{t['seq']}")
            continue
        try:
            r = k.create(wid, t["seq"])
            tasks[wid][nfc(t["path"])] = {"id": r.get("id"), "status": 1}
            note(stem, "created", str(r.get("id")))
        except KikoeruError as e:
            note(stem, "already_exists" if "already contain" in str(e) else "create_error", str(e)[:200])
    print(counts)


if __name__ == "__main__":
    main()

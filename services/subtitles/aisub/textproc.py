"""SRT / LRC text handling, ASR hallucination filters and time alignment of several ASR transcripts.

Times are seconds (float). A cue is (start, end, text). Nothing here calls a model."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

TS = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


# ----------------------------------------------------------------------------------------------------------- SRT
def parse_srt(s: str) -> list[tuple[float, float, str]]:
    """Lenient SRT parser: blocks of [index] / time line / text lines. Cues with empty text are dropped."""
    cues = []
    lines = s.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i, n = 0, len(lines)
    while i < n:
        m = TS.search(lines[i])
        if not m:
            i += 1
            continue
        g = [int(x) for x in m.groups()]
        st = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 10 ** len(m.group(4))
        en = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 10 ** len(m.group(8))
        i += 1
        txt = []
        while i < n and lines[i].strip() and not (TS.search(lines[i])):
            # a bare number followed by a time line is the next block's index
            if lines[i].strip().isdigit() and i + 1 < n and TS.search(lines[i + 1]):
                break
            txt.append(lines[i].strip())
            i += 1
        t = " ".join(txt).strip()
        if t:
            cues.append((st, max(st, en), t))
    cues.sort(key=lambda c: (c[0], c[1]))
    return cues


def fmt_srt_ts(x: float) -> str:
    ms = int(round(max(0.0, x) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues) -> str:
    return "".join(f"{i}\n{fmt_srt_ts(s)} --> {fmt_srt_ts(e)}\n{t}\n\n" for i, (s, e, t) in enumerate(cues, 1))


def check_srt(text: str, expect) -> list[str]:
    """write_srt output parses back to expect=[(start, end, text)] (times to the millisecond)."""
    got = parse_srt(text)
    if len(got) != len(expect):
        return [f"srt: {len(got)} cues, expected {len(expect)}"]
    errs = []
    for k, ((s, e, t), (s2, e2, t2)) in enumerate(zip(got, expect), 1):
        if abs(s - s2) > 0.0011 or abs(e - max(s2, e2)) > 0.0011 or t != " ".join(t2.split()):
            errs.append(f"srt cue {k} differs")
    return errs


# ----------------------------------------------------------------------------------------------------------- LRC
def lrc_ts(x: float) -> str:
    """[mm:ss.xx] with hundredths (kikoeru's parser reads the fraction as hundredths); minutes are not wrapped into
    hours (75:02.33 is valid LRC and kikoeru reads it)."""
    cs = int(round(max(0.0, x) * 100))
    mm, rest = divmod(cs, 6000)
    ss, xx = divmod(rest, 100)
    return f"[{mm:02d}:{ss:02d}.{xx:02d}]"


LRC_LINE = re.compile(r"^\[(\d+):(\d{2})\.(\d{2})\](.*)$")


GAP_MARK = "…"


def lrc_entries(lines, end_gap=2.0):
    """[(start, end, text)] sorted -> LRC entries [(time, text)]. LRC has no end times and kikoeru's parseLrc drops
    empty lines, so a line would stay on screen until the next one (through long breathing or silence); where the
    gap from a line's end to the next start is >= end_gap s (and after the last line) a GAP_MARK line is added at the
    end time, like the "..." kikoeru shows in SRT gaps."""
    out = []
    for i, (s, e, t) in enumerate(lines):
        out.append((s, t))
        nxt = lines[i + 1][0] if i + 1 < len(lines) else None
        if e > s and (nxt is None or nxt - e >= end_gap):
            out.append((e, GAP_MARK))
    return out


def write_lrc(lines, tags=None, end_gap=2.0) -> str:
    """lines: [(start, end, text)] sorted -> LRC text ([mm:ss.xx] tags, gap marks from lrc_entries)."""
    out = [f"[{k}:{v}]" for k, v in (tags or {}).items()]
    out += [lrc_ts(x) + t for x, t in lrc_entries(lines, end_gap)]
    return "\n".join(out) + "\n"


def check_lrc(text: str, expect=None) -> list[str]:
    """Validate an LRC written by write_lrc: every time tag well formed (seconds < 60, two-digit hundredths), times
    non-decreasing, no empty text line; with expect=[(start, end, text)], the lines must equal lrc_entries(expect)
    one to one (gap marks included) and each time must round-trip (minute carry)."""
    errs, prev, got = [], -1.0, []
    for ln, line in enumerate(text.splitlines(), 1):
        if re.match(r"^\[[a-z]+:", line):
            continue
        m = LRC_LINE.match(line)
        if not m:
            errs.append(f"line {ln}: bad time tag")
            continue
        mm, ss, xx, t = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
        if ss >= 60:
            errs.append(f"line {ln}: seconds {ss} >= 60")
        x = mm * 60 + ss + xx / 100
        if x + 1e-9 < prev:
            errs.append(f"line {ln}: time goes back ({x:.2f} < {prev:.2f})")
        prev = x
        if not t.strip():
            errs.append(f"line {ln}: empty text")
        got.append((x, t))
    if expect is not None:
        want = lrc_entries(expect)
        if len(got) != len(want):
            errs.append(f"{len(got)} text lines, expected {len(want)}")
        else:
            for k, ((x, t), (s, et)) in enumerate(zip(got, want)):
                if abs(x - round(s * 100) / 100) > 0.006:
                    errs.append(f"text line {k + 1}: time {x:.2f} != {s:.3f}")
                if t != et:
                    errs.append(f"text line {k + 1}: text differs")
                if not t.strip():
                    errs.append(f"text line {k + 1}: empty")
    return errs


# ------------------------------------------------------------------------------------------- content / filters
_KEEP = re.compile(r"[^ぁ-ゖァ-ヺー一-鿿々a-z0-9]")
_SYL = (r"(?:ちゅ|じゅ|ぢゅ|れろ|ぺろ|べろ|ちゅぱ|はむ|はぁ|はあ|ふぅ|ふう|ふー|ぷ|ぽ|ぱ|ぁ|ぃ|ぅ|ぇ|ぉ|っ|ー|ん|あ|い|う|え|お|"
        r"れ|る|く|ぐ|ぶ|べ|ず|ぬ|む|ひ|ふ|へ|は)")
_RUN = re.compile(_SYL + "+")
_STRONG = re.compile(r"ちゅ|じゅ|ぢゅ|れろ|ぺろ|べろ|れえ|ぐぶ|はむ|はぁ|はあ|ふぅ|んっ|ん[ぁあ]|あぁ|おぉ|ぷ|っん")
_REP = re.compile(r"^(.{1,2})\1{2,}$")


def _kata2hira(s):
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def content(s: str) -> str:
    """Spoken content without punctuation and without kiss / breath / moan syllable runs (the ja-asr-1129 rule)."""
    s = unicodedata.normalize("NFKC", s).lower().replace("〜", "ー").replace("~", "ー")
    toks = _KEEP.split(_kata2hira(s))

    def vocal(r):
        return bool(_STRONG.search(r)) or len(r) >= 5 or bool(_REP.match(r))
    return "".join(_RUN.sub(lambda m: "" if vocal(m.group(0)) else m.group(0), t) for t in toks)


HALLU_PHRASES = ("ご視聴ありがとうございました", "チャンネル登録", "ご覧いただきありがとう", "おやすみなさいませ。ご視聴",
                 "字幕", "最後までご視聴")


def loop_cover(s: str, min_rep=4, min_total=12) -> int:
    """Characters of s inside one unit (1-20 chars) repeated >= min_rep times in a row, run length >= min_total."""
    covered = [False] * len(s)
    for n in range(1, 21):
        for m in re.finditer(r"(.{%d})\1{%d,}" % (n, min_rep - 1), s):
            if m.end() - m.start() >= min_total:
                for k in range(m.start(), m.end()):
                    covered[k] = True
    return sum(covered)


def collapse_loops(s: str, keep=3, min_rep=6) -> str:
    """Shorten a unit repeated >= min_rep times in a row to `keep` copies (for display / prompts)."""
    for n in range(1, 21):
        s = re.sub(r"(.{%d})\1{%d,}" % (n, min_rep - 1), lambda m: m.group(1) * keep, s)
    return s


@dataclass
class Filtered:
    kept: list
    dropped: list = field(default_factory=list)   # (cue, reason)


def filter_whisper(cues, audio_end=None) -> Filtered:
    """Whisper loops / hallucinations: drop cues that are mostly a repeated unit, the known closing phrases, runs of
    >= 3 consecutive cues with the same text (keep the first), cues with an impossible speaking rate, cues past the
    audio end. Loops inside an otherwise normal cue are shortened to two copies."""
    out = Filtered([])
    prev_t, run = None, 0
    for c in cues:
        s, e, t = c
        st = re.sub(r"[\s、。！？!?…,.]", "", t)
        reason = None
        if audio_end is not None and s > audio_end + 0.5:
            reason = "past audio end"
        elif any(p in t for p in HALLU_PHRASES):
            reason = "known hallucination phrase"
        elif len(st) >= 16 and loop_cover(st, min_rep=4, min_total=16) >= 0.7 * len(st):
            reason = "repetition loop"
        elif e - s > 0 and len(st) / max(0.3, e - s) > 18:
            reason = "speaking rate > 18 chars/s"
        if st == prev_t:
            run += 1
        else:
            prev_t, run = st, 1
        if reason is None and run >= 3 and len(st) >= 2:
            reason = "same text >= 3 cues in a row"
        if reason:
            out.dropped.append((c, reason))
        else:
            out.kept.append((s, e, collapse_loops(t)))
    return out


def filter_qwen(cues, audio_end=None) -> Filtered:
    """Qwen3-ASR: drop cues that start after the audio end (its tail hallucination) and pure repetition loops."""
    out = Filtered([])
    for c in cues:
        s, e, t = c
        st = re.sub(r"[\s、。！？!?…,.]", "", t)
        if audio_end is not None and s > audio_end + 0.5:
            out.dropped.append((c, "past audio end"))
        elif len(st) >= 16 and loop_cover(st, min_rep=4, min_total=16) >= 0.7 * len(st):
            out.dropped.append((c, "repetition loop"))
        else:
            out.kept.append((s, e, collapse_loops(t)))
    return out


def clean_cues(cues, min_len=0.5, max_len=1.0):
    """Primary-only output (haas lines as they are): drop cues without any letter, kana, kanji or digit (punctuation,
    stray symbols); give a zero-length cue a short duration (up to max_len, never past the next cue's start, at least
    min_len when the next cue starts later); keep starts strictly increasing so the LRC stays monotonic."""
    cs = [(s, e, " ".join(t.split())) for s, e, t in cues if re.search(r"\w", t)]
    out = []
    for i, (s, e, t) in enumerate(cs):
        if out and s < out[-1][0] + 0.01:
            s = out[-1][0] + 0.01
        if e <= s:
            nxt = cs[i + 1][0] if i + 1 < len(cs) else s + max_len
            e = s + max(min_len, min(max_len, nxt - s))
        out.append((s, e, t))
    return out


# ----------------------------------------------------------------------------------------------------- alignment
@dataclass
class Unit:
    """One output line. `a` = primary (haas) text; '' for a line added where only the references have speech."""
    start: float
    end: float
    a: str
    origin: str = "A"              # "A" (primary cue) | "BC" (gap filled from both references) | "C"/"B" (one reference)
    refs_b: list = field(default_factory=list)
    refs_c: list = field(default_factory=list)
    text: str = ""                 # merged Japanese
    zh: str = ""


def _overlap(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def build_units(a_cues, b_cues, c_cues, gap_min_chars=2, pad=0.6, gap_mode="both"):
    """Primary cues become units. Reference cues that do not overlap any primary cue (+-pad s) are 'orphans';
    orphan runs from B and C that overlap each other in time (gap_mode 'both'), or any orphan C run ('c'), become new
    units if they carry >= gap_min_chars content characters. gap_mode 'none' adds nothing."""
    units = [Unit(s, e, t) for s, e, t in a_cues]
    starts = [u.start for u in units]

    def near(s, e):
        best, bo = None, -1e9
        # units are sorted; scan a window around s
        import bisect
        k = bisect.bisect_left(starts, s)
        for j in range(max(0, k - 6), min(len(units), k + 6)):
            u = units[j]
            o = _overlap(u.start - pad, u.end + pad, s, e if e > s else s + 0.01)
            if o > bo:
                best, bo = j, o
        return best if bo > 0 else None

    orph_b, orph_c = [], []
    for name, cues, orph in (("b", b_cues, orph_b), ("c", c_cues, orph_c)):
        for c in cues:
            j = near(c[0], c[1])
            if j is None:
                orph.append(c)
            else:
                getattr(units[j], "refs_" + name).append(c)
    new = []
    if gap_mode != "none":
        groups = _group(orph_c, 1.5)
        for g in groups:
            g0, g1 = g[0][0], max(c[1] for c in g)
            bs = [c for c in orph_b if _overlap(g0 - 1.0, g1 + 1.0, c[0], max(c[1], c[0] + 0.01)) > 0]
            ctext = "".join(c[2] for c in g)
            if len(content(ctext)) < gap_min_chars:
                continue
            if gap_mode == "both":
                btext = "".join(c[2] for c in bs)
                if len(content(btext)) < gap_min_chars:
                    continue
                if not _similar(content(ctext), content(btext)):
                    continue
            s0 = min([g0] + [c[0] for c in bs]) if bs else g0
            s1 = max([g1] + [c[1] for c in bs]) if bs else g1
            u = Unit(s0, max(s1, s0 + 0.5), "", origin="BC" if bs else "C", refs_b=bs, refs_c=list(g))
            new.append(u)
    allu = sorted(units + new, key=lambda u: (u.start, u.end))
    # keep times strictly increasing for display: an added unit never starts before its predecessor
    for i in range(1, len(allu)):
        if allu[i].start < allu[i - 1].start + 0.01:
            allu[i].start = allu[i - 1].start + 0.01
        if allu[i].end < allu[i].start:
            allu[i].end = allu[i].start
    return allu


def _group(cues, gap):
    out = []
    for c in sorted(cues):
        if out and c[0] - max(x[1] for x in out[-1]) <= gap:
            out[-1].append(c)
        else:
            out.append([c])
    return out


def _similar(x, y, thr=0.34):
    """Character-bigram overlap of two content strings (Dice coefficient) >= thr."""
    if not x or not y:
        return False
    bx = {x[i:i + 2] for i in range(len(x) - 1)} or {x}
    by = {y[i:i + 2] for i in range(len(y) - 1)} or {y}
    return 2 * len(bx & by) / (len(bx) + len(by)) >= thr

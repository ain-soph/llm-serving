"""Merge three Japanese ASR transcripts into one line list with an LLM. Times come from code (units from
textproc.build_units); the model only returns text per line number."""
from __future__ import annotations

import re

from .llm import LLMError, parse_numbered
from .textproc import collapse_loops, content

MERGE_SYSTEM = "你是日语语音识别稿的校对员。只输出要求的格式，不解释。"

MERGE_RULES = """同一段日语音频（成人向 ASMR 同人音声，含亲吻声、喘息、耳语）有三份自动语音识别结果，时间单位为秒：
A = 主稿：最准确、从不编造，但会漏掉语气词和短应答，偶尔漏掉整句，也会写错同音字。
B = 参考 1（Whisper）：字通常完整，但在亲吻、喘息、静音处会编造句子或重复循环，不可全信。
C = 参考 2（Qwen）：准确度与 B 相近，较少编造，时间戳不太准。

任务：逐行校对 A，给出每个编号的最终日语文本。
规则：
1. 编号一一对应：不增、不删、不合并、不拆分，每个编号一行，格式 `[编号] 文本`。
2. 以 A 为准。只在相近时间 B 和 C 都有、而 A 缺少的词句才补进对应编号；A 是明显的同音错字且 B 或 C 给出更合理的写法时改正。只有 B 一份有的内容不要补。
3. 标“（A 无）”的编号是 A 可能漏掉的位置：如果参考在这个时间确实说了一句话，写出这句话；如果参考那里只是拟声、杂音或编造，输出空行 `[编号]`。
4. 不翻译、不加解释、不加括号注释；A 里的亲吻声、喘息等拟声词照原样保留。
5. B 里重复循环、与上下文无关的句子是幻觉，忽略。
6. 全部输出放进一个代码块。"""


# the model sometimes copies the "start-end " prefix of the A lines into its answer (1,168 of 1,453 eval lines);
# it is removed by code (the evaluated behaviour; the prompt was not changed)
ECHO_TIME = re.compile(r"^\s*\d+(?:\.\d+)?\s*[-–~]\s*\d+(?:\.\d+)?\s*")


def _fmt_ref(cues):
    return "\n".join(f"{s:.1f}-{e:.1f} {collapse_loops(t)}" for s, e, t in cues) or "（无）"


def chunk_units(units, max_lines=40, max_span=240.0):
    chunks, cur = [], []
    for i, u in enumerate(units):
        if cur and (len(cur) >= max_lines or u.end - units[cur[0]].start > max_span):
            chunks.append(cur)
            cur = []
        cur.append(i)
    if cur:
        chunks.append(cur)
    return chunks


def merge_prompt(units, idx, b_all, c_all, prev_lines=()):
    lo, hi = units[idx[0]].start - 1.5, units[idx[-1]].end + 1.5
    b = [c for c in b_all if c[1] >= lo and c[0] <= hi]
    c = [x for x in c_all if x[1] >= lo and x[0] <= hi]
    a_lines = []
    for k, i in enumerate(idx, 1):
        u = units[i]
        t = u.a if u.a else "（A 无）"
        a_lines.append(f"[{k}] {u.start:.1f}-{u.end:.1f} {t}")
    ctx = ""
    if prev_lines:
        ctx = "上文（已校对，仅供参考，不要输出）：\n" + "\n".join(prev_lines) + "\n\n"
    return (f"{MERGE_RULES}\n\n{ctx}A（共 {len(idx)} 行，编号 1–{len(idx)}）：\n" + "\n".join(a_lines) +
            f"\n\nB：\n{_fmt_ref(b)}\n\nC：\n{_fmt_ref(c)}\n")


def merge_units(chat, units, b_all, c_all, log=print, max_lines=40, ctx_lines=3, attempts=3):
    """Fill unit.text for every unit. Returns a list of per-chunk problems (empty when all chunks parsed)."""
    problems = []
    done_text = []
    for ci, idx in enumerate(chunk_units(units, max_lines)):
        prompt = merge_prompt(units, idx, b_all, c_all, done_text[-ctx_lines:])
        got = None
        for att in range(attempts):
            try:
                out = chat.complete([{"role": "system", "content": MERGE_SYSTEM}, {"role": "user", "content": prompt}],
                                    temperature=0.2 if att == 0 else 0.6, max_tokens=4096 + 160 * len(idx))
            except LLMError as e:
                log(f"merge chunk {ci}: {e}")
                continue
            d = parse_numbered(out)
            if set(d) >= set(range(1, len(idx) + 1)):
                got = d
                break
            log(f"merge chunk {ci} attempt {att + 1}: {len(set(range(1, len(idx) + 1)) & set(d))}/{len(idx)} numbers")
        for k, i in enumerate(idx, 1):
            u = units[i]
            t = ECHO_TIME.sub("", (got or {}).get(k, "")).strip()
            if u.a:
                # a primary line is never deleted: an empty or wildly longer answer falls back to the primary text
                if not t or len(content(t)) > 3 * len(content(u.a)) + 12:
                    t = u.a
            u.text = t
        if got is None:
            problems.append(f"chunk {ci}: no valid answer, primary text kept")
        done_text += [units[i].text for i in idx if units[i].text]
    return problems

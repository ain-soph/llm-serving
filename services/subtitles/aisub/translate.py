"""Japanese line list -> Chinese with the user's translation prompt (read at run time, never stored in the repo).
Numbered lines in, numbered lines out; chunks carry a few lines of context on both sides."""
from __future__ import annotations

from .llm import LLMError, parse_numbered

ADAPTER = """
（程序调用说明，优先于上面关于 srt 格式和时间轴的要求）输入不是 srt 文件，而是按顺序编号的日语句子 `[编号] 日语`，时间轴由程序负责。
请把“需要翻译”里的每一句译成中文，输出 `[编号] 中文`，每个编号一行，编号与输入一一对应，不增、不删、不合并、不拆分，不要输出日语原文。
每个编号都必须有中文内容（只有拟声、喘息的句子也译成对应的中文拟声）。“上文”“下文”只供理解语境，不要翻译、不要输出。
输出照样放进一个代码块。"""


def build_system(user_prompt: str) -> str:
    return user_prompt.strip() + "\n" + ADAPTER


def chunks(n, size=60):
    return [list(range(i, min(n, i + size))) for i in range(0, n, size)]


def translate_lines(chat, system, ja, log=print, size=60, ctx_before=4, ctx_after=2, attempts=3):
    """ja: list of Japanese strings. Returns (zh list, failed index list). A chunk that keeps failing is split in
    halves (down to 4 lines); lines that still fail are returned in `failed` with an empty translation."""
    zh = [""] * len(ja)
    failed = []

    def run(idx, depth=0):
        before = [f"[{j + 1}] {ja[j]}" for j in range(max(0, idx[0] - ctx_before), idx[0])]
        after = [f"[{j + 1}] {ja[j]}" for j in range(idx[-1] + 1, min(len(ja), idx[-1] + 1 + ctx_after))]
        parts = []
        if before:
            parts.append("上文（不要翻译）：\n" + "\n".join(before))
        parts.append(f"需要翻译（共 {len(idx)} 句，编号 {idx[0] + 1}–{idx[-1] + 1}）：\n" +
                     "\n".join(f"[{j + 1}] {ja[j]}" for j in idx))
        if after:
            parts.append("下文（不要翻译）：\n" + "\n".join(after))
        prompt = "\n\n".join(parts)
        want = [j + 1 for j in idx]
        for att in range(attempts):
            try:
                out = chat.complete([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                    temperature=0.3 if att == 0 else 0.7, max_tokens=4096 + 200 * len(idx))
            except LLMError as e:
                log(f"translate {want[0]}-{want[-1]}: {e}")
                continue
            d = parse_numbered(out)
            got = {k: v for k, v in d.items() if k in want}
            extra = [k for k in d if k not in want]
            if len(got) == len(want) and all(v.strip() for v in got.values()) and not extra:
                for k, v in got.items():
                    zh[k - 1] = v.strip()
                return
            log(f"translate {want[0]}-{want[-1]} attempt {att + 1}: {len(got)}/{len(want)} numbers, "
                f"{sum(1 for v in got.values() if not v.strip())} empty, {len(extra)} extra")
        if len(idx) > 4:
            h = len(idx) // 2
            run(idx[:h], depth + 1)
            run(idx[h:], depth + 1)
        else:
            failed.extend(idx)

    for idx in chunks(len(ja), size):
        run(idx)
    return zh, failed

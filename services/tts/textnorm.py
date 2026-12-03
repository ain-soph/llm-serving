"""Spoken-form text normalization (TN) for the single-voice TTS server (2026-12-02).

Written chat text -> the words a speaker would say, in Chinese spoken form: markdown removed, URLs / e-mails / paths /
file names read out (斜杠, 点, 下划线, ...), numbers, dates, times, ranges, percentages, units and symbols spelled out,
and pronunciation hints for Latin words and polyphones. TN changes the model *input* only; the audio is the model's
own output for that input.

One module, two users (docs/tts.md "文本规范化"):
- `normalize(text)` gives the visible spoken form. The refiner shows it (refine_only) so the user can read and edit it;
  synthesis runs it on raw input (clients that never call refine, e.g. Open WebUI read-aloud). It is idempotent:
  normalize(normalize(x)) == normalize(x), so refined (and edited) text passes through unchanged.
- Pronunciation hints are visible, editable markup: `为{wèi}了`, `行{háng}`, `Qwen{kwen}`. A hint follows one CJK
  character (pinyin with tone mark or tone number) or one Latin word (a respelling). `apply_hints(text)` turns each hint
  into what the model reads best (a monophonic homophone character, or a respelling from RESPELL) right before
  synthesis, so hints are never spoken. A hint the tables do not cover is removed (the base text is read as written).

Inline tags ([breath]) pass through untouched.
"""
import re
import unicodedata

DIGITS = "零一二三四五六七八九"
CJK = "㐀-䶿一-鿿豈-﫿"
_CJK1 = re.compile(f"[{CJK}]")

# ---------------------------------------------------------------- numbers


def cn_int(n: int) -> str:
    """Cardinal: 12 -> 十二, 105 -> 一百零五, 10010 -> 一万零一十, up to 10^16 (beyond: digit by digit)."""
    if n < 0:
        return "负" + cn_int(-n)
    if n == 0:
        return "零"
    if n >= 10 ** 16:
        return cn_digits(str(n))

    def four(x):
        out, zero = "", False
        for unit, name in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
            d = x // unit % 10
            if d:
                out += ("零" if zero else "") + DIGITS[d] + name
                zero = False
            elif out:
                zero = True
        return out

    groups, out, pending_zero = [], "", False
    while n:
        groups.append(n % 10000)
        n //= 10000
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if not g:
            pending_zero = bool(out)
            continue
        if out and (pending_zero or g < 1000):
            out += "零"
        out += four(g) + ("", "万", "亿", "万亿")[i]
        pending_zero = False
    return out[1:] if out.startswith("一十") else out


def cn_digits(s: str) -> str:
    return "".join(DIGITS[int(c)] for c in s if c.isdigit())


def cn_number(s: str) -> str:
    """'1,234.50' -> 一千二百三十四点五零; long digit strings / leading zeros (IDs, codes) digit by digit."""
    s0, s = s, s.replace(",", "")
    neg = s.startswith("-")
    s = s.lstrip("-")
    whole, _, frac = s.partition(".")
    if (len(whole) > 1 and whole.startswith("0")) or len(whole) >= 9 and "," not in s0:
        out = cn_digits(whole)
    else:
        out = cn_int(int(whole or "0"))
    if frac:
        out += "点" + cn_digits(frac)
    return ("负" if neg else "") + out


_MEASURE_LIANG = re.compile(r"(?:个|条|次|位|张|件|种|段|份|本|台|块|只|头|匹|辆|架|间|座|把|层|行|列|点|倍|遍|声|句|天|年|周|"
                            r"小时|分钟|秒钟|岁|样|部|篇|首|集|批|组|轮|步|项|类|层|根|颗|双|对|杯|瓶|碗|口|名|人|下|回|号人)")


def _int_word(s: str, after: str) -> str:
    """Integer before a measure word: 2 个 -> 两个 (not before 月/号/日/点 in dates and times: handled earlier)."""
    if s == "2" and _MEASURE_LIANG.match(after) and not after.startswith(("号", "点")):
        return "两"
    return cn_number(s)

# ---------------------------------------------------------------- tables

SEP_WORD = {"/": "斜杠", "\\": "反斜杠", ".": "点", "-": "杠", "_": "下划线", "?": "问号", "=": "等于", "&": "和",
            "#": "井号", ":": "冒号", "@": "艾特", "~": "波浪号", "%": "百分号", "+": "加", "!": "感叹号", "*": "星号",
            "|": "竖线", "^": "尖号", "$": "美元符", ",": "逗号", ";": "分号", "'": "", '"': ""}

# Units after a number (case-sensitive). Spoken the way Chinese speakers say them in tech chat.
UNITS = [("tokens/s", "token每秒"), ("token/s", "token每秒"), ("tok/s", "token每秒"), ("it/s", "迭代每秒"),
         ("GiB/s", "G每秒"), ("GB/s", "G每秒"), ("MB/s", "兆每秒"), ("Mbps", "兆比特每秒"), ("Gbps", "G比特每秒"),
         ("km/h", "公里每小时"), ("m/s", "米每秒"),
         ("GiB", "G"), ("MiB", "兆"), ("KiB", "K"), ("TiB", "T"), ("GB", "G"), ("MB", "兆"), ("KB", "K"), ("TB", "T"),
         ("kHz", "千赫"), ("MHz", "兆赫"), ("GHz", "G赫兹"), ("Hz", "赫兹"), ("fps", "帧每秒"),
         ("ms", "毫秒"), ("min", "分钟"), ("sec", "秒"), ("s", "秒"), ("h", "小时"),
         ("kWh", "千瓦时"), ("kW", "千瓦"), ("MW", "兆瓦"), ("kg", "公斤"), ("km", "公里"), ("cm", "厘米"), ("mm", "毫米"), ("dB", "分贝"), ("kbps", "千比特每秒"),
         ("℃", "度"), ("°C", "度"), ("°", "度"), ("x", "倍"), ("×", "倍")]
_UNIT_RE = "|".join(re.escape(u) for u, _ in UNITS)
_UNIT_WORD = dict(UNITS)
_PER = {"s": "秒", "秒": "秒", "h": "小时", "小时": "小时", "min": "分钟", "分钟": "分钟", "天": "天", "日": "天", "月": "月",
        "年": "年", "人": "人", "次": "次", "个": "个", "周": "周", "张": "张", "条": "条"}

# Latin words -> hint (what to say). Only words a measurement showed the model misreads, plus forms that need a rule
# (services/tts/finetune/runs/l17-tn, phase A: carrier sentence x 3 seeds, two ASR models). Matched
# case-insensitively on whole words. Measured: "LoRA" / "LORA" / "L O R A" misread, lower-case "lora" read right
# (3/3); every Latin spelling of Qwen garbles inside "Qwen3-TTS"; CUDA / cuda misread, 酷达 read right 3/3. Qwen -> 困
# (kùn): user's choice by ear (2026-12-02, l19-pron listening set: 困 / 昆 / 群 / raw; 昆 kūn sounded too flat).
LEXICON = {"lora": "lora", "qlora": "Q lora", "qwen": "kwen", "cuda": "kuda"}
# Hint (lower case) -> what the model reads best (measured; a hint not listed is passed to the model as written).
RESPELL = {"kwen": "困", "kuda": "酷达"}
# File extensions read letter by letter ("点 txt" -> "点 T X T"); others ("json", "wav") read as a word.
SPELL_EXT = {"txt", "md", "py", "js", "ts", "sh", "csv", "pdf", "png", "jpg", "gif", "mp3", "mp4", "m4a", "srt", "html",
             "css", "c", "h", "gz", "pt", "yml", "cpp", "rs", "go", "db", "exe", "ipynb", "jsonl", "tsv", "svg", "xml",
             "ini", "cfg", "bak", "tmp", "doc", "docx", "xlsx", "pptx", "rtf"}
EXTENSIONS = SPELL_EXT | {"json", "yaml", "toml", "wav", "flac", "zip", "tar", "log", "gguf", "safetensors", "ckpt",
                          "bin", "onnx", "lock", "jpeg", "webp", "opus", "ogg", "aac", "mov", "mkv", "plist", "conf",
                          "env", "java", "swift", "kt", "rb", "php", "lua", "vue", "jsx", "tsx", "zsh", "bash", "fish",
                          "dmg", "pkg", "iso", "epub", "mobi", "key", "pem", "crt", "csr"}

# Polyphones: word -> (index of the character, pinyin). Only contexts with one reading. Raw input gets the hint;
# apply_hints swaps in HOMOPHONE[pinyin] for the model.
# Measured (l17-tn phase A, 35 sentences x 3 seeds, alignment + homophone-template classifier): the fine-tuned voice
# already reads nearly all of these right (2 of 54 validated reads wrong), and a homophone swap where it is not needed
# costs (重新 -> 虫新 / 重试 -> 虫试 garbled in 3 of 9 gens; poly CER 0.8% -> 1.9%). So the default (`polyphones: true`)
# hints only POLY_DEFAULT readings (为 = wèi, user report); `polyphones: "all"` uses the whole table (+ 行 after
# numerals, + the interjection 耶 -> yē). 耶 is left as written by default: user's choice by ear (2026-12-02, l19-pron:
# 椰 / 爷 / raw 耶 -> raw).
POLYPHONES = {}
POLY_DEFAULT = {"wei4"}


def _poly(reading: str, char: str, words: str):
    for w in words.split():
        POLYPHONES[w] = (w.index(char), reading)


_poly("wei4", "为", "为了 为什么 为何 因为 为此 为你 为您 为我 为他 为她 为它 为大家 为自己 为人民 为谁 为啥")
_poly("wei2", "为", "成为 作为 认为 以为 行为 为止 为难 称为 视为 改为 变为 分为 设为 定为 为主 为准 较为 更为 极为 最为 "
                   "作为 身为 为期 为数 为人处")
_poly("hang2", "行", "银行 行业 同行 外行 内行 行情 排行 行号 行列 行家 各行各业 行距 首行 末行 "
                    "本行 上一行 下一行")
_poly("zhang3", "长", "成长 长大 校长 部长 家长 生长 增长 队长 船长 院长 市长 班长 长辈 组长 董事长 长官 学长 局长 社长 "
                     "厂长 县长 省长 科长 所长 处长 团长 长相 长得 助长 年长 师长 首长 酋长 行长")
_poly("chong2", "重", "重新 重复 重来 重启 重试 重装 重做 重写 重叠 重播 重建 重名 重庆 双重 重逢 重置 重构 重排 重跑 "
                     "重测 重录 重训 重算 重发 重开 重生 重演 重温 重返 重申 重合 重组 重连 重载 重刷 重编 重放 层层重重 "
                     "重新开始")
_poly("huan2", "还", "还给 归还 还钱 还款 偿还 还原 退还 还债 奉还 还清 送还 交还 还手 还击 还价")
_poly("hao4", "好", "爱好 好奇 好学 好客 嗜好 喜好 好胜 好动 好色 偏好")
_poly("du1", "都", "首都 成都 都市 京都 都城 古都 国都 都会")
_poly("yue4", "乐", "音乐 乐器 乐队 乐曲 乐谱 乐团 声乐 器乐 乐理 民乐 乐章 配乐")
_poly("jiao4", "觉", "睡觉 午觉 一觉 觉醒来")
_poly("chu3", "处", "处理 相处 处于 处置 处境 处罚 处分 处事 处方 处决 处在 处世 处女")
_poly("shao4", "少", "少年 少女 少爷 少儿 少将 少校 少妇 少帅 青少年")
_poly("cha1", "差", "差别 差异 误差 偏差 差距 时差 差值 差额 落差 公差 温差 差分 方差 残差 极差 均方差 标准差")
_poly("chai1", "差", "出差 差事 差遣 差使 公差人员")
_poly("tiao2", "调", "调整 调试 调节 调参 微调 调优 协调 空调 调和 调皮 调剂 调理 调教 调配 调制 调味 调侃 失调 调控 "
                    "调色 调音 调解 调速")
_poly("diao4", "调", "调用 调查 声调 音调 调度 语调 调动 调研 调换 调派 曲调 基调 腔调 论调 调子 单调 调档 调取 调包 "
                    "调虎离山 强调 格调 色调 低调 高调 跑调 走调 情调 笔调")
_poly("zhong4", "种", "种植 种地 种树 种菜 种田 耕种 播种 栽种 种花 接种")
_poly("liang2", "量", "测量 量一下 量体温 丈量 量身 估量 打量 商量 思量 掂量 量尺寸")
_poly("kong4", "空", "空闲 有空 空白 空格 填空 空隙 空缺 空位 空地 抽空 没空 空儿 空当 留空 空出 空着")
_poly("dang4", "当", "上当 当作 当成 适当 恰当 妥当 当真 稳当 当铺 停当 当做 得当 当回事 当天 当晚 当年 当日 当时 "
                   "一个当俩")
_poly("ying4", "应", "应用 响应 回应 反应 适应 对应 供应 应对 应付 应聘 应邀 答应 呼应 感应 效应 照应 应变 应验 应届 "
                    "应急 应战 应和 报应 顺应 相应")
_poly("zhong4", "中", "中奖 命中 打中 击中 猜中 中毒 中暑 中弹 考中 选中 看中 中选 正中下怀 中标 中招 中计 射中")
_poly("lei3", "累", "累计 积累 累积 日积月累 累加 累进 连累 牵累 累及")
_poly("shi4", "似", "似的")
_poly("zai4", "载", "下载 加载 载入 装载 负载 卸载 载体 承载 满载 搭载 载重 运载 超载 车载 记载量 载客 预加载")
_poly("zai3", "载", "记载 转载 刊载 登载 连载 千载难逢 一年半载 下载量")
_poly("jin3", "尽", "尽量 尽快 尽管 尽早 尽可能 尽先 尽着")
_poly("ji3", "给", "给予 供给 补给 自给自足 配给 给养")
_poly("zhuan4", "传", "传记 自传 列传 外传 水浒传 经传 小传")
_poly("qu3", "曲", "歌曲 曲子 作曲 曲目 戏曲 舞曲 乐曲 曲谱 插曲 主题曲 片尾曲 片头曲 词曲 曲风 序曲 组曲 单曲")
_poly("lv4", "率", "效率 概率 频率 比率 准确率 召回率 利率 汇率 速率 功率 采样率 码率 帧率 比特率 错误率 成功率 胜率 "
                  "命中率 失败率 增长率 学习率 丢包率 占用率 利用率 识别率 覆盖率 精确率 错字率 字错率 词错率 通过率 "
                  "转化率 回报率 收益率 概率论 分辨率 生成率 失控率 一次性率")
_poly("jiao4", "校", "校对 校准 校验 校正 校订 校勘 校样 校核")
_poly("chao2", "朝", "朝着 朝向 朝代 王朝 朝廷 唐朝 明朝 清朝 朝拜 朝圣 朝野 朝南 朝北 朝东 朝西 朝外 朝里 朝上 朝下")
_poly("zhuo2", "着", "着手 着重 着装 着陆 穿着 着眼 着想 着力 着色 着笔 附着 执着 衣着 着落 沉着 着实 着墨")
_poly("ji1", "奇", "奇数 奇偶")
_poly("zi3", "仔", "仔细")
_poly("dei3", "得", "得花 得去 得走 得要 就得 还得 你得 我得 他得 她得 必须得 总得 都得 也得")
_poly("liao3", "了", "了解 了不起 受不了 不得了 了结 了却 了如指掌 一目了然 了然 明了 不了了之 了得 免不了 少不了 "
                    "忘不了 跑不了 来不了 去不了 好不了")
_poly("zhao2", "着", "睡着 着急 着火 着凉 找着 着迷 猜着 够着 摸着头脑 犯不着 用不着 着慌")
for w in ("一行人", "行业内行", "各行各业", "日积月累", "千载难逢", "一年半载", "水浒传", "层层重重", "公差人员",
          "正中下怀", "调虎离山", "自给自足", "了如指掌", "一目了然", "不了了之", "摸着头脑", "为人处", "觉醒来",
          "上一行", "下一行", "量尺寸", "记载量", "下载量", "预加载", "一个当俩", "当回事", "概率论", "一次性率"):
    POLYPHONES.pop(w, None)          # idioms / overlapping forms that are not clean single-reading contexts
_poly("wei2", "为", "为人处世")
POLYPHONES["上一行"] = (2, "hang2")
POLYPHONES["下一行"] = (2, "hang2")
POLYPHONES["下载量"] = (1, "zai4")

# Numeric pinyin -> a common monophonic character with that reading (what the model reads for a hint).
HOMOPHONE = {"wei4": "位", "wei2": "维", "hang2": "航", "xing2": "型", "zhang3": "掌", "chang2": "尝", "chong2": "虫",
             "zhong4": "众", "zhong1": "钟", "huan2": "环", "hai2": "孩", "hao4": "号", "hao3": "郝", "du1": "嘟",
             "dou1": "兜", "yue4": "月", "le4": "勒", "jiao4": "叫", "jue2": "决", "chu3": "楚", "chu4": "触",
             "shao4": "绍", "cha1": "插", "chai1": "拆", "cha4": "岔", "tiao2": "条", "diao4": "掉", "zhong3": "肿",
             "liang2": "粮", "liang4": "亮", "kong4": "控", "dang4": "荡", "ying4": "映", "ying1": "英", "lei3": "垒",
             "lei4": "泪", "shi4": "是", "zai4": "在", "zai3": "宰", "jin3": "仅", "jin4": "进", "ji3": "挤", "ji4": "记",
             "zhuan4": "赚", "qu3": "取", "qu1": "驱", "lv4": "绿", "chao2": "潮", "zhao1": "招", "zhuo2": "酌",
             "ji1": "机", "zi3": "子", "de2": "德", "di4": "第", "xi4": "细", "bei1": "杯", "bei4": "被", "jiang1": "江",
             "jiang4": "酱", "ye1": "椰"}
# Readings without a clean homophone (děi, liǎo, zháo): the hint is shown and removed, the character is kept.

_TONES = {"ā": "a1", "á": "a2", "ǎ": "a3", "à": "a4", "ē": "e1", "é": "e2", "ě": "e3", "è": "e4", "ī": "i1", "í": "i2",
          "ǐ": "i3", "ì": "i4", "ō": "o1", "ó": "o2", "ǒ": "o3", "ò": "o4", "ū": "u1", "ú": "u2", "ǔ": "u3", "ù": "u4",
          "ǖ": "v1", "ǘ": "v2", "ǚ": "v3", "ǜ": "v4", "ü": "v0"}
_MARK = {}
for _k, _v in _TONES.items():
    _MARK[(_v[0], _v[1])] = _k


def pinyin_num(p: str) -> str:
    """'wèi' / 'wei4' / 'lü4' / 'lǜ' -> 'wei4', 'lv4'; neutral tone 5."""
    p = p.strip().lower().replace("u:", "v")
    tone, out = "", []
    for c in p:
        if c in _TONES:
            base, t = _TONES[c]
            out.append(base)
            tone = tone or (t if t != "0" else "")
        else:
            out.append(c)
    s = "".join(out).replace("ü", "v")
    if s and s[-1].isdigit():
        return s
    return s + (tone or "5")


def pinyin_mark(num: str) -> str:
    """'wei4' -> 'wèi', 'lv4' -> 'lǜ', 'le5' -> 'le' (the tone mark goes on a/e, the o of ou, else the last vowel)."""
    syl, tone = (num[:-1], num[-1]) if num[-1:].isdigit() else (num, "5")
    syl = syl.replace("v", "ü")
    if tone in "05":
        return syl
    for target in ("a", "e", "ou"):
        i = syl.find(target)
        if i >= 0:
            break
    else:
        i = max(syl.rfind(v) for v in "iouü")
    v = syl[i]
    key = ("v" if v == "ü" else v, tone)
    return syl[:i] + _MARK.get(key, v) + syl[i + 1:]

# ---------------------------------------------------------------- hints

_HINT_BODY = r"[A-Za-z0-9āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜü' ]{1,32}"
HINT = re.compile(rf"(?P<base>[{CJK}]|[A-Za-z][A-Za-z0-9'+]*)\{{(?P<hint>{_HINT_BODY})\}}")
TAG = re.compile(r"\[[A-Za-z][A-Za-z0-9_ -]{0,31}\]")
PROTECT = re.compile(f"{TAG.pattern}|{HINT.pattern}")


def apply_hints(text: str, respell: dict | None = None) -> str:
    """Model-input only: X{hint} -> what the model should read (never the hint markup itself)."""
    table = RESPELL if respell is None else respell

    def sub(m):
        base, hint = m.group("base"), m.group("hint").strip()
        if _CJK1.fullmatch(base):
            return HOMOPHONE.get(pinyin_num(hint), base) if re.fullmatch(r"[a-zü:āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]+[0-5]?",
                                                                          hint.lower()) else base
        return table.get(hint.lower(), hint)

    return HINT.sub(sub, text)


def strip_hints(text: str) -> str:
    return HINT.sub(lambda m: m.group("base"), text)

# ---------------------------------------------------------------- markdown


def strip_markdown(text: str) -> str:
    text = re.sub(r"(?m)^\s*```[^\n]*$", "", text)                         # code fences (content kept)
    text = re.sub(r"`([^`\n]+)`", r"\1", text)                              # inline code
    text = re.sub(r"!\[([^\]\n]*)\]\(([^)\s]+)[^)]*\)", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"(?<!\])\[([^\]\n]+)\]\(([^)\s]+)[^)]*\)",                # [text](url): the text; url if no text
                  lambda m: m.group(1) if m.group(1).strip() else m.group(2), text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text)                       # headings
    text = re.sub(r"(?m)^\s*(?:[-*_]\s*){3,}$", "", text)                   # horizontal rules
    text = re.sub(r"(?m)^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$", "", text)   # table separator rows
    text = re.sub(r"(?m)^\s*\|(.*)\|\s*$", lambda m: "，".join(c.strip() for c in m.group(1).split("|")) + "。", text)
    text = re.sub(r"(?m)^\s*>[> ]*", "", text)                              # block quotes
    text = re.sub(r"(?m)^(\s*)[-*+•]\s+", r"\1", text)                       # bullets
    text = re.sub(r"(?m)^(\s*)(\d{1,3})[.)]\s+", r"\1\2，", text)             # numbered list "1. x" -> "1，x"
    text = re.sub(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", r"\2", text)             # bold
    text = re.sub(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])", r"\1", text)   # *italic*
    text = re.sub(r"(?<![\w])_(?=\S)([^_\n]+?)(?<=\S)_(?![\w])", r"\1", text)       # _italic_ (not snake_case)
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    text = re.sub(r"\[\^[^\]]*\]", "", text)                                 # footnote refs
    text = re.sub(r"</?(?:br|p|div|span|b|i|em|strong|code|pre|sup|sub|u|small|details|summary)\b[^>]*>", " ", text)
    text = re.sub("[\U0001F000-\U0001FAFF☀-➿️‍]", "", text)   # emoji
    return text

# ---------------------------------------------------------------- dates, times


def _date(y, m, d) -> str:
    return f"{cn_digits(y)}年{cn_int(int(m))}月" + (f"{cn_int(int(d))}日" if d else "")


def _valid_date(m, d) -> bool:
    return 1 <= int(m) <= 12 and (d is None or 1 <= int(d) <= 31)


_RANGE_SEP_TS = r"\s*(?:-|–|—|~|～|－)\s*"
_DATE = re.compile(r"(?<![\d.\-/])((?:19|20)\d{2})([-/.])(\d{1,2})\2(\d{1,2})(?![\d])")
_DATE_CN = re.compile(r"(?<!\d)(\d{4})\s*年\s*(?:(\d{1,2})\s*月\s*(?:(\d{1,2})\s*[日号])?)?")
_MD_CN = re.compile(r"(?<![\d.])(\d{1,2})\s*月\s*(\d{1,2})\s*([日号])")
_TIME = re.compile(r"(?<![\d:.])([01]?\d|2[0-3])[:：]([0-5]\d)(?:[:：]([0-5]\d))?(?![\d:])")


def read_date_token(tok: str) -> str | None:
    m = re.fullmatch(r"((?:19|20)\d{2})([-/.])(\d{1,2})\2(\d{1,2})", tok)
    if m and _valid_date(m.group(3), m.group(4)):
        return _date(m.group(1), m.group(3), m.group(4))
    return None


# Media timestamps: a fraction of a second (02:02.05, 1:02:03.5) is always a media position -> 二分零二秒零五;
# h:mm:ss / mm:ss without a fraction is a media position when a media word is near (时间戳, 视频, 原声, ...) or it is in
# a range with a fractional one, otherwise a clock time (13:05 -> 十三点零五分).
_TS = r"(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d{1,3})?"
_TS_RANGE = re.compile(rf"(?<![\d:.])({_TS}){_RANGE_SEP_TS}({_TS})(?![\d:])|(?<![\d:.])(\d{{1,2}}:\d{{2}}\.\d{{1,3}}|"
                       rf"\d{{1,2}}:\d{{2}}:\d{{2}}\.\d{{1,3}})(?![\d:])")
_MEDIA_WORDS = re.compile(r"时间戳|时长|持续|用时|耗时|进度|视频|音频|片段|原声|录播|录音|播放|直播|歌曲|字幕|音轨|开头|结尾|位置|处|秒处|timestamp", re.I)


def _media_context(m) -> bool:
    """A media word in the 12 characters before, or 处 / 的位置 right after."""
    return bool(_MEDIA_WORDS.search(m.string[max(0, m.start() - 12):m.start()]) or
                re.match(r"\s*(?:处|的位置|那里|左右的位置)", m.string[m.end():]))


def media_time(ts: str) -> str:
    parts = ts.split(":")
    sec, _, frac = parts[-1].partition(".")
    h, m = (parts[0], parts[1]) if len(parts) == 3 else (None, parts[0])
    out = ""
    if h is not None and int(h):
        out += f"{cn_int(int(h))}小时"
    if int(m) or out:
        out += ("零" if out and int(m) < 10 else "") + f"{cn_int(int(m))}分"
    if int(sec) or frac or not out:
        out += ("零" if out and int(sec) < 10 else "") + f"{cn_int(int(sec))}秒" + cn_digits(frac)
    return out


def _timestamps(m) -> str:
    if m.group(3):
        return media_time(m.group(3))
    a, b = m.group(1), m.group(2)
    near = _media_context(m)
    if "." in a or "." in b or near or a.count(":") == 2:
        return f"{media_time(a)}到{media_time(b)}"
    ca, cb = _TIME.fullmatch(a), _TIME.fullmatch(b)
    return f"{_time(ca)}到{_time(cb)}" if ca and cb else m.group(0)


def _clock_or_media(m) -> str:
    if _media_context(m):
        return media_time(m.group(0).replace("：", ":"))
    return _time(m)


def _time(m) -> str:
    h, mi, s = m.group(1), m.group(2), m.group(3)
    out = f"{cn_int(int(h))}点" + ("" if mi == "00" and not s else ("零" if mi.startswith("0") else "") +
                                  f"{cn_int(int(mi))}分")
    if s:
        out += ("零" if s.startswith("0") and s != "00" else "") + (f"{cn_int(int(s))}秒" if s != "00" else "")
    return out

# ---------------------------------------------------------------- URLs, e-mails, paths, file names

_URL = re.compile(r"(?:(?:https?|ftp|ssh|file|git)://|www\.)[^\s，。；！？、（）()<>“”\"'】]+", re.I)
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_TLD = "com|cn|net|org|io|ai|dev|app|me|co|edu|gov|info|xyz|tv|jp|uk|de|so|sh|cc|top|site|tech|cloud|github"
_DOMAIN = re.compile(rf"(?<![\w@./-])(?:[A-Za-z0-9-]+\.)+(?:{_TLD})(?:/[^\s，。；！？、（）()<>“”\"']*)?(?![\w])")
_PATH_CHARS = rf"[\w{CJK}.\-+@%~=#]"
_PATH = re.compile(rf"(?<![\w{CJK}.:/])(?:~|\.{{1,2}}|[A-Za-z]:)?(?:[/\\]{_PATH_CHARS}+)+[/\\]?"
                   rf"|(?<![\w{CJK}./\\])(?:{_PATH_CHARS}+[/\\])+{_PATH_CHARS}*")
_EXT = "|".join(sorted(EXTENSIONS, key=len, reverse=True))
_FILE = re.compile(rf"(?<![\w{CJK}./\\-])((?:[\w{CJK}\-+]+\.)*[\w{CJK}\-+]*[\w{CJK}])\.({_EXT})(?![\w.])", re.I)
_SEP_SPLIT = re.compile(r"([/\\.\-_?=&#:@~%+!*,;|^$'\"])")


def _read_word(w: str) -> str:
    """One alphanumeric piece of a path / URL / identifier: a date token -> date, digits -> digit by digit (codes,
    years, numbering like 07), Latin and CJK as written; mixed letters+digits split ("v2" -> "v二")."""
    if not w:
        return ""
    if w.isdigit():
        return cn_digits(w)
    return re.sub(r"\d+", lambda m: cn_digits(m.group()), w)


def read_compound(tok: str, ext_ok: bool = True) -> str:
    """Path / URL / file name / identifier -> spoken: every separator is a word (斜杠, 点, 下划线, 杠, ...), dates
    (2026-11-29) get the date reading, nothing is dropped. A trailing extension is spelled where natural (点 T X T)."""
    out = []
    date_re = r"(?:19|20)\d{2}([-/.])\d{1,2}\1\d{1,2}(?!\d)"
    # a word piece stops where a date starts (Open WebUI eats the "_" of "对比_2026-11-29", leaving "对比2026-11-29")
    for m in re.finditer(rf"{date_re}|(?:(?!(?<!\d)(?:19|20)\d{{2}}[-/.]\d{{1,2}}[-/.]\d)[^/\\.\-_?=&#:@~%+!*,;|^$'\"])+|.",
                         tok):
        piece = m.group()
        date = read_date_token(piece) if len(piece) >= 8 else None
        if date:
            out.append(date)
        elif _SEP_SPLIT.fullmatch(piece):
            out.append(SEP_WORD.get(piece, piece))
        else:
            out.append(_read_word(piece))
    if ext_ok and len(out) >= 2 and out[-2] == "点":
        ext = tok.rsplit(".", 1)[-1]
        if ext.lower() in SPELL_EXT:
            out[-1] = " ".join(ext.upper())
    return _join(out)


def _join(parts) -> str:
    s = ""
    for p in parts:
        if s and p and s[-1].isascii() and s[-1].isalnum() and p[0].isascii() and p[0].isalnum():
            s += " "
        s += p
    return s


def read_url(url: str, mode: str = "full") -> str:
    body = re.sub(r"^[A-Za-z]+://", "", url).rstrip(".,;:!?")
    host, _, rest = body.partition("/")
    if mode == "domain" or (mode == "short"):
        return "链接" + read_compound(host, False)
    return read_compound(host, False) + (("斜杠" + read_compound(rest)) if rest else "")


def read_path(path: str, mode: str = "full") -> str:
    if mode == "generic":
        return "一个路径"
    if mode == "last":
        last = [p for p in re.split(r"[/\\]", path) if p]
        return read_compound(last[-1]) if last else "斜杠"
    return read_compound(path)

# ---------------------------------------------------------------- numbers in running text

_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
_RANGE_SEP = r"\s*(?:-|–|—|~|～|－)\s*"
_RANGE = re.compile(rf"(?<![A-Za-z0-9_.\-–—~～/:])({_NUM})\s?(%|{_UNIT_RE})?{_RANGE_SEP}({_NUM})\s?(%|{_UNIT_RE})?"
                    rf"(?![\w.]*\d|[\-–—~～/:]\d|[A-Za-z])")
_NEG = re.compile(rf"(?<![A-Za-z0-9_.)\]）%])[-－−](\d+(?:\.\d+)?)(\s*(?:℃|°C|°|度))?")
_GROUPS = re.compile(r"(?<![A-Za-z0-9_.\-])\d{2,4}(?:-\d{2,8}){2,}(?![\d\-])|(?<![A-Za-z0-9_.\-])0\d{1,3}-\d{5,8}(?![\d\-])")
_PERCENT = re.compile(rf"({_NUM})\s*([%％‰])")
_FRACTION = re.compile(r"(?<![\d/.])(\d)/(\d{1,2})(?![\d/.])")
_UNIT_AFTER = re.compile(rf"({_NUM})\s?({_UNIT_RE})(?![A-Za-z])")
_PER_SLASH = re.compile(rf"(?<=[\w{CJK}])/({'|'.join(sorted(_PER, key=len, reverse=True))})(?![A-Za-z])")
_VERSION = re.compile(r"(?<![A-Za-z0-9_.])([vV])?(\d+(?:\.\d+){2,}|(?<=[vV])\d+(?:\.\d+)?)(?:-(\w+))?(?![\w.])")


def _num_unit(num: str, unit: str | None) -> str:
    if unit in ("%", "％"):
        return "百分之" + cn_number(num)
    if unit == "‰":
        return "千分之" + cn_number(num)
    return cn_number(num) + (_UNIT_WORD.get(unit, unit) if unit else "")


def _range(m) -> str:
    a, ua, b, ub = m.group(1), m.group(2), m.group(3), m.group(4)
    if a.startswith("0") and len(a.split(".")[0]) > 1 or b.startswith("0") and len(b.split(".")[0]) > 1:
        return m.group(0)                                  # 0013-8000: codes, not ranges
    if ua is None and ub in ("%", "％"):
        ua = ub
    left = _num_unit(a, ua if ua not in (None,) and (ua in ("%", "％") or ua != ub) else None) if ua else cn_number(a)
    return f"{left}到{_num_unit(b, ub)}"


def _version(m) -> str:
    v, num, suffix = m.group(1), m.group(2), m.group(3)
    out = ("V" if v else "") + "点".join(cn_int(int(p)) if len(p) < 5 else cn_digits(p) for p in num.split("."))
    if suffix:
        out += "杠" + _read_word(suffix)
    return out


def numbers(text: str) -> str:
    text = _DATE.sub(lambda m: _date(m.group(1), m.group(3), m.group(4))
                     if _valid_date(m.group(3), m.group(4)) else m.group(0), text)
    text = _DATE_CN.sub(lambda m: cn_digits(m.group(1)) + "年" + (f"{cn_int(int(m.group(2)))}月" if m.group(2) else "")
                        + (f"{cn_int(int(m.group(3)))}日" if m.group(3) else ""), text)
    text = _MD_CN.sub(lambda m: f"{cn_int(int(m.group(1)))}月{cn_int(int(m.group(2)))}{m.group(3)}", text)
    text = _TS_RANGE.sub(_timestamps, text)
    text = _TIME.sub(_clock_or_media, text)
    text = _VERSION.sub(_version, text)
    text = _GROUPS.sub(lambda m: "，".join(cn_digits(g) for g in re.split(r"[-\s]", m.group(0))), text)
    text = _RANGE.sub(_range, text)
    text = re.sub(r"(?<=[A-Za-z0-9])[-‐](?=[A-Za-z])|(?<=[A-Za-z])[-‐](?=\d)", " ", text)   # Qwen3-TTS, GPT-4o
    text = re.sub(r"(?<=[A-Z]{2} )(\d{4})(?![\d.])|(?<=[A-Z]{3} )(\d{4})(?![\d.])",
                  lambda m: cn_digits(m.group(0)), text)                        # RTX 4090 -> 四零九零
    text = _NEG.sub(lambda m: ("零下" + cn_number(m.group(1)) + "度") if m.group(2) else "负" + cn_number(m.group(1)),
                    text)
    text = _PERCENT.sub(lambda m: ("千分之" if m.group(2) == "‰" else "百分之") + cn_number(m.group(1)), text)
    text = _FRACTION.sub(lambda m: f"{cn_int(int(m.group(2)))}分之{cn_int(int(m.group(1)))}"
                         if 0 < int(m.group(1)) < int(m.group(2)) <= 10 else m.group(0), text)
    # 70w / 3k (internet 万 / 千): read as the number + the letter, as the user says it (七十W); 万 / 千 only if the
    # user edits it in refine. A letter followed by more letters is a unit (kW, kWh, kg) or a word.
    text = re.sub(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)([wWkK])(?![A-Za-z])", lambda m: cn_number(m.group(1)) + m.group(2).upper(),
                  text)
    text = _UNIT_AFTER.sub(lambda m: cn_number(m.group(1)) + _UNIT_WORD[m.group(2)], text)
    text = _PER_SLASH.sub(lambda m: "每" + _PER[m.group(1)], text)
    text = re.sub(r"第\s*(\d+)", lambda m: "第" + cn_number(m.group(1)), text)
    # digits glued to Latin letters (Qwen3, H100, RTX4090, GPT-4o): <= 3 digits cardinal, longer digit by digit
    text = re.sub(r"(?<=[A-Za-z])(\d+(?:\.\d+)?)",
                  lambda m: (cn_digits(m.group(1)) if len(m.group(1)) >= 4 and "." not in m.group(1)
                             else cn_number(m.group(1))), text)
    text = re.sub(r"(?<=[A-Za-z])[-‐](?=\d)", " ", text)
    # remaining numbers; "2" before a measure word -> 两
    text = re.sub(rf"{_NUM}(?=\s*([{CJK}]?))",
                  lambda m: _int_word(m.group(0), text[m.end():].lstrip()[:2]) if "." not in m.group(0)
                  else cn_number(m.group(0)), text)
    return text

# ---------------------------------------------------------------- symbols, spaces


def symbols(text: str) -> str:
    text = re.sub(r"(?<=[A-Za-z])\+\+", "加加", text)                            # C++
    text = re.sub(r"\s*(?:->|=>|→|⟶)\s*", "到", text)
    text = re.sub(r"\s*(?:<=|≤)\s*", "小于等于", text)
    text = re.sub(r"\s*(?:>=|≥)\s*", "大于等于", text)
    text = re.sub(r"\s*≈\s*", "约等于", text)
    text = re.sub(r"\s*±\s*", "正负", text)
    text = re.sub(r"(?<=[\w{0}])\s*[×*]\s*(?=[\w{0}])".format(CJK), "乘", text)
    text = re.sub(r"(?<![\w])[~～](?=[零一二两三四五六七八九十百千万\d])", "约", text)
    text = re.sub(r"\s*&\s*", "和", text)
    text = re.sub(r"(?<=[\w{0}])\s*\+\s*(?=[\w{0}])".format(CJK), "加", text)
    text = re.sub(r"(?<=[\w{0}])\s*=\s*(?=[\w{0}])".format(CJK), "等于", text)
    text = re.sub(r"(?<=[\w{0}])@(?=[\w{0}])".format(CJK), "艾特", text)
    text = re.sub(r"@(?=[A-Za-z])", "艾特", text)
    text = re.sub(r"#(?=[\w{0}])".format(CJK), "井号", text)
    text = re.sub(r"\s*/\s*", "斜杠", text)
    text = re.sub(r"\s*\\\s*", "反斜杠", text)
    text = re.sub(r"(?<=[A-Za-z0-9{0}])_(?=[A-Za-z0-9{0}])".format(CJK), "下划线", text)
    text = re.sub(r"(?<=[A-Za-z])[-‐](?=[A-Za-z])", " ", text)                  # Qwen-Image, open-source
    text = re.sub(r"\s*\|\s*", "，", text)
    text = re.sub(r"[%％]", "百分号", text)
    text = re.sub(r"[$＄](?=零|一|二|两|三|四|五|六|七|八|九|十)([零一二两三四五六七八九十百千万亿点]+)", r"\1美元", text)
    text = re.sub(r"[¥￥](?=零|一|二|两|三|四|五|六|七|八|九|十)([零一二两三四五六七八九十百千万亿点]+)", r"\1元", text)
    return text


def tidy_spaces(text: str) -> str:
    """No space next to CJK (a half-width space between CJK and a digit/Latin word reads as an odd pause); runs of
    spaces -> one."""
    text = re.sub(rf"(?<=[{CJK}，。？！、；：])[ \t　]+|[ \t　]+(?=[{CJK}，。？！、；：])", "", text)
    return re.sub(r"[ \t　]{2,}", " ", text)

# ---------------------------------------------------------------- lexicon, polyphones


def lexicon_hints(text: str, lexicon: dict) -> str:
    if not lexicon:
        return text
    words = sorted(lexicon, key=len, reverse=True)
    pat = re.compile(r"(?<![A-Za-z{])(" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z'{])", re.I)
    low = {k.lower(): v for k, v in lexicon.items()}
    return pat.sub(lambda m: f"{m.group(1)}{{{low[m.group(1).lower()]}}}", text)


# Short Latin tokens (1-3 letters: language codes zh / en, extensions, unknown acronyms) are spelled letter by letter
# unless they are common words. Upper-case acronyms (2-5 letters) the model already reads as letters stay as written
# (GPU, API, MLX: measured, l17-tn; "A P I" was not better than "API"), except acronyms with a doubled letter, which the
# model collapses ("LLM" -> "L M" in 3 of 3 gens; "L L M" read right 2 of 3): SPELL_UPPER = "doubled" spells those
# (LLM -> LLM{L L M}, SSD -> SSD{S S D}, TTS -> TTS{T T S}). True = spell every upper-case acronym, False = none.
WORDS_SHORT = set("""a i an am as at be by do go he hi if in is it me my no of oh ok on or so to up us we ya yo
add age ago aim air all and any app are arm art ask bad bag bar bed big bit box boy bug bus but buy can cap car cat cut
day did die dig dog dry due eat egg end era eye fan far fat few fit fix fly for fun gap gas get god got gun guy had has
hat her hey him hip his hit hot how ice its job joy key kid law lay leg let lie lip log lot low mad man map max may men
met mix mom mud net new nod nor not now nut odd off oil old one our out own pay pen per pet pie pin pit pop pot put ran
rat raw red rid row run sad saw say sea see set sex she shy sit six sky son spy sum sun tag tap tax tea ten the tie tip
toe too top toy try two use van via war was way web wet who why win won yes yet you zip zoo wow yay bye lol hmm huh omg
min avg dev pro sys tmp etc vs ms com org net www bin lib src usr var opt img doc pkg cmd
mac git vim pip tab vue lua bot ram rom hub fox
cos cry bro cue dot dim con ski evo num rua chu aki""".split())
# Last line: read as words, not letters (2026-12-02 review of the instruct-I2 TN keep list: the speaker reads them as
# words). Not added: doubled letters (aa, ee: "AA制"), language codes / units (de, si, sil) and short romanized
# syllables that are ambiguous in chat text (mi, ka, ku, chi, kan, dei, eya).
SPELL_UPPER = "doubled"


# CamelCase / compound tokens: a word part and an acronym part are read separately (IndexTTS -> Index TTS,
# ChatGPT -> Chat GPT, WebUI -> Web UI, TTSModel -> TTS Model); mixed-case names that are one word stay.
CAMEL_KEEP = {"lora", "qlora", "macos", "ios", "ipados", "watchos", "tvos", "visionos", "github", "gitlab", "pytorch",
              "youtube", "iphone", "ipad", "javascript", "typescript", "openwebui", "deepseek", "huggingface",
              "playstation", "powerpoint", "postgresql", "mysql", "nodejs", "graphql", "devops", "wechat"}


def split_camel(text: str, lexicon: dict) -> str:
    keep = CAMEL_KEEP | {k.lower() for k in lexicon}

    def sub(m):
        w = m.group(0)
        if w.lower() in keep:
            return w
        w = re.sub(r"(?<=[a-z])(?=[A-Z]{2,})", " ", w)            # IndexTTS, ChatGPT, vLLM
        return re.sub(r"(?<=[A-Z])(?=[A-Z][a-z]{2,})", " ", w)     # TTSModel, WebUIServer
    return re.sub(r"(?<![A-Za-z{])[A-Za-z]{3,}(?![A-Za-z{])", sub, text)


def spell_hints(text: str, lexicon: dict) -> str:
    low = {k.lower() for k in lexicon}

    def upper_ok(w):            # an upper-case acronym the model reads as letters without help
        return SPELL_UPPER is False or (SPELL_UPPER == "doubled" and not re.search(r"(.)\1", w))

    def sub(m):
        w = m.group(0)
        if len(w) < 2 or w.lower() in low or w.lower() in WORDS_SHORT or (w.isupper() and upper_ok(w)):
            return w
        return f"{w}{{{' '.join(w.upper())}}}"
    return re.sub(r"(?<![A-Za-z'{.])(?:[A-Za-z]{1,3}|[A-Z]{4,5})(?![A-Za-z'{])", sub, text)


_POLY_RE = {}
# 行 after a numeral / 第 / 每 / 多 as a line count ("第三行", "两行代码") -> háng
_HANG = re.compile(r"((?:第|每|多|[零一二两三四五六七八九十百千几])[零一二两三四五六七八九十百千几]*)行(?!\{)"
                   r"(?=代码|字|数据|文本|日志|命令|输出|记录|内容|注释|配置|文字|[，。！？、；：\s]|$)")
# 耶 as an interjection (sentence end, alone, 耶耶) -> yē; 耶稣 / 耶路撒冷 keep yé.
_YE = re.compile(rf"耶(?![稣路和鲁{{])(?=\s*(?:[！!～~。，,？?…\s]|耶|$))|(?:(?<=[！!～~。，,？?\s])|^)耶(?=耶)")


def polyphone_hints(text: str, table: dict | None = None, which: str = "all") -> str:
    """Longest match left to right; a character that already carries a hint is skipped. which: "all" = the whole
    table + the 行 / 耶 rules, "default" = POLY_DEFAULT readings only (a custom `table` is used as given)."""
    custom = table is not None
    if custom:
        pat = re.compile("|".join(re.escape(w) for w in sorted(table, key=len, reverse=True)))
    else:
        table = POLYPHONES if which == "all" else {w: v for w, v in POLYPHONES.items() if v[1] in POLY_DEFAULT}
        if which not in _POLY_RE:
            _POLY_RE[which] = re.compile("|".join(re.escape(w) for w in sorted(table, key=len, reverse=True)))
        pat = _POLY_RE[which]
    out, pos = [], 0
    for m in pat.finditer(text):
        idx, reading = table[m.group()]
        cut = m.start() + idx + 1
        if text[cut:cut + 1] == "{":
            continue
        out.append(text[pos:cut] + "{" + pinyin_mark(reading) + "}")
        pos = cut
    out.append(text[pos:])
    text = "".join(out)
    if custom:
        return text
    if which == "all":
        text = _YE.sub("耶{yē}", _HANG.sub(r"\1行{háng}", text))
    return text

# ---------------------------------------------------------------- pipeline

DEFAULTS = {"urls": "full", "paths": "full", "lexicon": True, "polyphones": True, "markdown": True}


def parse_options(value) -> dict | None:
    """voice config "normalize": true (default) / false / {urls: full|domain, paths: full|last|generic, lexicon,
    markdown: bools, polyphones: true (measured default set) | "all" | false, extra_lexicon: {word: hint}, respell: {hint: model text}}."""
    if value is False:
        return None
    if value in (None, True):
        value = {}
    if not isinstance(value, dict):
        raise ValueError("voice config normalize must be true, false or an object")
    allowed = set(DEFAULTS) | {"extra_lexicon", "respell"}
    if set(value) - allowed:
        raise ValueError(f"voice config normalize has unknown keys {sorted(set(value) - allowed)}")
    opts = dict(DEFAULTS, **value)
    if opts["urls"] not in ("full", "domain"):
        raise ValueError("voice config normalize.urls must be 'full' or 'domain'")
    if opts["paths"] not in ("full", "last", "generic"):
        raise ValueError("voice config normalize.paths must be 'full', 'last' or 'generic'")
    if opts["polyphones"] not in (True, False, "all"):
        raise ValueError("voice config normalize.polyphones must be true, false or 'all'")
    for k in ("lexicon", "markdown"):
        if type(opts[k]) is not bool:
            raise ValueError(f"voice config normalize.{k} must be true or false")
    for k in ("extra_lexicon", "respell"):
        v = opts.get(k) or {}
        if not isinstance(v, dict) or not all(isinstance(a, str) and isinstance(b, str) and a and b for a, b in v.items()):
            raise ValueError(f"voice config normalize.{k} must be an object of non-empty strings")
        opts[k] = v
    opts["lexicon_table"] = ({**LEXICON, **opts["extra_lexicon"]} if opts["lexicon"] else dict(opts["extra_lexicon"]))
    opts["respell_table"] = {**RESPELL, **{k.lower(): v for k, v in opts["respell"].items()}}
    return opts


def normalize(text: str, opts: dict | None = None) -> str:
    """Raw or already-normalized text -> visible spoken form with hints (idempotent)."""
    opts = opts or parse_options(True)
    held = []

    def hold(s):
        held.append(s)
        return chr(0xF0000 + len(held) - 1)

    text = PROTECT.sub(lambda m: hold(m.group(0)), text)
    if opts["markdown"]:
        text = strip_markdown(text)
        text = PROTECT.sub(lambda m: hold(m.group(0)), text)
    text = _URL.sub(lambda m: hold(read_url(m.group(0), opts["urls"])), text)
    text = _EMAIL.sub(lambda m: hold(read_compound(m.group(0), False)), text)
    text = _DOMAIN.sub(lambda m: hold(read_url(m.group(0), opts["urls"])), text)
    text = _PATH.sub(lambda m: hold(read_path(m.group(0), opts["paths"])) if _is_path(m.group(0)) else m.group(0),
                     text)
    text = _FILE.sub(lambda m: hold(read_compound(m.group(0))), text)
    # identifiers with underscores (snake_case, 07_name): read every piece
    text = re.sub(rf"(?<![\w{CJK}])[\w{CJK}]*[A-Za-z0-9{CJK}]_[\w{CJK}]+",
                  lambda m: hold(read_compound(m.group(0))) if re.search(r"[A-Za-z0-9]", m.group(0)) else m.group(0),
                  text)
    text = numbers(text)
    text = symbols(text)
    text = tidy_spaces(text)
    text = _restore(text, held)
    held2 = []
    text = PROTECT.sub(lambda m: (held2.append(m.group(0)), chr(0xF0000 + len(held2) - 1))[1], text)
    text = split_camel(text, opts["lexicon_table"])
    text = spell_hints(text, opts["lexicon_table"])
    text = lexicon_hints(text, opts["lexicon_table"])
    text = _restore(text, held2)
    if opts["polyphones"]:
        text = polyphone_hints(text, which="all" if opts["polyphones"] == "all" else "default")
    return tidy_spaces(text)


def _restore(text: str, held: list) -> str:
    for _ in range(4):                       # held pieces may contain earlier placeholders
        new = re.sub("[\U000F0000-\U000FFFFD]", lambda m: held[ord(m.group()) - 0xF0000]
                     if ord(m.group()) - 0xF0000 < len(held) else m.group(), text)
        if new == text:
            break
        text = new
    return text


def _is_path(tok: str) -> bool:
    """A slash-separated token is a path when it starts at a root (/, ~, ./, X:) or has >= 2 separators, or ends in a
    known extension; 'TTS/ASR' or '和/或' stay words joined by 斜杠."""
    if re.match(r"(?:~|\.{1,2}|[A-Za-z]:)?[/\\]\S", tok) and not re.fullmatch(r"/\w{1,6}", tok):
        return True
    seps = len(re.findall(r"[/\\]", tok))
    return seps >= 2 or bool(re.search(rf"\.(?:{_EXT})$", tok, re.I))


def model_text(text: str, opts: dict | None) -> str:
    """Synthesis path: normalize (unless disabled) and turn hints into model input."""
    if opts is None:
        return text
    return apply_hints(normalize(text, opts), opts["respell_table"])

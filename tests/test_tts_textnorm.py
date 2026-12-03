"""services/tts/textnorm.py: spoken-form normalization rules, hints, idempotence (2026-12-02)."""
import importlib.util
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("textnorm", Path(__file__).resolve().parents[1] / "services/tts/textnorm.py")
tn = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tn)


def N(text, **opts):
    return tn.normalize(text, tn.parse_options(opts or True))


class NumberTests(unittest.TestCase):
    def test_cardinals(self):
        for n, s in [(0, "零"), (10, "十"), (12, "十二"), (20, "二十"), (105, "一百零五"), (1024, "一千零二十四"),
                     (10000, "一万"), (10010, "一万零一十"), (2923, "二千九百二十三"), (100000000, "一亿"),
                     (120000, "十二万"), (1000001, "一百万零一")]:
            self.assertEqual(tn.cn_int(n), s, n)

    def test_decimals_and_codes(self):
        self.assertEqual(tn.cn_number("1.5"), "一点五")
        self.assertEqual(tn.cn_number("0.801"), "零点八零一")
        self.assertEqual(tn.cn_number("2,923"), "二千九百二十三")
        self.assertEqual(tn.cn_number("007"), "零零七")
        self.assertEqual(tn.cn_number("13800138000"), "一三八零零一三八零零零")

    def test_measure_words_and_spaces(self):
        self.assertEqual(N("共 8 个文件：1 段原声、6 段克隆试听和 1 个文本文件。"),
                         "共八个文件：一段原声、六段克隆试听和一个文本文件。")
        self.assertEqual(N("一共 2 个模型"), "一共两个模型")
        self.assertEqual(N("2 月"), "二月")
        self.assertEqual(N("第 3 行"), "第三行")
        self.assertEqual(N("第 3 行", polyphones="all"), "第三行{háng}")

    def test_ranges(self):
        self.assertEqual(N("挑出 12–20 条干净参考"), "挑出十二到二十条干净参考")
        self.assertEqual(N("3-5 秒"), "三到五秒")
        self.assertEqual(N("10%–20%"), "百分之十到百分之二十")
        self.assertEqual(N("10–20%"), "百分之十到百分之二十")
        self.assertEqual(N("1.5–2 GB"), "一点五到二G")
        self.assertEqual(N("3~5 天"), "三到五天")
        self.assertEqual(N("3～5 天"), "三到五天")
        self.assertEqual(N("5—8 个"), "五到八个")

    def test_not_ranges(self):
        self.assertEqual(N("-5℃"), "零下五度")
        self.assertEqual(N("温度-3"), "温度负三")
        self.assertEqual(N("2026-12-02"), "二零二六年十二月二日")
        self.assertEqual(N("电话 138-0013-8000"), "电话一三八，零零一三，八零零零")
        self.assertEqual(N("010-12345678"), "零一零，一二三四五六七八")
        self.assertEqual(N("v1.2-3"), "V一点二杠三")
        self.assertEqual(N("Qwen3-TTS"), "Qwen{kwen}三TTS{T T S}")
        self.assertEqual(N("open-source"), "open source")

    def test_dates_times(self):
        self.assertEqual(N("11 月 26 日"), "十一月二十六日")
        self.assertEqual(N("2026年12月2日"), "二零二六年十二月二日")
        self.assertEqual(N("2026/11/29"), "二零二六年十一月二十九日")
        self.assertEqual(N("会议 13:05 开始"), "会议十三点零五分开始")
        self.assertEqual(N("下午 3:00–4:30"), "下午三点到四点三十分")
        self.assertEqual(N("的 02:02.05–02:13.45。"), "的二分零二秒零五到二分十三秒四五。")
        self.assertEqual(N("视频 01:23 处"), "视频一分二十三秒处")
        self.assertEqual(N("持续 1:30:00"), "持续一小时三十分")

    def test_percent_units_versions(self):
        self.assertEqual(N("占 12%"), "占百分之十二")
        self.assertEqual(N("24 GB 显存"), "二十四G显存")
        self.assertEqual(N("120 tok/s"), "一百二十token每秒")
        self.assertEqual(N("5 kW"), "五千瓦")
        self.assertEqual(N("300 ms"), "三百毫秒")
        self.assertEqual(N("v1.2.3"), "V一点二点三")
        self.assertEqual(N("Python 3.12"), "Python三点一二")
        self.assertEqual(N("1/2 的样本"), "二分之一的样本")
        self.assertEqual(N("RTX 4090 和 H100"), "RTX四零九零和H一百")
        self.assertEqual(N("每人 5 元/人"), "每人五元每人")

    def test_internet_w_k_keep_letter(self):
        # user 12-02: 70w is read 七十 + the letter W (not 七十万); k likewise unless a real unit
        self.assertEqual(N("谢谢70w关注"), "谢谢七十W关注")
        self.assertEqual(N("3k 粉丝"), "三K粉丝")
        self.assertEqual(N("4K 视频"), "四K视频")
        self.assertEqual(N("2 kWh"), "二千瓦时")


class SymbolPathTests(unittest.TestCase):
    def test_slash_and_symbols(self):
        self.assertEqual(N("TTS/ASR 两个服务"), "TTS{T T S}斜杠ASR两个服务")
        self.assertEqual(N("输入/输出"), "输入斜杠输出")
        self.assertEqual(N("C++ 和 A & B"), "C加加和A和B")
        self.assertEqual(N("x = 3"), "x等于三")
        self.assertEqual(N("误差 ±5%"), "误差正负百分之五")
        self.assertEqual(N("A -> B"), "A到B")

    def test_urls_emails(self):
        self.assertEqual(N("见 https://github.com/example-user/llm-serving 。"),
                         "见github点com斜杠example杠user斜杠llm{L L M}杠serving。")
        self.assertEqual(N("docs.python.org/3/library"), "docs点python点org斜杠三斜杠library")
        self.assertEqual(N("发到 test.user" + "@" + "example.com"), "发到test点user艾特example点com")
        self.assertEqual(N("https://example.com/a", urls="domain"), "链接example点com")

    def test_paths_and_files(self):
        self.assertEqual(N("已存到：/Volumes/SSD/temp/示例_TTS克隆对比_2026-11-29/"),
                         "已存到：斜杠Volumes斜杠SSD{S S D}斜杠temp斜杠示例下划线TTS{T T S}克隆对比下划线二零二六年十一月二十九日斜杠")
        self.assertEqual(N("07_测试脚本.txt 记录了"), "零七下划线测试脚本点T X T记录了")
        # Open WebUI removes the paired "_" (italics), so the date arrives glued to the word before it
        self.assertEqual(N("/temp/示例TTS克隆对比2026-11-29/"), "斜杠temp斜杠示例TTS{T T S}克隆对比二零二六年十一月二十九日斜杠")
        self.assertEqual(N("运行 services/tts/server.py"), "运行services斜杠tts{T T S}斜杠server点P Y")
        self.assertEqual(N("~/models/voice.json"), "波浪号斜杠models斜杠voice点json")
        self.assertEqual(N("/a/b/c.txt", paths="last"), "c点T X T")
        self.assertEqual(N("见 /a/b/c.txt", paths="generic"), "见一个路径")
        self.assertEqual(N("变量 max_chars"), "变量max下划线chars")

    def test_nothing_dropped_in_paths(self):
        for raw in ("/Volumes/SSD/temp/示例_TTS克隆对比_2026-11-29/", "07_测试脚本.txt", "a_b-c.d/e"):
            out = N(raw)
            for piece in ("Volumes", "SSD", "temp", "示例", "TTS", "克隆对比", "测试脚本"):
                if piece in raw:
                    self.assertIn(piece, out)


class MarkdownTests(unittest.TestCase):
    def test_strip(self):
        self.assertEqual(N("**注意**：先运行 `bin/regress`。"), "注意：先运行bin斜杠regress。")
        self.assertEqual(N("## 安装步骤"), "安装步骤")
        self.assertEqual(N("- 第一步：下载 *权重*"), "第一步：下载权重")
        self.assertEqual(N("详见 [文档](https://example.com/docs)。"), "详见文档。")
        self.assertEqual(N("1. 安装\n2. 运行"), "一，安装\n二，运行")
        self.assertEqual(N("snake_case 不是斜体"), "snake下划线case不是斜体")


class LatinTests(unittest.TestCase):
    def test_lexicon_hints(self):
        self.assertEqual(N("用 LoRA 微调"), "用LoRA{lora}微调")
        self.assertEqual(N("QWEN 和 qwen"), "QWEN{kwen}和qwen{kwen}")
        self.assertEqual(N("Qwen-Image"), "Qwen{kwen} Image")
        self.assertEqual(N("用 CUDA 跑"), "用CUDA{kuda}跑")
        # chosen respellings: the model gets 困 / 酷达 (hints never spoken)
        self.assertEqual(tn.model_text("Qwen3-TTS 用 CUDA", tn.parse_options(True)), "困三T T S用酷达")

    def test_model_names_and_sizes(self):
        self.assertEqual(N("Qwen3-TTS 1.7B、Fish Audio Drama 3、IndexTTS 2.5"),
                         "Qwen{kwen}三TTS{T T S}一点七B、Fish Audio Drama三、Index TTS{T T S}二点五")
        self.assertEqual(N("7B 和 32K 和 80k"), "七B和三十二K和八十K")
        self.assertEqual(N("ChatGPT 和 WebUI 和 vLLM"), "Chat GPT和Web UI和v LLM{L L M}")
        self.assertEqual(N("macOS 和 GitHub"), "macOS和GitHub")
        self.assertEqual(N("约 8–15 秒"), "约八到十五秒")
        self.assertEqual(N("/Volumes/SSD"), "斜杠Volumes斜杠SSD{S S D}")
        self.assertEqual(tn.model_text("挂载 Mac 的 /Volumes/SSD", tn.parse_options(True)), "挂载Mac的斜杠Volumes斜杠S S D")

    def test_short_codes_spelled(self):
        self.assertEqual(N("zh 是中文，en 是英文"), "zh{Z H}是中文，en{E N}是英文")
        self.assertEqual(N("ok 的"), "ok的")
        self.assertEqual(N("GPU 显存"), "GPU显存")
        # upper-case acronyms stay as written unless a letter is doubled (the model collapses LLM -> "L M")
        self.assertEqual(N("API 和 MLX 和 LLM 和 MMLU"), "API和MLX和LLM{L L M}和MMLU{M M L U}")
        self.assertEqual(N("Mac 和 git"), "Mac和git")

    def test_short_words_read_as_words(self):
        # read as words, not letters (I2 TN keep-list review, 2026-12-02): lower / mixed case kept as written
        for w in ("cos", "cry", "bro", "cue", "dot", "dim", "con", "ski", "evo", "num", "rua", "chu", "aki"):
            for v in (w, w.capitalize()):
                self.assertEqual(N(f"今天玩 {v} 了"), f"今天玩{v}了", v)
                self.assertEqual(tn.model_text(f"{v} 一下", tn.parse_options(True)), f"{v}一下", v)
        self.assertEqual(N("cos 服和 bro 的 cue"), "cos服和bro的cue")
        # not added: doubled letters, language codes, units / ids, ambiguous romanized syllables stay spelled
        for w in ("aa", "ee", "de", "si", "sil", "mi", "ka", "ku", "chi", "kan", "dei", "eya"):
            self.assertEqual(N(f"今天玩 {w} 了"), f"今天玩{w}{{{' '.join(w.upper())}}}了", w)
        # upper-case forms are unchanged (non-doubled acronyms stay as written)
        self.assertEqual(N("COS 和 BRO"), "COS和BRO")

    def test_hints_applied_never_spoken(self):
        for text in ("别为{wèi}了凑", "Qwen{kwen}三", "zh{Z H}", "行{háng}业", "得{děi}去", "耶{yē}！"):
            model = tn.apply_hints(text)
            self.assertNotIn("{", model)
            self.assertNotIn("}", model)
        self.assertEqual(tn.apply_hints("为{wèi}了"), "位了")
        self.assertEqual(tn.apply_hints("为{wei4}了"), "位了")
        self.assertEqual(tn.apply_hints("行{háng}业"), "航业")
        self.assertEqual(tn.apply_hints("得{děi}去"), "得去")        # no clean homophone: hint removed, char kept
        self.assertEqual(tn.apply_hints("zh{Z H}"), "Z H")
        self.assertEqual(tn.apply_hints("Qwen{kwen}", {"kwen": "昆"}), "昆")

    def test_pinyin(self):
        self.assertEqual(tn.pinyin_num("wèi"), "wei4")
        self.assertEqual(tn.pinyin_num("lǜ"), "lv4")
        self.assertEqual(tn.pinyin_mark("lv4"), "lǜ")
        self.assertEqual(tn.pinyin_mark("hang2"), "háng")
        self.assertEqual(tn.pinyin_mark("dou1"), "dōu")
        self.assertEqual(tn.pinyin_mark("le5"), "le")


class PolyphoneTests(unittest.TestCase):
    def test_context_hints(self):
        self.assertEqual(N("别为了凑多样性"), "别为{wèi}了凑多样性")
        self.assertEqual(N("为什么"), "为{wèi}什么")
        # default: only the measured set (为 wèi); the model reads the rest right and a homophone swap costs
        for text in ("我以为", "银行行业", "孩子长大了", "请重新启动", "下载模型"):
            self.assertEqual(N(text), text)
        all_ = {"polyphones": "all"}
        self.assertEqual(N("我以为", **all_), "我以为{wéi}")
        self.assertEqual(N("银行行业", **all_), "银行{háng}行{háng}业")
        self.assertEqual(N("孩子长大了", **all_), "孩子长{zhǎng}大了")
        self.assertEqual(N("请重新启动", **all_), "请重{chóng}新启动")
        self.assertEqual(N("这一点非常重要"), "这一点非常重要")       # default reading: no hint
        self.assertEqual(N("谢谢关注！耶！"), "谢谢关注！耶！")             # default: 耶 as written (user 12-02)
        self.assertEqual(N("谢谢关注！耶！", **all_), "谢谢关注！耶{yē}！")
        self.assertEqual(N("耶稣", **all_), "耶稣")

    def test_user_hint_kept(self):
        self.assertEqual(N("为{wéi}了"), "为{wéi}了")          # user's edit wins
        self.assertEqual(N("LoRA{L O R A}"), "LoRA{L O R A}")


class PipelineTests(unittest.TestCase):
    CASES = ["已存到新文件夹：/Volumes/SSD/temp/示例_TTS克隆对比_2026-11-29/",
             "共 8 个文件：1 段原声、6 段克隆试听和 1 个文本文件。试听文件名都标注了模型和语言；07_测试脚本.txt 记录了。",
             "原声取自 11 月 26 日《谢谢70w关注！耶！》的 02:02.05–02:13.45。",
             "挑出 12–20 条干净参考，-5℃，2026-12-02，电话 138-0013-8000，v1.2-3，Qwen3-TTS。",
             "别为了凑多样性用 LoRA 微调，API 在 https://github.com/example-user/llm-serving/blob/main/docs/tts.md 里。",
             "**加粗** 和 `code` 还有 [链接](https://example.com) 以及 snake_case。",
             "好啦，[breath]今天就到这里[breath]，为{wèi}了大家。3k 粉丝，5 kW，4K 视频。",
             "会议 13:05 开始，持续 1:30:00，视频 01:23 处。银行行业都在增长，重新开始，为什么？",
             "今天 cos 了，bro 给个 cue，Cry 一下，aa 制，de 是德语。"]

    def test_idempotent(self):
        for raw in self.CASES:
            once = N(raw)
            self.assertEqual(N(once), once, raw)

    def test_tags_kept(self):
        out = N("好啦，[breath]今天就到这里[breath]，晚安。")
        self.assertEqual(out.count("[breath]"), 2)
        self.assertEqual(tn.model_text("好啦[breath]，为了你", tn.parse_options(True)), "好啦[breath]，位了你")

    def test_disabled_and_options(self):
        self.assertIsNone(tn.parse_options(False))
        self.assertEqual(tn.model_text("1 段 LoRA", None), "1 段 LoRA")
        self.assertEqual(N("为了 LoRA", lexicon=False, polyphones=False), "为了LoRA")
        with self.assertRaises(ValueError):
            tn.parse_options({"urls": "nope"})
        with self.assertRaises(ValueError):
            tn.parse_options({"bogus": 1})
        opts = tn.parse_options({"extra_lexicon": {"Zorbix": "zor bix"}, "respell": {"kwen": "昆"}})
        self.assertEqual(tn.model_text("Qwen 和 Zorbix", opts), "昆和zor bix")
        self.assertEqual(N("两行代码，一行人", polyphones="all"), "两行{háng}代码，一行人")
        self.assertEqual(N("两行代码"), "两行代码")
        with self.assertRaises(ValueError):
            tn.parse_options({"polyphones": "some"})


if __name__ == "__main__":
    unittest.main()

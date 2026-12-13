# 语音合成

服务 `services/tts/server.py` 用 mlx-audio fork（commit 固定在 `uv.lock`）运行 Qwen3-TTS 12Hz 1.7B（Apache-2.0；2026-11-23 起用预量化的 8 位权重），
接口 `POST /v1/audio/speech`（OpenAI 字段，音频边生成边发送）和 `GET /v1/audio/voices`。路由模板：`platform/llama-swap/conf.d/tts.yaml`。
速度与内存：[性能与资源报告](performance.md#语音合成qwen3-tts)。

| 模型 ID | 官方仓库 | 用法 |
| --- | --- | --- |
| `qwen3-tts` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | 9 个预设音色（OpenAI 音色名映射到它们）；`instructions` 控制情感 / 风格 |
| `qwen3-tts-clone` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | 声音克隆：`ref_audio`（1–600 s，3–20 s 效果最好）+ `ref_text`（它的准确转写） |
| `qwen3-tts-design` | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | `instructions` 描述要生成的声音 |

扩展字段：`language`、`seed`、`temperature`（0 = 贪心）、`top_p`（0–1）、`bitrate`（见下）；`speed` 用 ffmpeg atempo（音调不变）；`stream` 可以传，音频总是边生成边发送。
长文本按段落、句子切成每段 ≤ 220 字逐段生成；每段最多生成 50 + 6 × 字数 帧，防止失控生成。

### 单音色模式（`--voice-config`，2026-12-01）

微调出来的 custom_voice 检查点可以用单音色模式提供：`server.py --voice-config FILE`，FILE 是放在仓库外（和检查点放一起）的 JSON：
`voice`（对外的音色名）、`speaker`（检查点 `spk_id` 里的说话人 ID）、`language`（默认 `auto`，请求里的 `language` 不起作用）、
`instructions`（检查点训练过指令才设 true）、可选的 `max_chars`（覆盖 `--max-chars`）和 `text_map`（`[{pattern, replace, ignore_case}]`，
按顺序对 `input` 做正则替换，用来把名字的各种写法统一成模型学过的写法）。
可选的 `punctuation: "prosodic"` 把书面标点换成按停顿训练的模型认识的标记（，短停顿、。长停顿，？！保留），`clause_max_chars` 在过长无标点的片段里于连词前补，。`[breath]` 这类行内标签（`[字母开头的英文/数字/_- ]`，最长 32 字符）原样保留，不会被当成括号换成停顿，分段时也不会被切开。
请求里 `voice` 可以不填、填 `default`、配置的音色名或别名，其他值返回 400。别名：所有 OpenAI 音色名（`alloy`、`coral` 等，大小写不限；2026-12-02 起，因为 llama-swap Playground 这类客户端总会发一个），加上可选的 `voice_aliases`（`{名字: {}}`）；别名就是这一个音色，输出与不填 `voice` 完全相同，`GET /v1/audio/voices` 的 `openai_voices` 列出映射。每个别名的值留给以后的按别名默认设置（如固定 seed、风格；现在还不接受任何键），请求里自己给的值优先。`ref_audio`／`ref_text`／`ref_speaker`（克隆参数）返回 400；
`instructions` 在配置未开启时返回 400；`response_format`、`speed`、`seed`、`temperature`、`top_p` 照常生效。
可选的 `inline_tags`：`keep`（默认，行内标签原样交给模型）、`drop`（先去掉标签，prosodic 模式下换成，），给没用标签训练过的检查点用——它们会把标签里的英文词读出来；或 `canonical`（保留标签，但把跟在标点或空格后面的标签挪到标点前：`好啦，[breath]晚安` → `好啦[breath]，晚安`），给用贴着文字的标签训练过的检查点用——训练时标签只出现在这个位置，标点后的标签分词不同。
可选的 `tags`：检查点训练过的行内标签名列表（如 `["breath"]`，写进文本时是 `[breath]`；`inline_tags: drop` 时不能设）。
单音色的 `GET /v1/audio/voices` 返回 `instructions`（布尔，配置开启才是 true）、`inline_tags`（模式）、`tags`（上面的列表，没配置为 `[]`）、`normalize`（文本规范化是否开启）和 `refine`，客户端据此显示功能（例如 instruct 输入框只在 `instructions` 为 true 时可用，标签插入按钮按 `tags` 生成）。
可选的 `duration_guard`（`true` 用默认值，或给出部分键）：某一段生成的音频长度和它的文字明显对不上时，用下一个 seed
（请求 seed + 1、+ 2；没给 seed 就重新抽样）重新生成这一段，最多 `retries` 次（默认 2）。判定：单位数（中日文字 + 英文/数字词，
行内标签不算）≥ `min_units`（4）且时长 < `min_s_per_unit`（0.13 s）× 单位数 = 提前停止／截断；时长 > `max_base_s`（4 s）+
`max_s_per_unit`（0.4 s）× 单位数 = 长静音／失控。音频本身不做任何修改；几次都不合格时发离合理范围最近的那次。每次重试都写日志，
请求结束的日志行带重试次数。开启后每段生成完才发送（首个音频要等第一段生成完，而不是 0.32 s）；temperature 0（贪心）不重试。
默认阈值只在验证集（val + b，7 个 Qwen3-TTS 微调模型共 4,780 条生成，每段 ≤ 80 字）上调定：4,695 条好的生成里 2 条（0.04 %）被判不合格；提前停止 9 条中抓到 8 条，长静音（段内 > 3.5 s 或结尾 > 2 s）28 条中抓到 10 条。

#### 文本整理（refine，2026-12-02）

两步用法（类似 ChatTTS）：先 `POST /v1/audio/speech` 带 `"refine_only": true`，返回 JSON
`{object: "audio.speech.refined", input, refined, method, fallback, seconds[, chunks, fallback_chunks, breaths_added, note]}`，不合成；
用户看过、改过 `refined` 后，再把它当普通 `input` 发出去合成。`"refine": true` 表示整理完直接合成（模型未就绪时先返回 503，
不会先调 LLM）。`refine_method: "rules"|"llm"` 覆盖默认方法。两个开关只接受 JSON 布尔值。**默认（不带开关）仍是原始输入直接合成。**
整理只放停顿标记，不应用 `text_map`（合成时照常应用），所以整理结果再发回来不会被替换两次。
- `rules`（总是可用）：上面的 prosodic 标点规范化，把合成时本来就会做的处理显示出来、可以编辑。
- `llm`（配置了 `refiner.model` 才有）：让 llama-swap 里**已经加载**的聊天模型按说话人的停顿习惯重放标点（默认零样本；
  `shots` + `examples` 可给少样本，`examples` 是私有 JSONL `{input, output}`）。按句（过长按逗号，再按 `chunk_chars` 硬切，不切开标签）
  分块并行请求；某块只有在文字、英文词间空格、数字内的 `.:,/`、行内标签及其位置都不变时才采用，否则这块用 rules 的结果；全部
  回退时 `method` 报 `rules`。
- 防死锁：本服务自己在 llama-swap 后面，llama-swap 卸载模型前要等进行中的请求。所以只在 `GET /running` 显示该模型 ready 时才调用
  （从不触发加载），所有请求共用一个截止时间 `deadline_s`（默认 25 s，小于 `unloadTimeout` 30 s），第一次失败后其余块不再请求。
  极少数情况下模型在检查后、请求前被卸载，请求会让 llama-swap 去加载它（等本请求结束后才换），本请求按截止时间回退到 rules。
- 配置 `refiner`（可选，`true` 或对象）：`default`（`rules`|`llm`，默认 rules）、`model`、`url`（默认 `http://127.0.0.1:8081`）、
  `api_key_file` 或 `api_key_env`（默认 `LLAMA_API_KEY`）、`shots`（0）、`examples`、`timeout_s`（20）、`deadline_s`（25）、
  `chunk_chars`（200）、`parallel`（2，所有请求共用一个线程池）、`breath`（false）、`breath_min_units`（20）。
  `GET /v1/audio/voices` 返回 `refine: {default, breath, methods}`。
- 插入换气（`"refine_breath": true`，默认关，配置 `refiner.breath` 可改默认；只给用 `[breath]` 训练过的检查点，`inline_tags: drop`
  的音色返回 400；不带 `refine_only`/`refine` 也返回 400）：rules 或 llm 整理完之后，再按规则插 `[breath]`——距开头或上一个 `[breath]` 已有 ≥ `breath_min_units` 个单位
  （中日文字 + 英文/数字词）时，在下一个，前面插一个（后面还有话才插；已有标签的位置不插）。LLM 不插换气：它的输出照旧先过文字/标签
  不变的检查，通过后才插；LLM 自己加了标签的块照样回退。返回多一个 `breaths_added`。规则来自一份带换气标签的训练集（2,451 条、
  2,107 个换气；67 % 紧贴在，前，17 % 在片段开头）上的网格拟合（标点种类 × 距上次换气的单位数 × 下一短语长度），取插入数与真实
  换气数相当的那组。验证集（134 条、100 个真实换气，位置完全一致才算对）：precision 0.28、recall 0.34；同样数量随机插在，前只有
  0.17 / 0.21。换气位置从文字只能弱预测，所以默认关，插完的文本可以再手工改。
- 评测（私有验证集，文字层面：停顿标记位置对真实录音测得的停顿的 F1，按条配对 bootstrap 95% CI）：有标点输入上 llm（零样本/8 例）
  与 rules 打平（ΔF1 −0.01～+0.03，CI 跨 0），32 例更差（−0.08）；**无标点输入**上 rules 为 0，llm 零样本 0.61（CI [0.57, 0.64]），
  8 例与零样本相同。所以默认 rules，llm 按需（主要用于无标点文本），零样本，每块约 0.4 s（独占 GPU 时测）。
  2026-12-13 换成常驻的 `qwen4-35b-a3b`（关思考，temperature 0）后同一套评测：有标点 0.633、无标点 0.603，与原来的
  `qwen3.8-flash-next`（0.622 / 0.609）配对 ΔF1 的 CI 都跨 0（[−0.004, +0.027]、[−0.026, +0.012]），打平；无标点输入 134 条里 4 条回退。
- `refiner.model` 要写 llama-swap **预加载（常驻）**的模型：refiner 从不触发加载，按需或已归档的模型几乎总是不在，
  `refine_method: llm` 就一直静默回退 rules（`fallback: "llm not loaded (<model>)"`，回复里写出模型名）。
  `tests/test_tts_server.py` 检查已部署的 voice config 是否满足这一点。

#### 文本规范化（normalize，2026-12-02）

`services/tts/textnorm.py` 把书面文字改成口语读法（只改**送进模型的输入**，不改模型输出；音频仍是模型对这段输入的原样输出）。
同一套规则用在两处：
- **合成路径**（单音色模式默认开）：每个请求的 `input` 先规范化再分段。不调 refine 的客户端（如 Open WebUI 朗读）也受益。
  请求 `"normalize": false` 或配置 `"normalize": false` 关闭，原文直接合成。配置也可以是对象：`urls`（`full`|`domain`）、
  `paths`（`full`|`last`|`generic`）、`lexicon`、`markdown`（布尔）、`polyphones`（`true`|`"all"`|`false`）、
  `extra_lexicon`（`{词: 提示}`）、`respell`（`{提示: 模型输入}`），各项含义见下面的规则。
- **refine**（`refine_only` / `refine`）：返回的 `refined` 就是规范化后的口语形式（如 十二到二十条、斜杠、二零二六年…），
  用户可以看、可以改；改好的文本再发去合成时规则是幂等的（`normalize(normalize(x)) == normalize(x)`），不会再变。
  `refine_method: llm` 时 LLM 拿到的是规范化后的文本，只调停顿；读音提示和 `[breath]` 一样必须原样保留，否则这一块回退 rules。

读音提示（可见、可编辑）：`字{拼音}` 或 `英文词{读法}`，如 `为{wèi}了`、`行{háng}业`、`Qwen{kwen}`、`zh{Z H}`。
合成前把提示换成模型读得最准的写法（单音字同音字，如 为{wèi} → 位；或 `RESPELL` 里的拼写），提示本身永远不会被读出来；
表里没有的拼音（如 děi、liǎo）只去掉提示、保留原字。原文没有提示时，规则按词典自动加（多音字按上下文词表，英文按发音词典）。
用户自己写的提示优先。

规则（每条都有测试，`tests/test_tts_textnorm.py`）：
- Markdown：去掉标题、加粗/斜体、行内代码反引号、代码块围栏（内容保留）、列表符号、引用、表格竖线（变成，）、脚注、emoji；
  `[文字](链接)` 读文字（没有文字时读链接）。snake_case 里的下划线不当斜体。
- 网址 / 邮箱 / 路径 / 文件名：全部读出，不丢内容：`/` 斜杠、`.` 点、`_` 下划线、`-` 杠、`@` 艾特、`~` 波浪号、`?` 问号、
  `=` 等于…；网址不读 `https://`；路径里的日期按日期读（`_2026-11-29` → 下划线二零二六年十一月二十九日）；扩展名常见缩写逐字母
  （`.txt` → 点 T X T，`.json` → 点 json）。`normalize.urls: "domain"` 只读「链接 + 域名」，`normalize.paths: "last"` 只读最后一段，
  `"generic"` 读「一个路径」。
- 数字：基数（12 → 十二）、小数（0.801 → 零点八零一）、量词前的 2 → 两（2 个 → 两个，2 月 → 二月）、数字和中文之间的半角空格去掉
  （共 8 个 → 共八个）、9 位以上或 0 开头的数字串逐位读；年份逐位读；`11 月 26 日` → 十一月二十六日；`2026-12-02` → 日期。
- 范围读「到」：`-`、`–`、`—`、`~`、`～` 夹在两个数字之间（可带 % 或单位）：12–20 条 → 十二到二十条，3-5 秒 → 三到五秒，
  10%–20% → 百分之十到百分之二十，1.5–2 GB → 一点五到二G。不算范围：负号（-5℃ → 零下五度，温度-3 → 温度负三）、日期、
  电话/编号（138-0013-8000 逐位读、分组停顿）、版本（v1.2-3 → V一点二杠三）、型号（Qwen3-TTS）、连字符单词（open-source）。
- 时间：`13:05` → 十三点零五分；带小数秒（`02:02.05`）或前面有时间戳/视频/原声/时长等词、后面跟「处」的是媒体时间
  → 二分零二秒零五；`02:02.05–02:13.45` → 二分零二秒零五到二分十三秒四五。
- 单位与符号：% → 百分之，GB → G，MB → 兆，ms → 毫秒，tok/s → token每秒，kW → 千瓦，`X/秒` → 每秒，1/2 → 二分之一，
  / → 斜杠，& → 和，= → 等于，± → 正负，≈ → 约等于，-> → 到，C++ → C加加。版本 `v1.2.3` → V一点二点三，`3.12` → 三点一二。
- 网络用语 `70w`、`3k`：读数字 + 字母（七十W、三K），**不**换成 万/千（用户 2026-12-02：要保留「七十达不溜」的说法）；
  想读成 七十万 可以在 refine 结果里自己改。`kW`、`kWh` 这类真单位照单位读。
- 英文：驼峰/组合词拆成单词和缩写（IndexTTS → Index TTS，ChatGPT → Chat GPT）；字母后的数字 ≤3 位按数读（H100 → H一百），
  RTX 4090 → 四零九零；参数量 1.7B → 一点七B；1–3 个字母的非常用词（zh、en、txt）逐字母读，常用词和网络用语照写按词读
  （ok、mac、git；2026-12-02 起还有 cos、cry、bro、cue、dot、dim、con、ski、evo、num、rua、chu、aki；aa、de、si、mi 等仍逐字母）；全大写缩写照写（模型本来就逐字母读
  GPU、API、MLX），**有重复字母的**（LLM、SSD、TTS）加逐字母提示（`SSD{S S D}`；实测模型把 LLM 读成「L M」）。
  发音词典 `LEXICON` → 提示 → `RESPELL`（模型实际拿到的写法），都来自测量（载体句 × 3 个 seed，两个 ASR）：
  LoRA → `lora`（小写才读对），Qwen → `kwen` → 困（拉丁拼法在「Qwen3-TTS」里全读错；困 / 昆 / 群 试听后由用户选定 困，2026-12-02），
  CUDA → `kuda` → 酷达。配置 `normalize.extra_lexicon` / `normalize.respell` 可加。
- 多音字：默认只加实测需要的提示：「为」在 为了/为什么/因为/为你 等词里 → wèi（合成时换成同音字
  位）；「耶」默认原样（椰 / 爷 / 原字试听后用户选原字，2026-12-02），句末/单独的「耶」→ yē 只在 `"all"` 里。
  其余多音字微调后的音色本来就读得对（35 句 × 3 seed，对齐 + 同音字模板判定：可判定的 54 次里错 2 次），
  而同音字替换在不需要时反而出错（重新 → 虫新、重试 → 虫试，9 次里坏 3 次；多音字句 CER 0.8 % → 1.9 %），所以完整词表
  `POLYPHONES`（以为/成为 → wéi，银行/行业/第三行 → háng，成长 → zhǎng，重新 → chóng，处理 → chǔ，调整 → tiáo / 调用 → diào，
  下载 → zài，召回率 → lǜ 等，只收只有一种读法的词）要 `normalize.polyphones: "all"` 才用；`false` 全关。
- `[breath]` 等行内标签不受影响。合成时先做 `text_map`（把名字统一成检查点学过的写法），再做 TN，所以 TN 不会在映射之前改写名字。
- 调试：环境变量 `TTS_DEBUG_INPUT_LOG=<文件>`（默认不设）。设了以后**只有这个文件存在时**才追加 `{t, input, model_input}`
  JSON 行（`touch` 开始、删掉停止，不用重载）。文字只留在本机，用完删掉。

注意：Open WebUI（0.13.5）朗读在发请求之前自己处理文本：按 `.!?` + 空格或换行切句（中文句号不切），短句并到下一句；
删掉代码块、链接只留文字，并且把成对的 `_`/`*` 之间当斜体删掉标记（`示例_TTS克隆对比_2026` → `示例TTS克隆对比2026`）。
这些发生在客户端，服务端补不回来。

对应的 llama-swap 条目和配置文件属于私有部署，不进仓库：私有片段命名为 `conf.d/<名字>.private.yaml`（`*.private.*` 在 .gitignore 里），
llama-swap 照常加载。测试：`tests/test_tts_server.py`。

## 输出格式（所有 TTS 入口，2026-11-29 起）

原则（用户 2026-11-29）：默认就是模型的原始输出，不做量化、截幅或重采样；有损格式只作可选项。每个模型输出单声道 float32 样本，
采样率由模型固定（`qwen3-tts*` 24 kHz、`fish-drama-3` 44.1 kHz），不是参数，响应头
`X-Sample-Rate`、`X-Channels`、`X-Sample-Format` 写明实际发送的内容。

| `response_format` | 内容 | 是否无损 |
| --- | --- | --- |
| `wav`（**默认**） | 32 位浮点 WAV（IEEE float，带 fact 块；流式发送，长度字段为 0xFFFFFFFF，同 OpenAI） | 无损：解码后与模型输出逐位相同 |
| `flac` | 24 位整数 FLAC（FLAC 没有浮点：先截到 [-1, 1] 再取 24 位） | 量化误差 ≤ 1.2e-7 |
| `pcm` | 原生采样率的 s16le 裸流，`Content-Type: audio/pcm;rate=<N>;channels=1` | 16 位量化。OpenAI 规定 pcm 是 24 kHz：这里**不重采样**，Drama 3 是 44.1 kHz（以前重采样到 24 kHz），按响应头读 |
| `mp3`／`aac`／`opus` | 有损；`bitrate`（kbit/s）可选，默认取编码器在该采样率下的最高值 | 有损 |

各编码器的真实上限（超过就 400，不再悄悄被编码器压低）：mp3 在 32–48 kHz 为 320、16–24 kHz（MPEG-2）为 160；
ffmpeg aac 每声道每帧最多 6144 bit，即 24 kHz 144、22.05 kHz 132、44.1 kHz 264；opus 256（输出重采样到 48 kHz，opus 只有这个全频带采样率）。

**默认值变更（2026-11-29）**：以前默认 mp3 128 kbit/s，wav／flac／pcm 都是截幅后的 16 位，pcm 还被重采样到 24 kHz，
opus 64k、aac 128k。依赖旧默认的客户端：OpenClaw 显式要 `mp3`（不受影响，码率变为该采样率的最高值）；Open WebUI 朗读收到非 mp3
时自己转码成 mp3（实测见 reports/media-output-formats.md）；MCP `speak` 默认取 wav（见 clients.md）。
`bin/regress` 的 TTS 用例本来就请求 `wav`，所以输出从 16 位变成 32 位浮点，金标准按新格式重新录制；重新录制前核对过新的浮点样本
按旧方式量化成 16 位后与旧金标准逐字节相同（同一模型输出）。

## 准备步骤

```sh
M="$HOME/models/qwen3-tts"      # 换成实际的模型目录
hf download Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --local-dir "$M/1.7B-CustomVoice"
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base        --local-dir "$M/1.7B-Base"
hf download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign --local-dir "$M/1.7B-VoiceDesign"
# 可选：三个变体的语音编解码器（speech_tokenizer/model.safetensors，0.68 GB）相同，比对后可以硬链接成一份
cmp "$M/1.7B-Base/speech_tokenizer/model.safetensors" "$M/1.7B-CustomVoice/speech_tokenizer/model.safetensors" && \
  ln -f "$M/1.7B-CustomVoice/speech_tokenizer/model.safetensors" "$M/1.7B-Base/speech_tokenizer/model.safetensors"
# 存成 8 位（服务用的版本）：在仓库根目录运行；speech_tokenizer/ 以硬链接放进 -q8 目录
for v in CustomVoice Base VoiceDesign; do
  .venv/bin/python -I services/tts/save_q8.py "$M/1.7B-$v" "$M/1.7B-$v-q8"
done
```

服务读 `1.7B-<变体>-q8`（`MLX_ZERO_COPY_LOAD=1` 零拷贝映射）：talker、码本预测器、各 embedding 和输出头都是 8 位权重
（W8A16，group 32），激活 BF16，语音解码器保持官方 FP32。和 BF16 比（同一会话独占测量）：实时率低 19–23%，MLX 峰值少 1.5–1.8 GB，
16 句 × 3 变体的 ASR 回写错误都是 0%（与 BF16 相同）。三个 `-q8` 目录合计 7.19 GB（BF16 原版 12.2 GB，只在重新生成时需要，
生成后可以删除）。要改回 BF16，把 `tts.yaml` 里的 `--model` 指回不带 `-q8` 的目录即可。

## 精度：TF32 关闭（2026-11-29）

MLX 在 M5 上默认把 float32 矩阵乘、SDPA、卷积的 GEMM 路径按 TF32（10 位尾数）算（`MLX_ENABLE_TF32`，上游默认 1）。
`qwen3-tts`／`-clone`／`-design`、`fish-drama-3` 的 llama-swap 条目都设 `MLX_ENABLE_TF32=0`，让各自的 FP32 部分
（Qwen3-TTS 语音解码器、说话人编码器、参考 mel；Drama 3 的 DAC 参考编码）真正按 FP32 计算（已下线的 `indextts-2.5` 也设了，见下文）；
实测不变慢。另外 mlx-audio fork 把 Qwen3-TTS talker 的 M-RoPE 角度从“K=1 矩阵乘”改成逐元素乘（TF32 开着也精确，关着与旧写法逐位相同）。
依据：`reports/tf32-audit.md`。图片入口未改，嵌入入口 `embeddinggemma-2` 按用户选择保持 `=1`。

## 克隆参考编码（2026-11-30）

`qwen3-tts-clone` 把参考音频编码成 12.5 Hz 的码（Mimi 结构的语音编码器）。mlx-audio fork `5dd047a7` 做了两处修改：
- 编码器 Transformer 改用精确（erf）GELU，与官方 `hidden_act="gelu"` 一致。之前用的是近似 GELU，码与官方 qwen-tts（CPU FP32）
  有 0.5–1.6% 的帧不同（所有参考长度）；修后 ≤60 s 英文 100%、中文 98.4–100%（个别帧的残差码本近似相等时翻转），120–600 s 99.9%。
- 长于 10 s 的参考按 10 s 分块编码（SEANet 带 8 帧左上下文，Transformer 带此前全部帧的 KV 缓存），结果与整段一次编码相同，
  内存不再随长度增长：编码峰值 60 s 从 3.44 GB 降到 1.11 GB，600 s 为 1.94 GB。

注意力保持**全因果**，不加配置里的 `sliding_window=250`（10 s）：官方 qwen-tts 固定 transformers 4.57.3，它的 eager / sdpa Mimi 注意力
不使用 `sliding_window`，所以官方 >10 s 参考的码就是全因果算出来的（上游 QwenLM/Qwen3-TTS#360 升级 transformers 5 时也为此保留全注意力）。

参考长度上限从 60 s 放到 600 s，只保留真实约束：600 s 参考首字节 2.5 s、锁定内存增量 +4594 MiB（低于 capacity 7000），读回 WER 0%；
1200 s 参考时模型失控（4 s 的句子生成了 33.8 s 音频，读回全错），而且 talker 上下文只有 32768 位置（每秒参考 12.5 个码加转写文本）。

## Fish Audio Drama 3（`fish-drama-3`，2026-11-23）

同一个 `services/tts/server.py`，模型目录的 `config.json` 是 `fish_drama3` 时走 mlx-audio 的 `fish_drama3`。路由模板：`platform/llama-swap/conf.d/tts-drama.yaml`。
35B MoE（3B 激活），表现力强：语气提示直接写在文本里（`[whispers]`、`[laughs]`），`<|speaker:N|>` 切换说话人；长文本整段交给模型，
模型自己分块并保持同一音色。权重 39 GiB，放不进聊天模型旁边，所以是**独占入口**（加载时卸下其他模型）。许可：Fish Audio Community / Research License（非商用）。

- `voice`：`--voices` 里的内置提示音（JSON `{名字: {wav, text}}`，例如 `zh`、`en`）；OpenAI 音色名或不填 = 模型自选音色（随 seed 变）；
  也可以发 `ref_audio` + `ref_text`（必须）克隆，可多段（数组）。限制只留真实约束（2026-11-29）：每段 ≥ 1 s，合计 ≤ 60 min，
  单段长度和段数不另设上限（编解码器把长于 40 s 的参考按 20 s 分块流式编码，任意长度内存增量约 2.2 GB；60 min 的上限来自首段时间：
  60 min 参考首段约 133 s，90 min 约 263 s，会超过 SWAG 的 240 s 读超时）。依据见 `services/tts/server.py` 的 `DRAMA_REF_*` 注释。
  `instructions` 不支持（400）。
- 输出 44.1 kHz 单声道 float32（格式见上文“输出格式”；`pcm` 也是 44.1 kHz，不再重采样到 24 kHz）。
- 速度（M5 Ultra）：约 2.6 倍实时，首段音频约 0.17 s；锁定内存约 +41 GB。
- 正确性：官方参照实现只能在 CUDA 上运行，这里用 ASR 回写（16 句错误 0%）验证，没有逐样本对官方的误差。

```sh
hf download mlx-community/fish-audio-drama-3-8bit --revision fedc7cc9 --local-dir "$HOME/models/fish-audio-drama-3-8bit"   # 39 GiB
# 内置提示音（可选）：services/tts/voices/voices.json 写 {"zh": {"wav": "zh.wav", "text": "<转写>"}, ...}，wav 放同目录
```

## IndexTTS 2.5（2026-11-30 下线）

`indextts-2.5` 已下线（用户 2026-11-30：“indextts-2.5 下线归档吧”）。原因：一是数据集 TTS 评测里音质很差（主观听感差，
ASR 回写与说话人相似度都明显低于 Qwen3-TTS）；二是长段嗡鸣：一段输出超过约 9 s 时（服务按 `--max-chars 100` 切段，
较长的一段整段交给 Swift worker），这一段整个变成约 −16 dB 的嗡鸣，ASR 回写为空。这个问题不修。
复现文本与输出在数据集评测记录里（Mac mini 上私有数据集仓库的 `runs/tts-eval/`：`CHECKPOINT.md`“23:30 indextts dropped”，
`texts.jsonl` 的 `a02`、`o18`–`o20`，`summary-interim-20261130-2305.md` 中 CER 100% 的各条）。

- llama-swap 条目已移除；条目连同代码移到 `standby/tts/indextts/`（`server.py`、Swift worker 源码、`llama-swap.yaml` = 原
  `conf.d/indextts.yaml`，已改成 standby 路径并加了 `archive-restore` 包装）。共用的 HTTP 传输仍在 `services/tts/server.py`。
- 权重归档到 Mac mini SSD，SHA-256 两端逐文件一致后删本机：`model-archive/indextts-2.5-mlx`（线上用的 FP16 MLX，4.48 GB）、
  `indextts-2.5-reference`（官方原版权重 + w2v-BERT，7.08 GB）、`indextts-2.5-gguf`（audio.cpp 对照用 GGUF，3.50 GB）；
  清单 `~/models/<名字>.archive`（mini 上同名 `.archive` 与 `.sha256` 各一份）。
- Swift 构建产物仍在 `.local/build/indextts-2.5/`（858 MB，不进库）；`tools/native.py indextts` 只在点名时构建（不在 `all` 里）。

恢复：

```sh
cp standby/tts/indextts/llama-swap.yaml platform/llama-swap/conf.d/indextts.yaml
bin/model-archive restore indextts-2.5-mlx          # 或不手动拷：第一次请求由 archive-restore 拷回（拷完后须剩 > 100 GiB）
.venv/bin/python tools/native.py indextts           # 只在 .local/build/indextts-2.5 不在时
bin/gpu-lock acquire NAME all && bin/lsw-apply NAME; bin/gpu-lock release NAME
```

models.required.json、`README.md`、`docs/models.md` 也要加回对应行（见 git 历史，提交 9108680）。

### 下线前的说明

`indextts-2.5` 使用 Swift MLX 运行 [IndexTeam IndexTTS 2.5 的 FP16 转换权重](https://huggingface.co/mlx-community/IndexTTS-2.5-fp16)，以 `POST /v1/audio/speech` 提供参考音频克隆。语言可设为 `zh`、`en`、`ja`、`es`、`ar` 或 `auto`。模型原生输出 22,050 Hz 单声道 float32，格式同上文“输出格式”（默认 32 位浮点 WAV；PCM、FLAC、MP3、AAC、Opus 与 SSE 可选）。

上传 1–15 秒参考音频，`ref_audio` 接受 Base64 或音频 data URL。可选的 `emotion` 接受情绪名称或八个权重，顺序为 happy、angry、sad、afraid、disgusted、melancholic、surprised、calm。权重总和最多 1，`emo_alpha` 控制强度，默认 0.6。选择 `speed` 或 `duration_factor` 之一，取值范围 0.5–2.0。发音标注写在原文中，如 `银<行|HANG2>`。可用 `seed` 固定随机种子。

```python
import base64
import os
from pathlib import Path

import requests

reference = base64.b64encode(Path("reference.wav").read_bytes()).decode()
response = requests.post(
    "http://127.0.0.1:8080/v1/audio/speech",
    headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
    json={
        "model": "indextts-2.5",
        "input": "明天上午九点在图书馆见面。",
        "ref_audio": reference,
        "language": "zh",
        "emotion": "calm",
        "response_format": "wav",
    },
    timeout=120,
)
response.raise_for_status()
Path("speech.wav").write_bytes(response.content)
```

```sh
hf download mlx-community/IndexTTS-2.5-fp16 --revision 65644cd70da15309ffeb74aa03f3686bb04e3eb1 --local-dir "${LLM_MODELS:-$HOME/models}/indextts-2.5-mlx"
.venv/bin/python tools/native.py indextts
```

模型许可为 bilibili Model Use License Agreement。Swift 构建产物与 Metal 资源包保存在 `.local/build/indextts-2.5/out/Products/Release/`。引擎使用 `native.lock.json` 与 `services/tts/indextts/Package.resolved` 的固定版本。llama-swap 在第一个请求时启动 worker，空闲 1800 秒后卸载。

## CosyVoice3（2026-11-18 下线）

`cosyvoice3`（Fun-CosyVoice3-0.5B）已下线：Qwen3-TTS 已经覆盖需要的方言，CosyVoice3 依赖停更的第三方 mlx-audio-plus，
还要单独的 Python 环境。方言请用：

- `qwen3-tts` 的预设音色 `eric`（四川话）、`dylan`（北京话）；
- `qwen3-tts-design`，在 `instructions` 里描述口音（例如粤语）。

`services/tts/server.py` 里的 CosyVoice3 分支（`--voices`、`--s3tokenizer`）保留，以后要恢复时重新下载权重：

```sh
hf download mlx-community/Fun-CosyVoice3-0.5B-2512-fp16 --local-dir "$HOME/models/cosyvoice3/mlx-fp16"
hf download mlx-community/S3TokenizerV3 --local-dir "$HOME/models/cosyvoice3/s3tokenizer-v3"
```

它需要 mlx-audio-plus（上游 4c9ec6a）和 transformers < 5，与统一环境不兼容；测量数据见[性能报告](performance.md#语音合成cosyvoice3已下线)。

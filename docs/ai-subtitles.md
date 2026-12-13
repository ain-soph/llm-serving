# AI 字幕（haas 日语 ASR + 中文翻译，kikoeru worker）

默认流程（`mode=primary`，2026-12-01 起）：haas-ja-v1.0 转写 → 每个 cue 就是一行（只做格式转换，删掉没有文字的 cue，给零长 cue 一个短时长）
→ LLM 按用户的翻译提示词逐行翻译（提示词本身要求顺手修正不合理的识别）→ 写 SRT / LRC。

翻译模型：2026-12-10 起按需处理改用 AtomicChat Qwen4（`qwen4-35b-a3b-uncensored`，53,500 MB），入口是 dlsite 库里的
`dlsite-ai-subtitles` skill（`scripts/models.py` 的 `TRANSLATION_MODEL`），复用本页的代码和私有配置。下面的常驻 worker
和 `batch.py` 的代码默认仍是 `qwen3.8-flash-next-uncensored`：它的权重已归档（首次请求从 Mac mini 拷回），
AGENTS.md 也规定未经用户明确要求不加载 Flash-Next，所以改用 AtomicChat 时要在私有配置里设 `llm_model`（批量传 `--model`）。

## 为什么默认不做三模型合并
`mode=merge` 仍然保留：haas 为主稿，whisper-large-v3、qwen3-asr-1.7b 作参考，LLM 逐段校对后再翻译。
在 11 条有台本的评测轨上（ja-asr-1129 的打分规则，去拟声的 content CER，6 条有台本轨合计）：

| 方案 | content CER | S/I/D | strict | kana |
|---|---:|---|---:|---:|
| haas 单独（现默认） | 21.45 | 6.4/2.1/12.9 | 50.55 | 13.47 |
| whisper（过滤循环/幻觉后） | 28.27 | 10.3/3.3/14.6 | 59.35 | 19.60 |
| qwen3-asr | 32.83 | 12.9/4.3/15.7 | 59.13 | 23.88 |
| 合并（三份 + LLM 校对，补漏句） | 20.89 | 6.0/2.2/12.8 | 50.27 | 12.63 |
| 合并（不补漏句） | 21.10 | 5.9/2.1/13.1 | 50.39 | 12.96 |

合并只好 0.56 个百分点，主要是改了少量同音错字；删除率（漏句）几乎没降。代价是每条音轨多跑两个 ASR 模型和一轮 LLM，
所以默认关掉（用户决定）。合并数字是对模型回答做“剥掉回显时间前缀”后的重算，不是一次完整重跑。

## 代码 `services/subtitles/`
- `aisub/textproc.py`：SRT / LRC 读写与校验（`[mm:ss.xx]`，百分之一秒，分钟不折成小时）、`clean_cues`（haas 行清理）、
  合并模式用的 Whisper 循环/幻觉过滤和三份 ASR 的时间对齐。
- `aisub/translate.py`：中文翻译。提示词运行时读取（不进仓库），后面追加“编号进、编号出、时间轴由程序负责”的调用说明；
  分块（60 行，前 4 行后 2 行上下文），校验编号一一对应、无多余、无空句，失败重试（温度 0.3→0.7）再对半拆分，仍失败的行写“【翻译失败】+日语”。
- `aisub/merge.py`：合并模式的 LLM 校对（可选）。
- `aisub/pipeline.py`：一条音轨 → `<out_root>/final/<相对 dlsite 根的路径去扩展名>` 下的
  - `.ja.srt`、`.zh.srt`：存档（带结束时间，通用）；
  - `.ja.json`：haas 原文（每行起止时间和文本）及处理信息；
  - `.zh.lrc`：交给 kikoeru 的格式，由同一批行生成；**最后写，作为完成标记**。
  原始 ASR → `<out_root>/<模型>/<同一路径>.srt`。所有文件先写临时名再 rename。
  路径一律写成 NFD：音频库在 Mac mini 的 HFS+ 盘上（文件名按 NFD 存），Studio 上的 SMB 挂载只认这种写法（NFC 写法打不开），
  批量（路径来自 mini）和 worker（路径来自 kikoeru）也因此指向同一个文件。
- `aisub/asr.py`：`/v1/audio/transcriptions` 客户端（16 kHz 单声道 FLAC，language=ja，srt）。
- `aisub/llm.py`：OpenAI 兼容客户端 + 编号行协议。`Unavailable`：llama-swap 暂停（503 “all inference is paused”）或连不上时抛出，
  调用方不降级（不会因为网关暂停交出未翻译的字幕），任务稍后重做。
- `aisub/kikoeru.py`：kikoeru-express 0.6.x AI 歌词任务 API（`/api/lyric/translate/...`，JWT 登录 `POST /api/auth/me`）。
- `worker.py`：常驻 worker；`batch.py`：已有 haas SRT 的批量翻译（可续跑）；`import_kikoeru.py`：把批量结果登记成 kikoeru 任务
  （worker 看到已有 `.zh.lrc` 就直接交，不调模型）。

## 为什么 kikoeru 拿 LRC，以及 “…” 行
kikoeru 0.6.21 的 AI 字幕固定存成 `lyrics/<任务 id>.lrc`，`/api/media/fetch-lrc/:id/:hash/1` 只用 `parseLrc` 解析，所以 AI 通道只能交 LRC。
LRC 没有结束时间，而 `parseLrc` 会删掉空文本行：上一句会一直显示到下一句出现，长段喘息、静音时旧台词挂在屏幕上。
因此在一行的结束时间到下一行开始之间的空隙 ≥ 2 s 时（以及最后一行之后），在结束时间处插一行 `[mm:ss.xx]…`，
与 kikoeru 对 SRT 空隙显示 “...” 的效果一致。时间格式 `[mm:ss.xx]`（kikoeru 把小数部分当百分之一秒），超过 60 分钟时写成 `[75:02.33]`。

## 配置（私有，不进仓库）
`.local/ai-subtitles.json`（或 `$AISUB_CONFIG`）：

| 键 | 含义 |
|---|---|
| `kikoeru_url` | kikoeru 的地址（经反向代理） |
| `credentials_cmd` | 输出 `KIKOERU_USER=` / `KIKOERU_PASS=` 两行的命令（argv 列表）；登录失败时会重新读；凭据和 JWT 不写日志 |
| `prompt_cmd` | 输出翻译提示词的命令；每个任务读一次，读不到时用上次的缓存 |
| `out_root` | 输出根目录（final/ 与 <模型>/） |
| `dlsite_root` | 音频库根目录（用来把 kikoeru 的作品 + audio_path 换成库内相对路径；按 RJ 号建目录索引） |
| `api_base` / `api_key_file` | 网关（默认 `http://127.0.0.1:8080`、llama-swap `.api_key`） |
| `llm_model` | 代码默认 `qwen3.8-flash-next-uncensored`；现用 `qwen4-35b-a3b-uncensored`（见开头） |
| `mode` | `primary`（默认，只用 haas）/ `merge`（三模型合并） |
| `worker_name`、`poll_s`、`state_dir`（默认 `logs/ai-subtitles/`）、`task_attempts`（3）、`wait_gpu_lock`（true）、`endpoints`（测试用：模型 → 直连地址） | |

## worker 的行为
- 空闲时每 `poll_s` 秒 `acquire` 一次。领到任务后：查任务 → 找到库内路径 → 已有合格 `.zh.lrc` 就直接 `finish`；否则下载音频、
  haas 转写（已有原始 SRT 就复用）、翻译、写文件、`finish` 交中文 LRC。进度写进 kikoeru 的 `worker_status`。
- 网关不可用：只有 gpu-lock 把 llama-swap 暂停时（有持锁者且 `.locks/ballast/mode` = `paused`：独占份额，或腾不出地方时的回退；
  与 `bin/health-check` 同一判断）worker 才不接需要模型的新任务（已有 `.zh.lrc` 的照交）。2026-12-02 起共享份额不再暂停 llama-swap，
  只放占位模型：放不下翻译模型时请求在 llama-swap 里排队，worker 照常接任务、等模型。任务做到一半遇到暂停或断连，任务 `redo`
  回“待处理”，5 分钟内不再接任务。不交降级结果。
- 失败（音频解码不了、输出校验不过等）：整任务最多试 3 次（间隔 30/60 s），仍失败就 `finish(success=false)`，kikoeru 显示失败，可在网页上“重试”。
- 停止（SIGTERM / `launchctl bootout`）：正在做的任务立即 `redo` 回到“待处理”。崩溃时 `state.json` 保留，下次启动接着做这个任务；
  启动时还会把本 worker 名下、`state.json` 没记的“转写中”任务放回待处理。`redo` / `finish` 时 kikoeru 连不上，就在循环里重试。
  所以 kikoeru 的任务不会一直卡在“转写中”。
- kikoeru 在内网（经 SWAG 反代到 mini）。macOS 的“本地网络”隐私限制会让没有授权的 Homebrew Python 连不上局域网地址
  （EHOSTUNREACH）。从终端启动时 `/usr/bin/curl` 不受限：客户端遇到这个错误就改用 curl 发请求（JWT 和登录请求体经 0600 临时文件传给 curl，不进命令行）。
  **LaunchAgent 下不行**：这时整个任务（包括它启动的 ssh、curl）都算在 Python 名下，连 mini 也是 “No route to host”，worker 读不到凭据、连不上 kikoeru，
  只在日志里每轮报错（不影响别的服务）。需要在“系统设置 → 隐私与安全性 → 本地网络”里允许 Python（Homebrew 的 python3.15，列表里显示为 Python），
  或在 macOS 弹出的询问里点“允许”；之后 worker 自动恢复（KeepAlive，不用重装）。
  kikoeru 给出的 audio_path 是相对它登记的作品目录的，有时是 `../../../<社团>/new/<作品>/x.flac`，worker 按磁盘上的实际路径换算。
- 日志 `logs/ai-subtitles/worker.log`；LLM 回复缓存 `logs/ai-subtitles/llm_cache.jsonl`（崩溃续做时已完成的块不再计算）。

## 安装 / 停止 / 回滚（Mac Studio，LaunchAgent `com.local.kikoeru-subs`）
```sh
cd ~/llm-serving
mkdir -p logs/ai-subtitles
sed "s|@SERVING_ROOT@|$HOME/llm-serving|g" platform/launchd/com.local.kikoeru-subs.plist.in > ~/Library/LaunchAgents/com.local.kikoeru-subs.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.local.kikoeru-subs.plist      # 启动（开机自动）
launchctl kickstart -k gui/$(id -u)/com.local.kikoeru-subs                                  # 重启
launchctl bootout gui/$(id -u)/com.local.kikoeru-subs                                       # 停止（进行中的任务回到待处理）
```
回滚：`bootout` 后删 `~/Library/LaunchAgents/com.local.kikoeru-subs.plist`；如果 `logs/ai-subtitles/state.json` 还在，
跑一次 `.venv/bin/python services/subtitles/worker.py --abandon` 把那个任务放回待处理。kikoeru 里已交的字幕在网页上删任务即可；
输出目录里的文件可以留着（不影响 kikoeru）。不改 kikoeru、反向代理和容器配置。

## 批量
```sh
python3 build_list.py            # ASR 清单 → list.tsv（key、秒数、haas SRT、-、-、输出路径；一条音轨可对应多个输出）
gpu-lock run NAME 70000 --lease-min 60 --slices N -- <起私有 Strata 服务器，跑 batch.py，停服务器>
services/subtitles/batch.py --list list.tsv --out-root R --prompt-file P --url <服务器> --results results.tsv --cache cache.jsonl
```
batch.py 在 `GPU_LOCK_DEADLINE_EPOCH_S - 300` 后不接新音轨，已完成的跳过，可随时续跑；某条报错两次后不再自动重试（results 里是 `error`）。
之后 `import_kikoeru.py --stems list.tsv --dry-run`，再去掉 `--dry-run` 正式登记，worker 逐条交上已有的 `.zh.lrc`。

## 资源
每个新任务：haas-ja-v1.0（约 5000 MB）+ 翻译模型，经 llama-swap 按容量换入换出。AtomicChat Qwen4 预约 53,500 MB，
与常驻的标准 Qwen4（51,000 MB）互斥，加载时会把它换下（下一次聊天再换回）；代码默认的 Flash-Next uncensored 预约 69,500 MB。
批量（agent 跑）用自己的直连服务器和 gpu-lock 分片。

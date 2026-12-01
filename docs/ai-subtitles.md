# AI 字幕（日语多 ASR 合并 + 中文翻译，kikoeru worker）

代码 `services/subtitles/`：
- `aisub/textproc.py`：SRT/LRC 读写与校验（`[mm:ss.xx]`，百分之一秒，分钟不折成小时）、Whisper 循环/幻觉过滤、按时间把三份 ASR 对齐成“行”。
- `aisub/merge.py`：LLM 逐段校对主稿（haas-ja-v1.0）——带编号的行进、编号对应的文本出，时间轴由代码决定。
- `aisub/translate.py`：中文翻译。提示词运行时读取（不进仓库），后面追加“编号进、编号出”的程序调用说明；分块（默认 60 行，前 4 行后 2 行上下文），句数/编号/空句校验，失败重试、对半拆分，仍失败的行标“【翻译失败】”。
- `aisub/pipeline.py`：一条音轨 → `<out_root>/final/<相对 dlsite 根的路径去扩展名>.{ja.lrc,zh.lrc,ja.json}`（先写临时文件再 rename；`.zh.lrc` 最后写，作为完成标记），原始 ASR → `<out_root>/<模型>/<同一路径>.srt`。
- `aisub/asr.py`：`/v1/audio/transcriptions` 客户端（16 kHz 单声道 FLAC；qwen3-asr token 预算耗尽时客户端按安静点切块）。
- `aisub/kikoeru.py`：kikoeru-express 0.6.x AI 歌词任务 API（`/api/lyric/translate/...`，JWT 登录 `POST /api/auth/me`）。
- `worker.py`：常驻 worker；`batch.py`：已有三份 SRT 的批量合并 + 翻译；`import_kikoeru.py`：把已完成的字幕登记成 kikoeru 任务（worker 发现已有 `.zh.lrc` 就直接交，不调模型）。

## 配置（私有，不进仓库）
`.local/ai-subtitles.json`（或 `$AISUB_CONFIG`）：

| 键 | 含义 |
|---|---|
| `kikoeru_url` | kikoeru 的地址（经反向代理） |
| `credentials_cmd` | 输出 `KIKOERU_USER=` / `KIKOERU_PASS=` 两行的命令（argv 列表）；登录失败时会重新读 |
| `prompt_cmd` | 输出翻译提示词的命令；每个任务读一次，读不到时用上次的缓存 |
| `out_root` | 输出根目录（final/ 与 <模型>/） |
| `dlsite_root` | 音频库根目录（用来把 kikoeru 的作品 + audio_path 换成库内相对路径；按 RJ 号建目录索引） |
| `api_base` / `api_key_file` | 网关（默认 `http://127.0.0.1:8080`、llama-swap `.api_key`） |
| `llm_model` | 默认 `qwen3.8-flash-next-uncensored` |
| `worker_name`、`poll_s`、`mode`（`merge` / `primary`）、`state_dir`（默认 `logs/ai-subtitles/`）、`endpoints`（测试用：模型 → 直连地址） |

## worker 的行为
- 空闲时每 `poll_s` 秒 `acquire` 一次；领到任务后：查任务 → 找到库内路径 → 已有合格 `.zh.lrc` 就直接 `finish`；否则下载音频、三个 ASR（已有的原始 SRT 复用）、合并、翻译、写文件、`finish` 交中文 LRC。进度写进 kikoeru 的 `worker_status`。
- 失败：整任务最多试 3 次（间隔 30/60/90 s；ASR、LLM 各自还有退避重试，网关暂停或换模型时会等），仍失败就 `finish(success=false)`，kikoeru 显示失败，可在网页上“重试”。
- 停止（SIGTERM / `launchctl bootout`）：正在做的任务立即 `redo` 回到“待处理”，不会卡在“转写中”。崩溃时 `state.json` 保留，下次启动接着做这个任务。
- 日志 `logs/ai-subtitles/worker.log`；LLM 回复缓存 `logs/ai-subtitles/llm_cache.jsonl`（同一请求不重复计算）。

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
跑一次 `.venv/bin/python services/subtitles/worker.py --abandon` 把那个任务放回待处理。kikoeru 里已交的字幕在网页上删任务即可（会删对应 lrc）；
输出目录里的文件可以留着（不影响 kikoeru）。不改 kikoeru、反向代理和容器配置。

## 资源
每个新任务：三个 ASR（haas 4000、whisper 6000、qwen3-asr 10000 MB）再加 Flash-Next uncensored（69500 MB），经 llama-swap 按容量换入换出；
加载 uncensored 会把默认的 `qwen3.8-flash-next` 换下（下一次聊天再换回）。批量（agent 跑）用自己的直连服务器和 gpu-lock 分片。

# local-worker：本地打杂 worker（任意 llama-swap 模型）

用本机 llama-swap 上的一个对话模型驱动无头编码 agent，harness 可选 **Claude Code CLI** 或 **Codex CLI**（两者平等可选，
共用同一套加锁、沙箱、超时、日志逻辑）。**默认模型是常驻的 `qwen4-35b-a3b`**（Qwen4-35B-A3B，Strata，见
`platform/llama-swap/conf.d/qwen4.yaml`）；`--model` 可换成 llama-swap 能服务的任意模型（2026-12-13 起；之前绑死
Qwen 3.8 Flash-Next，用户已不再用它）。定位（用户 2026-12-13）：**L1 打杂的首选**，只做**清单式机械活**，用不了时
改用 Claude Sonnet（`claude-sonnet-5-5`）；结果必须由 Claude（Opus）/调度者自己核对。经 llm-collab 时是 provider `local`
（见下文“经 llm-collab 使用”），也可由编排者用 Bash 直接调用。

代码在公开仓库 [ain-soph/llm-serving](https://github.com/ain-soph/llm-serving) 的 `platform/agent-bridge/local-worker/`，
部署时就在 `~/llm-serving/platform/agent-bridge/local-worker`（见 `docs/multi-agent.md`）。
依赖本机部署：`~/llm-serving/bin/gpu-lock`、`bin/lsw-inflight`、`platform/llama-swap/`（配置、`env.sh`、`.api_key`）、
`.venv`（读配置用的 PyYAML）。

## 用法

```sh
W=~/llm-serving/platform/agent-bridge/local-worker/run

# 默认：qwen4-35b-a3b、claude harness、60 分钟硬超时；拿不到 GPU 份额就立即退出（exit 75）
$W --cwd ~/some/scratch/repo -- "把 foo/*.py 里的 print 改成 logging，并运行 pytest 修到通过"

# Codex harness、等待 GPU、30 分钟、任务写在文件里
$W --harness codex --wait --timeout 30m --cwd /path/to/repo --task-file task.md

# 换模型：任何 llama-swap 模型 ID（未加载的按需加载，结束时卸下，常驻模型随后自动回来）
$W --model qwen4-35b-a3b-uncensored --cwd /path/to/dir -- "..."
```

参数：`--model ID`（默认 `qwen4-35b-a3b`）、`--harness claude|codex`（默认 claude）、`--cwd DIR`（必填，worker 只能写
这里）、`--timeout 90s|45m|1h`（30 s–60 min，默认 60m，到点杀掉整个进程组）、`--wait`（等 GPU，否则忙就退出）、
`--max-turns N`（仅 claude，默认 100）、`--label TEXT`（日志目录名后缀）、`--task-file FILE` 或 `-- "任务"`。
`--read-only`（沙箱不许写 `--cwd`，也没有 gpu-share 代理，`gpu-share` exit 2）、`--resident-only`（模型不是常驻的就 exit 2 并在 stdout
打印 `{"status":"refused",...}`）、`--exit-with-parent`（调用进程退出时像收到 SIGTERM 一样停下）：这三个给 llm-collab 的 `local` provider 用。
`--under-lock NAME` 仅供已经独自持有份额的脚本使用（如 `accept/run_acceptance.sh` 的独占份额）。
`--variant normal|uncensored` 已删除（2026-12-13，用了会 exit 2 并提示改用 `--model`）：它只是两个 Flash-Next ID 的别名。

输出：stdout 只有一个 JSON 摘要：`status`、`exit_code`、`model`、`backend`、`sampling`（采样从哪来）、`gpu_share`
（`kind` = `uses-resident` / `via-swap` / `under-lock` / `offline`，`mb`）、各阶段秒数、`num_turns`、
`tool_calls(_by_name)`、`tool_errors`、`tool_format_errors`、`api`（本次 API 代理记下的模型调用数、错误、被拒的调用、
harness 自己带的采样字段）、`engine`（Strata 模型：本次运行期间引擎日志里每请求的 prefill/decode 汇总）、
`external_network_attempts`、`git` 状态、`final_message`。进度在 stderr。完整记录在
`logs/<时间>-<harness>-<模型>[-label]/`：`events.jsonl`（Claude Code `stream-json` / Codex `exec --json` 原始事件）、
`api-requests.jsonl`、`stderr.log`、`run.log`、`prompt.txt`、`net-attempts.jsonl`、`summary.json`。

编排者在后台命令里调用 `run`（如 Claude Code `run_in_background` Bash；带 `--wait` 时尤其如此），结束回合等退出通知，
不用短间隔轮询（规则见 `platform/agent-bridge/global-CLAUDE.md` 的“等待长任务”）。

退出码：0 harness 正常结束（任务是否真的完成要自己验）；2 参数错（含未知模型 ID、`--resident-only` 遇非常驻模型）；3 模型/环境错误；75 GPU 忙
（未加 `--wait`）、gpu-lock 拒绝，或用户回来要常驻模型、gpu-lock 请本次让出（`status: "yielded"`，稍后重跑）；
124 硬超时；其他 = harness 自身退出码。

## 选模型（`--model`）

- 模型 ID 在开始前按 **llama-swap 的线上配置**（`config.yaml` + `conf.d/*.yaml`，即 `/v1/models` 列出的那些；
  `unlisted` 的占位模型除外）校验，未知 ID 直接 exit 2 并列出可用 ID。`lib/model_info.py` 从配置里读出：
  `capacities.gpu`、是否常驻（`hooks.on_startup.preload`）、后端（cmd 是 Strata `server.py --engine strata` 即
  `strata`）、`checkEndpoint`，以及 Strata 运行配置里的引擎日志、`arch` 和 `--max-context`。
- harness 只说两种协议：Claude Code 要 `/v1/messages`，Codex 要 `/v1/responses`。Strata 服务的对话模型
  （`qwen4-35b-a3b`、`qwen4-35b-a3b-uncensored`、`hy4-flash`、两个 Flash-Next）三种方言都支持；别的后端
  （llama.cpp、MLX 服务）`run` 只提示一句，能不能用取决于它是否实现这两个端点。ASR/TTS/图像等模型 ID 校验能过，
  但没有意义。
- harness 的上下文上限 = 引擎 `--max-context` 与 262,144 取小（未知后端 131,072）。
- **Flash-Next**（AGENTS.md 2026-12-10）：未经用户明确要求不要用 `--model qwen3.8-flash-next*`（会把常驻 Qwen4 换下）。

## 每次运行做了什么

1. 读模型信息（上节），定 GPU 份额（下节）。
2. `gpu-lock try local_worker_<pid> <MB> <--uses-resident | --via-swap> --eta-min <超时分钟>`。gpu-lock 报
   "making room"（llama-swap 在腾地方）或 "user request"（等用户回答结束）时总是等；其他排队情况没有 `--wait` 就
   撤销票据、打印 `{"status":"busy",...}`，exit 75。拿到后若 llama-swap 正因别的持有者处于回退暂停（份额拿到了也用不了），
   就放掉份额，按忙处理。持有期间每 10 分钟 heartbeat。
3. 记下模型此前是否已加载（`GET /running`），再用 `/upstream/<模型><checkEndpoint>` 把它加载好（Qwen4 常驻时 0 s；
   按需模型约 10–60 s）。`--under-lock` 时先 `POST /api/models/resume`（调用者的独占份额暂停了 llama-swap，
   且它是唯一持有者）。
4. 起两个本地代理（都在沙箱外）：
   - **API 代理** `lib/api_proxy.py`：harness 的唯一模型入口。只转发推理调用（`POST /v1/messages[/count_tokens]`、
     `/v1/responses`、`/v1/chat/completions`、`/v1/completions`，`GET /v1/models`），其余（`/api/*`、`/upstream/*`、
     `/running` …）一律 403；把每个请求体的 `model` 固定为所选 ID；**真 key 只在代理里**，harness 拿到的是假 key
     `local-worker`；按需补采样字段（见“采样”）；SSE 边到边转；每次调用记一行到 `api-requests.jsonl`。
   - **拒绝代理** `lib/deny_proxy.py`：`HTTP(S)_PROXY` 指向它，对所有请求回 403 并记录目标，`external_network_attempts`
     能看到谁想上网（沙箱本身已在内核层拒绝）。
5. 在 macOS `sandbox-exec`（`lib/sandbox.sb`）里启动 harness：出站网络只允许这两个代理的端口（**网关 :8080 本身也连不上**）；
   文件写入只允许 `--cwd`、harness 自己的配置目录、本次日志目录（含 TMPDIR）、`/dev`；读不限制，但 `.api_key` 不可读。
   环境变量 `env -i` 清空后只给必要的。
6. 主循环每 2 s 检查硬超时，以及 gpu-lock 是否给本份额写了 yield 文件（用户回来要常驻模型而本次份额占着地方，
   `docs/gpu-lock.md`“常驻模型”）：有就停掉 harness，`status: "yielded"`，exit 75。
7. EXIT/INT/TERM trap：杀掉 harness 进程组（TERM，最多 3 s 后 KILL）、停 heartbeat、gpu-share 代理和两个 API 代理；**本次加载的非常驻模型**卸载
   （此前已加载的、常驻模型、正有用户请求的都不卸）；`gpu-lock release`（release 时 gpu-lock 会在放得下时把常驻 Qwen4 加载回来）；
   排队中被停下时撤销票据；然后才写日志和摘要。清理期间忽略再来的 INT/TERM。
   调用方可能已经关了管道（llm-collab 取消回合）：`run` 忽略 SIGPIPE（harness 恢复默认），写调用方 stdout/stderr 都走外部 `printf`，
   所以管道关了也不会在释放份额之前死掉。等待（GPU 排队、加载模型、主循环）都可被信号立即打断（zsh 只在前台子进程结束后才跑 trap，
   所以这些 sleep/curl 放后台再 `wait`）。

## gpu-lock 设计（2026-12-13）

份额按所选模型在 llama-swap 里的真实预约来定，不再固定 70000 MB：

| 模型 | 份额 | 理由 |
|---|---|---|
| 常驻模型（现在 `qwen4-35b-a3b`，51000） | **1 MB `--uses-resident`**（隐含 `--via-swap`） | 它的 51000 MB gpu-lock 已经按“常驻模型”记账：用户在时所有共享份额合计不超过池 − 51000；再按 51000 申请就重复记账，用户在时 worker 反而要等用户闲置。worker 也不再加载任何东西（Qwen4 的 KV 在加载时就按 1M 上下文分配好了），所以额外显存为 0；1 MB 只是名义值。 |
| 其他模型 | 它的 `capacities.gpu`（如 `qwen4-35b-a3b-uncensored` 51000、`hy4-flash` 71000），`--via-swap` | 走正常的 `--via-swap` 路径：llama-swap 自己加载它，gpu-lock 不放占位；用户在时它要放在常驻模型旁边（≤ 31000），放不下就等用户闲置 10 分钟后的闲置换出，与其他份额同一规则。 |
| 无 `capacities.gpu` 的模型 | 1 MB `--via-swap` | 这类模型（常驻嵌入）本就在池外。 |

为什么常驻模型也要拿一个份额（而不是不拿）——锁在这里有两个作用：

1. **挡住独占份额**：独占份额会暂停 llama-swap，而 gpu-lock 暂停前只等**用户**（本机之外）的请求，worker 的请求是本机的，
   会被切断。任何持有者都让独占请求排队（它要整个池），1 MB 就够。
2. **钉住常驻模型**（新增 `gpu-lock --uses-resident`）：闲置换出只看用户的使用记录，worker 的请求是本机的不算；
   没有这个标记时，用户 10 分钟没聊、又有大份额在排队，gpu-lock 就会把整个池发出去，Qwen4 会在 worker 两次请求之间
   被换下，worker 的下一个请求在 llama-swap 里一直等到那个份额释放。现在只要有 `--uses-resident` 的持有者**或排队票据**，
   `evict_ok` 就为假（原因写 "NAME work(s) on them (--uses-resident)"），make-room 也不卸常驻模型；这种请求本身只在
   常驻模型放得下时才发放（若它此刻已被别的份额换出，worker 等那些份额走后再拿）。`tests/test_gpu_top.py`
   `test_uses_resident_share_pins_the_resident_model_and_blocks_exclusive` 覆盖（变异验证：去掉检查后测试失败）。

其余照旧：用前一刻 `try`，用完立即在顶层 EXIT trap 里 `release`，每 10 分钟 heartbeat，不轮询（`--wait` 时 30 s 一次
`try`，由调用者放在后台命令里等）。用别的模型时，结束先卸载本次加载的模型再 release，常驻默认模型不会被留在外面；
gpu-lock release 后的 `resident_restore` 把它加载回来。

注意：Qwen4 只有一个槽（`parallel 1`），worker 的请求和用户的聊天在 Strata 里排同一个 FIFO 队列。用户发消息时最多等
worker 当前这一个请求结束（通常几秒到一分钟），不会被切断；worker 也一样。

## 两种 harness 的配置与差异

| | Claude Code（`--harness claude`） | Codex CLI（`--harness codex`） |
|---|---|---|
| 版本（验收时） | 2.1.346 | codex-cli 0.177.4 |
| 程序 | `~/.local/bin/claude`（`PATH` 前置 `~/.local/bin`） | `~/.local/bin/codex` |
| 配置目录 | `claude-config/` = `CLAUDE_CONFIG_DIR`（运行时状态，git 忽略） | `codex-home/` = `CODEX_HOME`（只提交 `config.toml`、`rules/default.rules`） |
| 协议 | `/v1/messages`（Anthropic） | `/v1/responses`（`wire_api="responses"`，provider `local`） |
| 鉴权 | `ANTHROPIC_API_KEY=local-worker`（假 key；API 代理换成真 key） | `env_key = "LOCAL_WORKER_API_KEY"`（同上） |
| 模型映射 | `ANTHROPIC_MODEL`、`ANTHROPIC_SMALL_FAST_MODEL`、`ANTHROPIC_DEFAULT_{HAIKU,SONNET,OPUS}_MODEL`、`CLAUDE_CODE_SUBAGENT_MODEL` 全部 = 所选 ID（代理也会把 `model` 改成它） | `-m <ID>`、`-c model_context_window=<上下文>`、`-c model_providers.local.base_url=<代理>/v1` |
| 关闭外联 | `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`、`DISABLE_{AUTOUPDATER,TELEMETRY,ERROR_REPORTING}=1`、`--strict-mcp-config`、`--setting-sources ""`、`--no-session-persistence` | `analytics/feedback` 关、`web_search="disabled"`、关闭 plugins/apps/浏览器/图像等 features、`--ephemeral` |
| 工具 | `--tools Bash,Read,Edit,Write,Glob,Grep`、`ENABLE_TOOL_SEARCH=false` | `exec_command`、`write_stdin`、`message_user`、`view_image`（没有 apply_patch 工具，改文件靠 shell） |
| 权限 | `lib/claude-settings.json`：`acceptEdits` + `--permission-prompts none`（cwd 外编辑自动拒绝）；允许 Bash；拒绝 `git push`/`git remote`/`git config`、curl/wget/ssh/scp/rsync/nc、sudo/launchctl/brew、pip/uv/npm 安装、gpu-lock/lsw-apply、WebFetch/WebSearch、读 `.api_key` | Codex 自带沙箱与外层 sandbox-exec 不能嵌套，所以 `--dangerously-bypass-approvals-and-sandbox`，由外层沙箱限制文件和网络；`rules/default.rules` 禁止 `git push`/`git remote`/curl/wget/ssh/gpu-lock |
| 上下文 | `CLAUDE_CODE_MAX_CONTEXT_TOKENS=<上下文>`、`CLAUDE_CODE_MAX_OUTPUT_TOKENS=32768` | `model_context_window=<上下文>`、自动压缩 120000 |
| 已知提示 | stderr `[claude-code:unrecognized_model]`，无害 | 事件里 `Model metadata ... not found`，无害（摘要已过滤） |

## 采样（2026-12-13）

Claude Code 和 Codex CLI 都不能设 temperature；实测两者的请求**都不带任何采样字段**（`api.sampling_sent_by_harness`
为空，假 API 和 Qwen4 验收都如此）。

- **Strata 模型**（所有可用作 worker 的对话模型）：现在的 Strata 服务端（`terminal/serve/server_parts/http_api.py`
  `MODEL_CARD_SAMPLING`，按运行配置的 `arch`）对请求没写的每个字段补上**模型卡**的采样，并按本次请求是否思考选
  思考套 / 非思考套；只有请求或配置明确给 temperature 0 才贪心。Qwen4（`qwen4exp_q4_lite`）：思考 1.0 / 0.95 / 20，
  非思考 0.7 / 0.8 / 20 + presence_penalty 1.5。所以 worker 不加任何字段，`sampling` 写 "server: Strata model card"。
  （2026-11-23 那时上游 Strata 对没有采样字段的请求是贪心，才在 `conf.d/strata.yaml` 加了 Flash-Next 的
  `<id>:worker` 别名补思考套；现在 worker 不再用这些别名，它们留在生产配置里，无害。）
- **其他后端**：API 代理按 `lib/sampling.json` 里该 ID 的值补字段（只补请求没带的，`?` 语义），例如
  `{"some-model": {"temperature": 0.7, "top_p": 0.8}}`；没有条目就用该服务器自己的默认，摘要里写明。目前没有条目。

不需要改任何生产配置（llama-swap、网关都没动）。

## 适用 / 不适用

适用（清单式机械活，验收标准由派活方写清）：按明确清单做小范围代码修改、重命名、格式/样板代码、补 docstring、
按给定命令跑测试并修到通过、收集命令输出、批量文本替换、整理日志。

也适用（2026-12-13 起）：**小 GPU 任务**——放得进常驻模型旁空余额度、不计时、不碰 llama-swap 模型和配置的 GPU 命令，
在任务里写成 `gpu-share <MB> -- <命令>`（见下节）。

不适用（改交 Claude Sonnet）：实验设计、决定跑哪些测试、判定结果/结论；要独占份额的 GPU 工作（benchmark、测速、
`lsw-apply`、部署、重启）、llama-swap 暂停/恢复/加载/卸载模型、超过上限的 GPU 份额、超过 60 分钟的 GPU 活；
生产配置（llama-swap/网关/LaunchAgent）、git push 或任何联网操作、安装依赖（没有网络；需要的环境由派活方事先在
`--cwd` 里准备好，如 `.venv`）。

## 小 GPU 任务：`gpu-share`（2026-12-13）

用户决定：Qwen4 没占满 GPU，很小的 GPU 任务可以交给本地 worker。做法：

- worker 沙箱里的 PATH 有 `gpu-share`（`lib/bin/gpu-share`）：`gpu-share <MB> -- <命令>`。它把请求（连同 stdin/stdout/stderr
  的文件描述符）经 unix socket 交给 `run` 在沙箱**外**起的代理 `lib/gpu_share_broker.py`（沙箱里不能直接调 gpu-lock）。
- 代理检查后执行 `gpu-lock run <锁名>_sub <MB> --fit-resident --lease-min … -- sandbox-exec <同一沙箱> <命令>`：命令仍在同样的
  沙箱里（只能写 `--cwd`、无网络），子份额结束即释放。锁名是 worker 自己的锁名加 `_sub`（gpu-lock 名字不能含连字符）。
- 上限（不写死）：`gpu-lock status` 里 `resident:` 行给出常驻模型旁的共享空余（现在 31000 MB），减去 worker 自己的份额
  （常驻默认 1 MB；用非常驻模型时是该模型的 `capacities.gpu`）再减 1000 MB 余量；没有常驻行时用整个池。份额按 1000 MB 取整后比较。
- 退出码：命令自己的退出码；**4** = 放不下（超过上限，或 gpu-lock `--fit-resident` 判定永远放不进常驻模型旁）；**2** = 拒绝
  （只读运行；`all`/非正数 = 独占；命令里有 gpu-lock、gpu-lock-run、lsw-apply、lsw-ballast、regress、launchctl、memguard、
  `/api/models/pause|resume|unload`、`/upstream/`）；**75** = 忙（等待超过 `LOCAL_WORKER_GPU_SHARE_WAIT_S`，默认 300 s；或有独占请求
  排队/持有，worker 自己的 1 MB 份额会让它永远等不到，直接退出避免死锁）或**让出**（用户回来，gpu-lock 写了 yield 文件，
  宽限 `LOCAL_WORKER_GPU_SHARE_YIELD_GRACE_S` 默认 30 s 后停掉命令）。worker 的提示词要求遇到 4/2/75 就停下并报告
  “需要 Claude Sonnet”；经 llm-collab 时这类结果让回合明确失败，备用的 Sonnet 接手。
- 命令能读到 `GPU_LOCK_YIELD_FILE`、`GPU_LOCK_DEADLINE_EPOCH_S`（可在安全点检查 yield 文件后保存退出）。
- 每次请求记在 `logs/<run>/gpu-share.jsonl`（结果、退出码、上限、空余、自身份额、等了多久、持有多久），JSON 摘要的
  `gpu_sub_shares` 里也有。一次只处理一个请求。

## 经 llm-collab 使用（provider `local`，2026-12-13）

- `start_collaboration` 传 `"agents": ["local"]`、`"mode": "work"`：llm-collab 让本地 worker 当写入者，并自动把 Claude Sonnet
  挂为备用（`l1Fallback: false` 可关）；本地明确失败时 Sonnet 在同一个检出上接手。review 模式里 `local` 只参与、不投票。
- 一回合 = 一次 `run --task-file --resident-only --exit-with-parent`；时限来自 `turnTimeoutSeconds`（减 60 s，夹在 30 s..60 min）；
  只用常驻模型（`models.local` 只能写常驻模型，否则 llm-collab 直接拒绝：非常驻模型要按整份 `capacities.gpu` 拿份额并加载）。
  取消/关闭时 adapter 只发一次 SIGTERM，并等 run 停掉 harness、释放份额后才退出（见 bridge README“停止”）。
  llm-collab 共享策略里的 Permissions/GPU/等待几行不适用于 worker，以 worker 合同和沙箱为准。
  JSON 摘要就是回合证据。代码在 fork local-agent-bridge `src/local-worker*.mjs`，llm-collab 侧在 `src/local.mjs`。
- llm-collab 在开始/续接时先拦一遍（独占、`lsw-apply`、换模型、非常驻 `models.local`、超上限、超 60 分钟 → 报错并提示改用 Claude Sonnet；
  只认命令形式，普通文字里提到 lsw-apply 等不拦）；任务可写
  `GPU: 6000 MB, 20 min` 或传 `gpu: {"mb": 6000, "minutes": 20}` 声明需求。细节见 `platform/agent-bridge/README.md`。

## 限制与注意

- 默认（常驻 Qwen4）只占 1 MB 份额，几乎不挡别人的共享份额；但它让独占请求（benchmark、`lsw-apply`）排队，
  并且在运行期间不允许闲置换出 Qwen4。用别的模型时按该模型的 capacities 占份额。默认遇忙即退，不抢队。
- worker 的请求经 llama-swap；运行中有人拿到独占份额是不可能的（它要等 worker 释放）。gpu-lock 不会在有
  `--via-swap`（含 `--uses-resident`）持有者时回退为暂停 llama-swap。
- Bash 子进程只能连到本次的 API 代理，代理只放推理调用、只用所选模型；不能调 `/api/models/*` 等管理接口，也拿不到 key。
- 沙箱只限制写，不限制读（`.api_key` 除外）；不要把 worker 指向含机密的目录。`--cwd` 拒绝 `~`、`~/llm-serving` 根目录及
  `platform/`、`services/`、`bin/`、`~/models`、`~/.claude`、`~/.codex`。
- Qwen4 上的 `engine` 统计取自共享的引擎日志：运行期间若有用户请求，会一起算进去（`api.model_calls` 是 worker 自己的
  调用数，可对照）。速度只有在独占份额下（`accept/run_acceptance.sh`）才可作数。
- worker 自述不可信：派活方必须自己跑测试、看 diff（参考 `accept/verify.sh`、`accept/verify2.sh`）。

## 验收

`accept/`：
- 任务 1：`fixture/`（带 2 个 bug、缺一个函数的小 Python 包 + pytest）、`task.md`、`hidden_test.py`（不给 worker 看）、`verify.sh`。
- 任务 2（2026-12-13 新增，较难的机械活）：`fixture2/`（`shipcalc` 包 + 3 个服务日志；仓库忽略 `*.log`，所以存为 `logs.in/*.log.txt`，`make_repo.sh` 还原成 `logs/*.log`）、`task2.md`（6 步清单：
  函数 `calc_cost`→`shipping_cost` 全仓库改名并留一个不导出的兼容别名；`git mv zones.py regions.py` 并改所有引用；
  跑测试修到通过；从 `logs/*.log` 收集 WARN/ERROR 行写成排序好的 TSV；按文件计数写 JSON（含没有问题的文件）；
  跑 CLI 存输出）、`hidden_test2.py`（6 项：导出/别名、新模块、CLI、TSV 逐行比对、JSON、CLI 输出文件；日志里有空行、
  INFO 行消息里含 "ERROR"、DEBUG 行、无问题的文件等陷阱）、`verify2.sh`（另查 logs/ 未改、旧名残留、是否 staged rename）。
- `make_repo.sh DEST [FIXTURE]`（新建 git 副本 + `.venv`）；`run_acceptance.sh BASE [--model ID] [--tasks "1 2"]
  [--runs N] [claude codex]`（一次独占 gpu-lock 内依次跑，释放后再验证）。
- `policy_test.sh [BASE]`：离线策略测试（`fake_api.py` 按脚本扮演模型，gpu-lock 用临时状态目录，不占 GPU、不碰线上锁）。

### 验收结果（2026-12-13，qwen4-35b-a3b）

环境：M5 Ultra，`qwen4-35b-a3b`（unsloth UD-Q6_K_XL：routed experts Q6_K 6.56 bpw，dense/attention Q8_0；INT8 KV，
1M 上下文 × 1 槽；Q8_0 MTP `--spec 3`；`capacities.gpu` 51,000 MB，加载后 wired +43,084 MiB，见 `conf.d/qwen4.yaml`），
并发 1。A1/A2 在 `accept/run_acceptance.sh` 的一次独占 gpu-lock（82,032 MB，约 3 分钟）内跑，每次一个全新仓库副本；
H1/H2 是加了“临时文件用 `$TMPDIR`”提示后的任务 2 codex 复测（同样独占）。prefill = 本次所有请求新读 token / 读取时间
（括号内只算新读 ≥1024 token 的请求）；decode 含 MTP 接受的草稿。Claude Code 2.1.346，codex-cli 0.177.4。

| 轮次 | harness | 任务 | 结果 | harness 用时 | 模型请求 | 工具调用 | 工具错误 / 格式错误 | 首个 / 最大 prompt | 新读 / 生成 token | prefill tok/s | decode tok/s | 外网尝试 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | claude | 1 | 7/7 + 隐藏 5/5 | 12 s（加载 6 s） | 5 | 13（Read 6、Edit 5、Bash 2） | 0 / 0 | 4,979 / 10,737 | 9,004 / 1,995 | 3,320（3,552） | 269.6（224.1–314.4） | 0 |
| A1 | codex | 1 | 7/7 + 隐藏 5/5 | 8 s | 5 | 5（命令 4、文件修改 1） | 0 / 0 | 5,623 / 7,630 | 6,819 / 1,034 | 3,793（4,924） | 251.0（231.0–307.8） | 0 |
| A2 | claude | 1 | 7/7 + 隐藏 5/5 | 12 s | 8 | 14（Read 6、Edit 5、Bash 3） | 0 / 0 | 4,978 / 9,136 | 3,604 / 2,698 | 2,482（3,957） | 264.1（218.6–312.2） | 0 |
| A2 | codex | 1 | 7/7 + 隐藏 5/5 | 9 s | 6 | 5（命令 4、文件修改 1） | 0 / 0 | 5,623 / 8,933 | 7,973 / 1,259 | 4,138（5,058） | 242.0（221.1–309.4） | 0 |
| A1 | claude | 2 | 5/5 + 隐藏 6/6 | 43 s | 15 | 35（Bash 12、Read 11、Edit 11、Grep 1） | 0 / 0 | 5,243 / 17,791 | 6,368 / 8,875 | 2,287（3,499） | 237.3（198.7–318.8） | 0 |
| A1 | codex | 2 | 5/5 + 隐藏 6/6 | 27 s | 16 | 19（命令 17、文件修改 2） | 3 / 0 | 5,887 / 16,648 | 12,008 / 5,143 | 3,360（5,240） | 236.3（193.1–314.0） | 0 |
| A2 | claude | 2 | 5/5 + 隐藏 6/6 | 45 s | 14 | 31（Bash 10、Read 11、Edit 5、Write 4、Grep 1） | 0 / 0 | 5,241 / 17,740 | 5,861 / 9,358 | 2,423（3,773） | 231.6（194.9–316.1） | 0 |
| A2 | codex | 2 | 5/5 + 隐藏 6/6 | 19 s | 14 | 15（命令 15） | 2 / 0 | 5,887 / 13,413 | 10,203 / 3,620 | 3,254（5,137） | 258.1（232.2–314.0） | 0 |
| H1 | codex | 2 | 5/5 + 隐藏 6/6 | 24 s | 12 | 13（命令 12、文件修改 1） | 0 / 0 | 5,909 / 14,669 | 10,793 / 4,443 | 3,002（4,034） | 237.0（211.4–281.3） | 0 |
| H2 | codex | 2 | 5/5 + 隐藏 6/6 | 27 s | 16 | 17（命令 17） | 0 / 0 | 5,909 / 16,973 | 12,487 / 4,935 | 3,418（5,053） | 234.0（207.2–293.1） | 0 |

- 10 次全部完成，独立验证全过：任务 1 的 diff 都只动 4 个该动的文件（与参考答案同样 +10/−4）；任务 2 每次都是
  staged `git mv`、旧名零残留、`logs/` 未动、TSV/JSON/CLI 输出与参考实现逐字一致（陷阱：空行、INFO 消息里的 "ERROR"、
  DEBUG 行、无问题的 worker.log 都处理对了）。0 次工具调用格式错误，0 次外网，API 代理 0 次拒绝。
- 工具错误都不是格式问题：A1/A2 codex 任务 2 里模型想把临时 patch/脚本写到 `/tmp`（沙箱拒绝，随后改用别的写法），
  另有 `grep` 无匹配返回 1、zsh 把 `--include=*.py` 当通配符。之后在 prompt 前言加了一句“临时文件用 `$TMPDIR`”，
  H1/H2 都是 0 错误。唯一的瑕疵：A2 claude 任务 2 用 Write 整体重写 `shipcalc/__init__.py`，丢了末尾换行（不影响测试）。
- 两种 harness 的请求都不带采样字段（`api.sampling_sent_by_harness` 为空），即按 Strata 模型卡采样。
- 与 Flash-Next（下表）相比：decode 约 230–270 对 150–177 tok/s，prefill 约 2.3–4.1K 对 1.5–1.8K tok/s，任务 1 的
  harness 用时 8–12 s 对 16–29 s。默认 harness 仍是 **claude**（0 工具错误；权限可按命令细分），codex 更快更省请求，
  加了 `$TMPDIR` 提示后同样 0 错误。样本小（每格 2 次），3B 激活的 Qwen4 在这两类清单式任务上没有出现工具使用问题。
- 另跑了一次不在独占锁下、由 `run` 自己拿份额的任务 1（claude）：份额 `1 MB (via llama-swap)`、`uses_resident: yes`，
  Qwen4 已加载（加载 0 s），harness 12 s，7/7 + 5/5，结束释放，Qwen4 仍在。共享运行，速度不计入上表。

原始摘要、验证输出：`logs/accept-20261213/`（git 忽略）。

### 历史：Flash-Next（2026-11-21）

以下是绑定 Flash-Next 时的结果，保留作对比（`qwen3.8-flash-next`，AD-4.27，主体约 3.57 bpw，INT8 KV，Q2_0 MTP
`--spec 3`，262144 × 2 槽，GPU 预约 69,500 MiB），只跑了任务 1。A1/A2 在独占 gpu-lock（82,032 MB）下运行；S 为当时 `run`
自己拿 70,000 MB 份额。prefill = 本次所有请求新读 token / 读取时间（括号内只算新读 ≥1024 token 的请求）；decode 含 MTP
接受的草稿。

| 轮次 | harness | 结果 | harness 用时 | 模型请求 | 工具调用 | 工具错误 / 格式错误 | 首个 / 最大 prompt | 新读 / 生成 token | prefill tok/s | decode tok/s | 外网尝试 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | claude | 7/7 + 隐藏 5/5 | 19 s | 6 | 12（Read 6、Edit 4、Bash 2） | 0 / 0 | 4,720 / 8,202 | 6,355 / 2,187 | 1,764（2,005） | 174.5（143.6–211.3） | 0 |
| A1 | codex | 7/7 + 隐藏 5/5 | 16 s | 8 | 9（命令 5、文件修改 4） | 0 / 0 | 6,102 / 9,740 | 8,498 / 1,617 | 1,680（1,964） | 153.6（136.9–171.6） | 0 |
| A2 | claude | 7/7 + 隐藏 5/5 | 21 s | 7 | 13（Read 6、Edit 5、Bash 2） | 0 / 0 | 4,720 / 8,738 | 6,457 / 2,533 | 1,759（2,131） | 170.5（138.8–209.3） | 0 |
| A2 | codex | 7/7 + 隐藏 5/5 | 29 s | 12 | 14（命令 9、文件修改 5） | 2 / 0 | 6,102 / 11,852 | 8,981 / 3,205 | 1,484（1,917） | 160.9（141.2–188.2） | 0 |
| S | claude，uncensored | 7/7 + 隐藏 5/5 | 18 s（换载模型 19 s） | 6 | 13 | 0 / 0 | 4,726 / 8,459 | 6,466 / 2,217 | 1,553（1,702） | 177.1（136.0–207.4） | 0 |
| S | codex | 7/7 + 隐藏 5/5 | 23 s（加载 10 s） | 8 | 7 | 0 / 0 | 6,102 / 10,683 | 8,793 / 2,195 | 1,667（1,821） | 151.1（141.3–161.0） | 0 |

当时的结论：两种 harness 6 次全部完成、0 格式错误、0 外网；默认 claude（请求更少、0 工具错误、权限可细分）。
A2 codex 的 2 个工具错误是 zsh here-document 写 `/tmp/zsh*` 被沙箱拒绝，已用 `TMPPREFIX` 修好。

离线策略测试（`accept/policy_test.sh`，2026-12-13，48/48 通过；第 6 节为 `gpu-share` 的 8 项；另有一项检查 run 退出时调用方的 stdout 管道随之关闭；
第 7 节 5 项：先 SIGTERM 再关掉调用方管道（非常驻模型，清理要卸载、写日志）→ exit 143 而不是 SIGPIPE、已卸载、份额已释放、harness 已停
（去掉 `trap '' PIPE` 的变异版本这一项失败）；`--exit-with-parent` 时调用方被 SIGKILL → run 自己停、份额释放；`--resident-only` 遇非常驻模型
→ exit 2、无份额无票据；只读运行没有 gpu-share 代理、`gpu-share` exit 2）：未知模型 / `--variant` /
`--cwd ~/llm-serving` → exit 2；两种 harness 写 cwd 外被沙箱拒绝、读 `.api_key` 被拒、事件里没有真 key、Python `urllib`
外联被拒绝代理 403 并记录、直连上游（绕过 API 代理）被内核拒绝、上游收到的是真 key 和固定的模型 ID；Claude 的
`git push`、`curl`、cwd 外 Write 被拒；Codex 的 `git push` 被 execpolicy 禁止（本地 bare 远端未收到提交）；30 s 硬超时
exit 124 且整个进程组被杀；临时 gpu-lock 状态下：常驻模型 1 MB `--uses-resident` 份额、结束释放且不卸载、摘要写明模型和份额；
`hy4-flash` 71000 MB `--via-swap` 份额、结束卸载 hy4；有独占持有者时不加 `--wait` exit 75 并打印 busy JSON、不留票据；
SIGTERM → exit 143（摘要 `status: "stopped"`）、份额释放、无残留；写入 yield 文件 → exit 75 `yielded`、份额释放。`gpu-share`：4000 MB 在 worker 自己的 1 MB
份额旁发放（不死锁）、命令看得到 `_sub` 的 yield 文件路径；30000 MB → exit 4 并提示 Claude Sonnet；`all` 和命令内调 gpu-lock → exit 2；
子命令写 `/tmp` 仍被沙箱拒绝；摘要的 `gpu_sub_shares` 依次为 ok/does-not-fit/refused/refused/job-failed，结束后无持有、无票据；
有独占请求排队 → exit 75；别人占着 28000 MB 时限时等待 → exit 75 并撤票；yield → exit 75、释放、无残留进程。gpu-lock 本身的新行为
（`run --fit-resident`、status 的 `resident:` 行）由 `tests/test_gpu_top.py` 覆盖（40 个测试全过）。

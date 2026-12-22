# llm-collab：bridge 启动器与配置

Claude Code、Codex、Antigravity 共用的 MCP 服务 `llm-collab`，由路由入口和两个固定版本的组件组成：

- [ain-soph/llm-collab](https://github.com/ain-soph/llm-collab)：MCP 协调服务（投票、交接、配额、完全控制等策略）；
- [ain-soph/local-agent-bridge](https://github.com/ain-soph/local-agent-bridge) 分支 `serving`：Bridge 运行时
  （agy Orchestrator/xhigh/`--settings`、所有 origin 分支可见的 writer checkout、`BRIDGE_CODEX_MODEL`、回合时限跟随 `turnTimeoutSeconds`（上限 14400 s，超时是明确失败而非 indeterminate）、Codex 委派走 `codex app-server --stdio`（见下））。

本目录就是 bridge 目录（`~/llm-serving/platform/agent-bridge/`）：仓库里只跟踪启动器和配置，
`tools/install_agents.py` 按 `pins.json` 把两个仓库装到这里并注册 MCP；这些文件已在原位，安装器只设置权限
（装到另一个 home 时才复制）。

| 文件 | 作用 |
| --- | --- |
| `pins.json` | 两个仓库的 URL、分支、固定 commit 和安装位置（`release/`、`runtime/upstream/`） |
| `mcp` | MCP stdio 入口（0700）。沿用旧私有 wrapper 的文件名，客户端里已有的注册无需改动 |
| `llm-collab.json` | llm-collab 配置（0600），路径全部相对 bridge 目录（workspace、state、运行时、生产根目录 `../..`） |
| `llm-collab.env` | 委派回合的模型和 effort（0600，见下） |
| `codex-select` | 选择 Codex 可执行文件（0700，见下） |
| `global-CLAUDE.md` | 装进 `~/.claude/CLAUDE.md` 的多 agent 规则块 |
| `local-worker/` | 本地 worker：任意 llama-swap 模型（默认常驻 Qwen4-35B-A3B）驱动的无头 Claude Code / Codex（见其 README） |

不进仓库、安装器从不改动的：`state/`（任务账本、交接、`state/codex/` 委派 Codex 的 home）、`workspace/`（已存在时）、
`llm-collab.local.env`（本机覆盖，启动器在 `llm-collab.env` 之后读取）。

## 角色路由

客户端仍连接 `mcp`。启动器的 `scheduler/gateway.mjs` 通过已安装的 MCP SDK 连接原有 llm-collab，和 `sched` 共用 `scheduler/routing.py`。启动器需要 Python 3.9+。首次升级后重连 MCP。此后每次派发或调度前重读配置。已启动的原生聊天窗口由客户端控制，`sched chat` 可以按当前配置启动新窗口。直接启动 release 下的原始入口会绕过角色选择，请使用注册的入口。

| 文件 | 内容 |
|---|---|
| [scheduler/routing.json](scheduler/routing.json) | 日常调整用的全局配置。`models` 定义模型 ID、provider、effort 及可选的角色限制。`chat.priority` 决定新聊天。`schedulers` 数组决定调度顺序。各类执行者用 `executors.<角色>.priority`。商讨用 `discussion.participants` 和 `minimumParticipants`。 |
| `~/.local/state/llm-scheduler/<实例>/routing.json` | 只覆盖这个实例。对象按键合并，列表整体替换。实例旧版 `config.json` 的顺序、预留和防抖覆盖最后应用，`sched backend <实例> --reset` 可清除旧覆盖。 |
| [scheduler/config.json](scheduler/config.json) | 调度和聊天启动命令模板、回执解析、会话轮换。改优先级不用改这里。 |
| `llm-collab.env` | 底层工具兼容默认值。新任务由路由器显式传入模型与推理强度。 |

Opus 统一使用 5.6。新聊天按 Opus → Astra 选择，调度按 Neon（预留 20%）→ Opus（10%）→ Astra（5%）选择。独审排除原作者的 provider，按 Opus → Astra → Neon 选择。Opus 聊天和简单任务用 `medium`，其余角色用 `high`。

Astra 6.3 默认用 `medium` 聊天、调度、执行和独审，仅在 `research` 与 `discussion` 使用 `high`。

例如，只在一个实例里把简单修改改成 Astra 优先，并为它留出 10% 额度，在实例的 `routing.json` 写入

```json
{"executors":{"simple":{"priority":["astra-medium","opus-medium"],"reserve":{"astra-medium":10}}}}
```

普通执行选择第一个符合角色限制、没有禁用且额度高于本角色预留的模型。额度未知会标明，沿用允许尝试的规则。遇到明确的额度交接信号会跳过，全部不合格时报告阻塞。独立审查排除作者的 provider。商讨按不同 provider 去重，人数不足就停止派发。投票时还须核对实际参与人数。Fable 禁用。`disabled` 支持 profile 名、provider 和准确的模型 ID。

调度每轮按预留线选人，往前回切需超过预留线加 `hysteresis`。全部到线时用最后一项并告警。完整探测失败时优先保持仍在清单内的当前调度器。调度模型或强度变更会开新会话。换班只让仍在清单且有可用会话的旧调度器交接。执行中的协作保留已选模型，`continue_collaboration` 不接受改派参数。

```sh
sched=~/llm-serving/platform/agent-bridge/scheduler/sched
"$sched" route simple --offline
"$sched" route review window-a --author codex
"$sched" route discussion window-a
"$sched" quota window-a --json
"$sched" chat window-a --dry-run
"$sched" backend window-a
```

`--offline` 使用模拟充足额度。省略时读取真实快照。MCP 的 `route_preview` 接受相同的 `routeRole`、`instance`、`authorProvider`，不派任务。用 `team_status` 查聊天候选、调度链、各席额度和本地占用。启动器重算这些选择，隔离原有固定的协调者顺序。适配入口 `scheduler/src/collaboration-bridge.mjs` 只过滤 broker 追加的旧协调者和角色两行，保留其余策略及任务正文。执行者禁止递归委派。

### 派发和升级

聊天直接调用 `start_collaboration` 处理独立的小任务。指定 `routeRole` 为 `mechanical`（纯机械清单）或 `simple`（简单修改）。复杂任务用 `sched send <实例> --file <任务文件>`。小任务变大时用 `sched escalate <实例> <完整协作ID> "已有结果、检查点、下一步和验收"`。移交只入队一次，不会唤醒停机实例。聊天端停止直接续派。调度器继续原协作，切勿另开第二个写入者。

调度器传 `dispatchBy` 为 `scheduler` 和自己的 `instance`。新建协作还须指定 `routeRole`。示例

```json
{"instance":"window-a","dispatchBy":"scheduler","routeRole":"review","authorProvider":"codex","task":"独立审查随附的变更和证据，只返回阻塞项与建议。"}
```

- `implementation`、`research` 和两类小任务使用 work，一个写入者。指定 workspace、独立 taskBranch 和稳定 resumeKey。调度器的 resumeKey 以实例名加连字符开头。
- `review` 和 `discussion` 使用只读 review。前者要传 `authorProvider`，后者分别提案、互审、投票。调度器与聊天身份均不投票。
- 派发回执含选择结果、候选链和跳过原因，私有记录在 `~/.local/state/llm-scheduler/.owners/<协作ID>.json`。状态与证据仍通过 `get_collaboration` 查看。续接使用同一 ID、`message` 和原来的负责人。切换到新协议时连同工具列表一起刷新。
- 选择适用于已接入的 provider。新增 CLI 协议需单独接入。执行期如果原执行者失败，先核对写入者和检查点再换人。

### 省额度规则（2026-12-20 起，llm-collab `162ab30`）

起因：12-20 单个 Codex（Astra medium）协作累计 12–21M token：一直续同一个大上下文、靠自动压缩；资源受阻（磁盘低于编译门槛约 5 小时）期间
反复做“离线”复审和重写；审查反复批准/撤回。llm-collab 策略（每个委派任务和续接消息都会带上）因此加了：

- 上下文：交接线 300k → 200k。委派回合自己的上下文到约 200k token 时写 checkpoint（状态、数字、commit、运行中的进程/标记、下一步），
  以 HANDOFF 结束本回合，不靠自动压缩；调度器从 checkpoint 开**新协作**接着做。
- 资源受阻即停放（2026-12-20 改写，llm-collab `768f251`、local-agent-bridge `255ab0d`）：编译槽、编译锁、磁盘队列和 15–30 分钟内的等待在同一回合里用工具默认等待时间等完（绝不用很短的 `--wait-seconds`、不设 `VERA20K_BUILD_SLOTS=1`），不算 blocked；只有长等待或无上限的等待才以 HANDOFF `outcome: "blocked"` 结束，写明阻塞项和唤醒信号。Bridge 遇 blocked 交接即结束本次运行（`turn_limit`），不再自动接下一回合。对最新交接为 blocked 的协作，`continue_collaboration` 须带 `wakeReason`（标记、进程退出、事件），交接后 `BRIDGE_PARK_MIN_MINUTES`（默认 10）分钟内拒绝；连续两次 blocked 且无提交即熔断，须先升级一次，续接再加 `resetBreaker: true`。`get_collaboration` 对停放的协作给 `parkAdvice` 和 WARNING 行。调度器记为 parked，阻塞解除前不派替代杂活（离线复审、重审、改文档）；同一请求只向用户/主窗口提一次，状态变了才再提。sched 在 READY 里标 PARKED / CIRCUIT BREAKER，熔断时发一次 `breaker` 提醒。
- CPU 并行（用户多次强调，llm-collab `78576ba`）：委派合同要求独立对局、批次、A/B、双跑、多图一次全部交给 sim_run，测试分组和探针同时跑，用满空闲 cargo_run 名额，串行须写明数据依赖，汇报写墙钟、任务数、峰值/平均并发。工具 `bin/par-run`（一次并发启动一组 shell 命令，汇总并在任一失败时非 0 退出）和 `bin/par-audit`（按 `~/workspace/vera-tools/ext.log` 与 `sim-jobs.log` 统计某协作工作区及交接里 `runs/` 目录下的任务，给 `PARALLEL ok`／`SERIAL`／`NO JOBS`，`--json`），安装器链接到 `~/.local/bin`。sched 在每条 READY 末尾附 `PAR-AUDIT:` 结论；SERIAL 时调度器下次续接（wakeReason "par-audit SERIAL"）要求并行补跑或重跑并记台账。
- 审查预算：默认每个改动一轮审查；不阻塞的意见进 nits 清单，改动照常推进；不因不改变产品行为的边界情况撤回再批准。用户或项目规则可覆盖。
- 轮换警告：`get_collaboration`、`continue_collaboration` 在协作累计 token（Bridge `usage.<provider>.tokens` 之和，agy 记 0）≥ `rotationTokens`
  或续接次数（`runSequence − 1`，续接结果里含刚开始的这次）≥ `rotationContinues` 时，结果里多一个 `rotationAdvice`，文本第一行是
  `WARNING rotate: start a new collaboration from the latest checkpoint instead of continuing (…)`。只警告，不拒绝。
- 生效：策略和轮换警告由客户端的 llm-collab MCP 进程启动时加载；已在运行的会话要重连 llm-collab（Claude Code：`/mcp` → llm-collab → Reconnect）
  或开新会话才会用上。运行中的协作和 worker 不受影响。
- 回滚：`pins.json`、`llm-collab.json` 用备份 `.backup/platform/agent-bridge/{pins.json,llm-collab.json}.20261220-rotation-park` 恢复（llm-collab 回到
  `161f27c72bd73089580e6a85b089514be21f5b9e`；旧版忽略两个 rotation 键），再跑安装器并重连 llm-collab。

### 升级检查

`llm-collab.json` 的 bridgeRoot 指向本地适配入口，其下的配额和并发模块转发到固定版本的 Bridge。适配入口把真实运行时路径交回 Bridge。工作进程保留原来的本地槽位检查，`standby.mjs` 让工作进程使用 Bridge 原生候补名单。更新任一 pin 时运行下列离线测试，核对附加文字格式、候补协议和单槽保护。测试使用模拟回执，不会调用模型。

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_role_routing.py'
.venv/bin/python -m unittest discover -s tests -p 'test_scheduler.py'
.venv/bin/python -m unittest discover -s tests -p 'test_llm_collab_bridge.py'
platform/agent-bridge/runtime/node/bin/node --test tests/test_role_gateway.mjs
```

## Codex 可执行文件

`codex-select` 的顺序：环境变量 `LLM_COLLAB_CODEX_BIN`（写在 `llm-collab.local.env`）→ Codex app-server daemon 在
`~/.codex/packages/app-server-daemon/releases/<版本>-*/bin/codex` 装的与 Homebrew 同版本的副本 → daemon 的当前版本
`~/.codex/packages/app-server-daemon/current/bin/codex`（版本可以不同）→ daemon 里版本最新的 release → `PATH` 上的 `codex`。
原因：Homebrew Caskroom 里那份 `codex-code-mode-host` 卡在 `_dyld_start`（去掉 quarantine 也没用，复制一份同一文件就能启动），
委派 Codex 的每次工具调用都以 “gRPC code-mode host timed out waiting for session opening response” 超时，Codex 打不开 shell。
2026-12-04 复发：daemon 自动升到 0.174.0 并删了旧版本，Homebrew 还是 0.172.0，没有同版本副本，旧脚本退回了 Caskroom 那份
（bridge-be2c983e 两个回合都没有 shell）。现在只要装了 daemon 就不会再用 Caskroom 的二进制；版本与 Homebrew 不同没有影响
（每回合新起 `codex app-server --stdio`，协议由同一个二进制两端提供）。核对：`<bridge>/codex-select --version`，
`get_collaboration` 的 `preflight` 里 `provider:codex` 的 `version` 也是这个版本。回滚：
`cp -p ~/llm-serving/.backup/platform/agent-bridge/codex-select.20261204-daemon-current ~/llm-serving/platform/agent-bridge/codex-select`（立即生效，无需重连）。

## Codex 委派：app-server（2026-11-30 起）

每个委派 Codex 回合起一个 `codex app-server --stdio`（官方 JSON-RPC），不再用 `codex exec`：

- 链路：broker worker → fork `src/codex-bridge.mjs` → `release/bin/codex`（llm-collab `provider.mjs`：额度门槛；完全控制时在
  JSON-RPC 上把 `thread/start|resume|fork` 改成 sandbox `danger-full-access` + approval `never`、`turn/start` 改成
  `dangerFullAccess`，效果等同原来的 `--dangerously-bypass-approvals-and-sandbox`）→ `codex-select` → codex。
  模型和推理等级仍由 `llm-collab.env` 写进 `state/codex/config.toml`；`continue_collaboration` 用 `thread/resume`，
  thread id 与 exec 时代相同，旧 state 直接续。
- 停止一律先 `turn/interrupt`（回合在 rollout 里记为 aborted），再关 stdin → SIGTERM → SIGKILL（各等 10 s）：回合时限、
  空闲时限、MCP 取消、客户端断开都一样。空闲时限 `CODEX_BRIDGE_IDLE_TIMEOUT_SECONDS`（默认 900 s）：有任何 thread 事件就续期，
  有命令/工具在跑时暂停（静默的 GPU 排队只受 `turnTimeoutSeconds` 限制）。
- `cancel_collaboration`：先给 worker 发 SIGUSR2 让它中止进行中的调用（Codex 收到 MCP 取消后 `turn/interrupt`），最多等 35 s
  （`BRIDGE_COOPERATIVE_CANCEL_GRACE_MS`）让进程树自己退出，再按原来的方式收尾。客户端的 llm-collab MCP 进程重启后才有这一步；
  app-server 路径对新回合立即生效（worker、codex-bridge 每次从磁盘加载）。
- `steer_collaboration`（2026-11-30 起，llm-collab `cab5d00` + fork `e392e63`）：任务正在跑 Codex 回合时插入纠正，Codex 在下一步读到、
  同一回合继续（app-server `turn/steer`，rollout 里是同一 turn id 下的一条 user 消息）。链路：broker 写
  `state/steer/<id>/req-*.json` → worker 以 rename 认领并调 codex-bridge 的 `codex-steer` → `turn/steer`；30 s 内无人认领则撤回、
  不会迟到送达。没有进行中的回合、或进行中的是 Claude/agy 时明确报错；任务停下后用 `continue_collaboration`。
- Codex token 计入 `usage` 和 `budget.maxTokens`（以前记 0）：取本回合内 `thread/tokenUsage/updated` 线程累计值的增长（resume 时重放的
  旧累计不算），`tokens` = input（含 cached）+ output（含 reasoning），与 Claude 的 input + cache_creation + cache_read + output 同口径；
  明细在回合 `metadata.usage`。agy 仍不报 token（0）。生产任务至今都没设 `maxTokens`；参考：真实 Codex 回合中位约 15 万、p90 约 120 万。
- `verificationCommands` 匹配：Codex 报的命令都是 `/bin/zsh -lc '…'`，现在按 POSIX 引号规则去掉恰好一层 `<shell> -c|-lc` 包装后精确比较
  （不做子串匹配），结果里 `command` 是配置的命令、`reportedCommand` 是原始包装。
- llm-collab 转发 `verificationCommands`/`verificationRole`（2026-11-30 起，llm-collab `6049e47`），**只限 work 模式**
  （`start_collaboration` work，或对 work 任务 `continue_collaboration`；新列表替换旧列表，不传则沿用）。效果只是记录：回合里单独、
  原样跑了列出的命令，`get_collaboration`（`detail: "full"`）的 `turns[].metadata.verificationResults` 就有一条；不阻塞、不收窄权限、
  没跑也照常完成；work 模式 broker 不存 receipt（事件 `verification_receipt_skipped`/`mutable_work_mode`）。Codex、agy 的提示词不变，
  Claude 的 work 合同把它们列为允许命令；agy 不采集结果；llm-collab 在任务里加一段说明，请原样单独执行。
  review 模式直接报错不转发：broker 会对 Codex 扣下这些命令并写“不要运行”，对 agy 写“不要运行其他命令”，与完全控制冲突。
  以 provider CLI（`codex`/`claude`/`antigravity`）或 bridge 入口开头的命令也在 llm-collab 直接拒绝（broker 会把该回合判为
  capacity self-deadlock）。`verificationRole` 的命令来自仓库 `.agent-bridge/delivery-policy.json`，本机目前没有，等于空。
  不传这两个字段时行为与以前完全一样。
## 本地 worker

- 只接 `mechanical` 任务。派发前检查槽位、常驻模型和 GPU。忙碌或不符合条件时按顺序选下一位。已选本地执行时，路由器把下一位合格云端执行者设为备用，底层仅在确认故障后向其交接。本地在派发后抢槽失败时也使用实际候补。没有候补就报告失败，不会额外引入未选中的模型。
- 一回合 = 一次 `local-worker/run --task-file --resident-only --exit-with-parent`（work 在写入者检出里，review 加 `--read-only`：
  只读、没有 gpu-share）；harness 时限 = 回合时限 − 60 s，
  夹在 30 s..60 min；回合有富余时才加 `--wait-max`。退出码：0 完成、75 可重试（GPU 忙）、124 超时、2/3 明确错误。
  run 的 JSON 摘要（含 `gpu_sub_shares`）是回合证据，它跑过的命令进 `verificationResults`。代码在 fork `src/local-worker*.mjs`。
- 停止（2026-12-13 起）：取消、客户端关闭（MCP `close()` 先关 stdin，2 s 后 SIGTERM，4 s 后 SIGKILL）或 adapter 收到 SIGTERM/SIGINT/SIGHUP
  时，adapter 只给 run 发一次 SIGTERM，并保持自己和管道活着，直到 run 停掉 harness、释放 gpu-lock 份额后退出；超过
  `LOCAL_WORKER_BRIDGE_STOP_GRACE_MS`（默认 90 s）才 SIGKILL run 的进程组并自己 `gpu-lock release local_worker_<pid>`。run 这边：忽略 SIGPIPE、
  写调用方管道都走外部 `printf`（管道关了也不会死在释放之前），清理时先释放再写日志、忽略第二个信号；`--exit-with-parent` 让 adapter
  被直接杀掉时 run 在约 2 s 内自己停。
- 共享策略里的 Permissions（完全控制、无沙箱、benchmark）、GPU（gpu-lock）、等待几行不适用于 `local`：策略里单列一行“Local worker”说明，
  worker 合同也写明以合同和沙箱为准。
- GPU 闸门（llm-collab `src/local.mjs`，开始和续接时）：任务文字或 `verificationCommands` 里要独占份额（`gpu-lock acquire|try|run NAME`
  不带 MB 或 `all`）、`lsw-apply`、llama-swap pause/resume/unload、`/upstream/<模型>`、重启 llama-swap/LaunchAgent（只认命令形式：行首、
  shell 分隔符或 run/then/with 等动词之后的命令，带主机/`$变量`/端口或 `curl` 的 HTTP 调用；“the lsw-apply log”“docs/lsw-apply.md”这类提及不拦），
  `models.local` 不是常驻模型（非常驻模型会按整份 `capacities.gpu`（51000–71000 MB）拿 `--via-swap` 份额并加载，超过空余额度），或份额超过上限（`gpu-lock status`
  `resident:` 行的空余额度 − 1 MB 自身份额 − 1000 MB，现在 29999 MB）时直接报错，提示改用 Claude Sonnet。任务可声明 GPU 需求：
  `gpu: { "mb": 6000, "minutes": 20 }` 或任务里一行 `GPU: 6000 MB, 20 min`（`GPU: none` / `GPU: exclusive`）；独占、超上限、超过 60 分钟都拒绝。
  运行时 worker 的 `gpu-share` 代理再按同样上限执行一次（见 local-worker README）。
- `team_status` 的 `executors` 里有 `local`：没有外部额度；gpu-lock 有独占份额持有或排队、或 llama-swap 暂停时为 `unavailable`
  （只读 `gpu-lock status`）。

## Fable

路由器不派发 Fable，继续协作也不授予 Fable 权限。原有的长期授权保持关闭。

## 安装、检查、回滚

```sh
.venv/bin/python tools/install_agents.py --dry-run   # 列出将要做的改动，不写
.venv/bin/python tools/install_agents.py             # 安装或更新（含 CLAUDE.md 规则和本地 worker）
.venv/bin/python tools/install_agents.py --check     # 有差异时退出码 1
.venv/bin/python tools/install_agents.py --home /tmp/x   # 装到另一个 home（测试用）
```

- 仓库：缺失时 clone；干净但不在固定 commit 时 fetch 后 `checkout --detach`；有本地改动时报错，不动。
  依赖用 `npm ci --ignore-scripts`，`node_modules` 已与 `package-lock.json` 一致时跳过。`--source NAME=URL` 可换来源。
- Node.js 22+：`LLM_COLLAB_NODE`、bridge 自带的 `runtime/node`，否则用安装时找到的 node（记成 `<bridge>/node` 符号链接），
  再否则 Homebrew 的 `node`。
- 注册：Claude Code（user scope）、Codex（`$CODEX_HOME` 或 `~/.codex`）、Antigravity（`~/.gemini/config/mcp_config.json`），
  都通过各自的 CLI 写入，已指向 `<bridge>/mcp` 时不动。委派 Codex 的 `state/codex/config.toml` 由 Bridge 每次按白名单重写，
  不能也不应该在那里注册（否则委派回合会递归调用 llm-collab）。在委派会话里运行安装器时，继承来的 `CODEX_HOME`、`CLAUDE_CONFIG_DIR` 若指向 bridge 目录内部会被忽略，改用 `<home>` 下的默认位置。`--no-register` 跳过注册，`--no-bridge` 跳过整个 bridge。
- 回滚 Neon 调度分工（llm-collab `16d66de`）：在独立工作树恢复 `83fa3a5` 的全局规则、env 和 pins，重装、检查并重连。
- 回滚 2026-12-19 不用 Fable（llm-collab `95b59d3`：Roles 策略 L3 Claude 席位改为 Opus；`llm-collab.json` 去掉 `claudeFable`）：
  `pins.json`、`llm-collab.json` 用备份 `.backup/platform/agent-bridge/{pins.json,llm-collab.json}.20261219-no-fable` 恢复（llm-collab 回到
  `7d47174e7a957891e49e8773081413370426dfc1`），`global-CLAUDE.md`、文档用 git 退回，再跑安装器并重连客户端的 llm-collab。
- 回滚 2026-12-13 审查修复（llm-collab `7d47174`：Permissions/GPU 行对 `local` 例外、`models.local` 只许常驻模型、闸门只认命令形式、
  L3 三方投票（Opus 不投、原生 chair 回执不算票）；local-agent-bridge `d205da7`：adapter 停止前先停 run 并等它释放份额、`--resident-only`、
  `--exit-with-parent`）：`pins.json` 恢复为 llm-collab `056976321812d2307e5e0f6dab3f44fc0ff9be02`、local-agent-bridge
  `2ff4a8d339d5137a9945f5c152eca5a047dba316`（备份 `.backup/platform/agent-bridge/pins.json.20261213-review-fixes`），再跑安装器并重连
  客户端的 llm-collab。`local-worker/run` 的改动（忽略 SIGPIPE、先释放后写日志、可打断的等待、只读不起 gpu-share 代理、新参数）向后兼容；
  回到旧 adapter 时它不传新参数。`global-CLAUDE.md`、文档用 git 退回后重跑安装器。
- 回滚 2026-12-13 本地 worker provider + Sonnet 备用 + Fable 平等 + Codex 只做 L3（llm-collab `b3700ea` + `0569763`、local-agent-bridge `8a80ef5` + `2ff4a8d`）：
  `pins.json` 恢复为 llm-collab `499269ac959042408d0bad8d450f7f2e28db9428`、local-agent-bridge `f961b99d6e0595e50482d5e460876a81be9538b3`，
  `llm-collab.env`、`llm-collab.json` 用备份 `.backup/platform/agent-bridge/{pins.json,llm-collab.env,llm-collab.json}.20261213-local-provider`
  恢复（或 git 退回对应 commit），再跑安装器并重连客户端的 llm-collab。`global-CLAUDE.md`、`docs/multi-agent.md` 用 git 退回后重跑安装器。
- 回滚 2026-12-13 Claude `/usage` 新格式解析（local-agent-bridge `f961b99`）：`pins.json` 的 local-agent-bridge 恢复为
  `e5d6013143f9c02807410d6ed00ea486fbbbe85b`（备份 `.backup/platform/agent-bridge/pins.json.20261213-claude-usage-parse`），
  再跑安装器并重连客户端的 llm-collab（旧版读不到新格式，Claude 额度回到 unknown）。
- 回滚 2026-12-13 Codex Astra 角色 + agy 额度采集（llm-collab `b23e669`、`499269a`）：`pins.json` 的 llm-collab 恢复为
  `ca9df3fbc11352fb8683aadba0609d6808dcb569`（备份 `.backup/platform/agent-bridge/pins.json.20261213-astra-agy-quota`），再跑安装器并重连
  客户端的 llm-collab。`global-CLAUDE.md`、`docs/multi-agent.md` 用 git 退回对应 commit 后重跑安装器。
- 回滚 2026-12-04 单任务推理等级（local-agent-bridge `e5d6013`）：`pins.json` 的 local-agent-bridge 恢复为
  `e392e636c54e3768ff8411427ed48a7eb0f1ecad`（备份 `.backup/platform/agent-bridge/pins.json.20261204-effort`），再跑安装器并重连客户端的
  llm-collab。旧版本忽略任务里存的 `reasoningEffort`（回到 env 默认）。
- 回滚 2026-12-01 等待/交接规则（llm-collab `ca9df3f`：跨交接的长任务脱离启动 + 标记文件，交接列出运行中的任务）：
  `pins.json` 的 llm-collab 恢复为 `6049e4753d7b8579690d7cdc4ab3084b846003c5`，再跑安装器并重启客户端的 MCP 服务。
- 回滚 2026-11-30 四项改进（额度沿用、Codex token、steer、验证命令匹配）：`pins.json` 恢复为 llm-collab
  `b7db12892c59160fcd1a02eaa223e7f042a2aa6c`、local-agent-bridge `2a90c3fc517f96c9a059789c4bfc0e17898e7366`（备份
  `.backup/platform/agent-bridge/pins.json.20261130-163858-collab-improve`），再跑安装器并重启客户端的 MCP 服务。
- 回滚 Codex app-server 改动：把 `pins.json` 恢复为 llm-collab `1efbb387ffbd8691901c5396ea8eb83f68be5b82`、
  local-agent-bridge `956654add4deb76ebc0de462836239f94e3e5c1a`（即回到 `codex exec`），再跑安装器并重启客户端的 MCP 服务。
- 回滚：被替换的文件先备份到 `~/llm-serving/.backup/llm-serving/platform/agent-bridge/<文件名>.<时间>-install-agents`。
  恢复旧启动器：`cp -p <备份的 mcp> ~/llm-serving/platform/agent-bridge/mcp`，然后在客户端里重启 MCP 服务。
  安装器不删除旧 wrapper 的 `server.mjs`、`provider.mjs`、`team.mjs`，所以恢复 `mcp` 即完整回到旧版本。

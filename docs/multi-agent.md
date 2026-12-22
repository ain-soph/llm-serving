# 多 agent 分工与恢复

Claude Code、Antigravity 和 Codex 经 MCP `llm-collab` 共享任务、交接和决议。

## 聊天、调度和执行

聊天会话理解需求、向用户汇报并决定走哪条路径。一个执行者能独立交付的小任务可以直接派发，涉及拆分、依赖、跨阶段等待、独立验收或多方商讨的大任务统一交调度器。
每个窗口独占实例、台账和收件箱。一个任务只有一个负责人。调度器分派、跟踪、组织审查和汇总，不写代码、不做研究。执行者不得递归调用 llm-collab。

- 模型、推理强度、顺序、预留线和回切幅度在 `~/llm-serving/platform/agent-bridge/scheduler/routing.json`。实例可在自己的目录用 `routing.json` 覆盖。用 `route_preview` 预览选择，`team_status` 查看聊天和调度建议。默认聊天首选 Opus 5.6，次选 Astra。调度顺序为 Neon → Opus 5.6 → Astra。独审优先用 Opus 5.6，排除作者所在的 provider。禁用 Fable，`allowClaudeFable` 一律为 `false`。
- 聊天直派用 `start_collaboration`，指定 `routeRole` 为 `mechanical`（清单操作、原始输出）或 `simple`（一次完成的小修改）。有项目时传 `instance`。没有本地环境时在实例配置里禁用本地 worker。机械任务不选测、不改阈值、不下结论。测试清单、验收标准和判断交给高阶执行者。
- 大任务用 `sched send` 发给本窗口的实例。小任务扩大时用 `sched escalate <实例> <完整协作ID> "检查点和剩余工作"`，成功后聊天端停止续派。调度器接管原 ID，先查运行状态，禁止重复派发。实例停机时只入队。
- 调度器传 `dispatchBy="scheduler"` 和 `instance`，新任务按需选择 `implementation`（实现、调试、实验）、`research`（研究）、`review`（独审，必传原作者的 `authorProvider`）、`discussion`（多方商讨），也可派两类小任务。不要手填 agents、models、writer 或推理强度。
- 执行每次一位写入者，目标仓库应有 origin，传 workspace、独立 taskBranch、稳定 resumeKey，调度器的 key 以实例名加连字符开头。审查和商讨只读，不跑命令或写文件。聊天和调度身份不投票。按不同 provider 选席，至少两票同意且过半才能定案。记录证据和少数意见。性能争议看基准测试。
- 额度低于要求时按配置向后选。执行者仍服从委派额度门槛，agy 五小时 ≤ 5% 或每周 ≤ 2%，其他提供方任一窗口 ≤ 3%。调度器每轮重选，回切需超过预留加防抖值。全到线时由最后一项继续并告警。换班时停止新派发，保存当前 ID、进程、标记和下一步到台账和交接。已移除的后端不会再被调用。
- 长任务和 gpu-lock 排队用一条后台命令等退出通知，不短间隔轮询（兜底 ≥30 分钟）；
  可能跨交接的长任务（训练、长评测）脱离启动（`nohup` + setsid，顶层拿锁循环和 release trap，结束写标记文件），agent 只用
  一条小 watcher 等标记，`run_in_background` 直接跑任务只限同一 agent 一定等完的短任务（2026-12-01）；
  阶段边界写 checkpoint，上下文约 200k token 时换新 agent 读 checkpoint 接着做（委派回合到约 200k 自己写 checkpoint、以 HANDOFF 结束，不靠自动压缩；见 [bridge README](../platform/agent-bridge/README.md)“省额度规则”）；交接 checkpoint 列出所有还在运行的进程/任务
  （pid、命令、标记文件、gpu-lock 名字），新 agent 接手这些等待，旧 agent 不再拥有任何东西，编排者确认后停掉它。
  同一条等待规则也在生产 `AGENTS.md` 规则 1 和 [gpu-lock.md](gpu-lock.md)（含脱离启动模板）。
- **测试效率**（用户 2026-12-20）：
  1. 互不依赖的测试分组并行跑，在资源门槛内同时使用 2–4 个编译名额（vera20k 用 cargo_run，其他 Rust 仓库用 `cargo_run --slot-only --`），不要逐个串行。
  2. 修改代码后只重跑受影响的测试和对应变异；验收前统一完整跑一次。同一棵树、同一参数已通过的测试不重复跑。
  3. 对照用的基线产物（如 main 的 sim-bench、基线帧哈希）编一次后复用，按提交哈希缓存，不每轮重编。
  4. 汇报写明测试总用时、并行度和重跑原因。
- **等待分级与停放**（用户 2026-12-20，起因：bridge-c0f66ec4 用约 10 秒等编译槽、超时即以 blocked 交接，被立即续接 4 次，
  耗约 2.09M token、零测试）：
  - 编译槽、编译锁、磁盘等待队列以及预计 15–30 分钟以内的等待：在同一回合里、在工具自己的队列里等完（cargo_run 用默认
    `--wait-seconds` 或更长，绝不用很短的超时）。这类等待不算 blocked，不交接。
  - 只有长等待或无上限的等待才停放（HANDOFF `outcome: "blocked"`，写明阻塞项和唤醒信号）：超过 30 分钟的对局批次或训练、
    等外部的人或 PR、等用户决定、缺资源且无预计时间。
  - 停放的任务只在真实唤醒信号（标记文件、进程退出、事件）出现后继续：调度器和 sched 都不得无信号地 `continue_collaboration`，
    更不得在资源类 blocked 交接后立即续接。llm-collab 强制：续接须带 `wakeReason`，交接后 10 分钟内拒绝；Bridge 一出现
    blocked 交接就结束本次运行，不再自动接下一回合。
  - 熔断：连续两次 blocked 交接且无提交（无进展）即停止自动续接，只向用户或主窗口升级一次（sched 发一次 `breaker` 提醒）；
    阻塞解除后续接须同时带 `wakeReason` 和 `resetBreaker: true`。
- 新派发读取路由配置。续接用原协作 ID、原模型和原写入者。详见 [路由和配置示例](../platform/agent-bridge/README.md#角色路由)。
- 注册的 MCP 入口过滤旧版协调者顺序，向执行者转发任务前移除旧角色段落。历史变更表仅用于回溯。

## 安装

`tools/bootstrap.sh` 最后一步会运行 `tools/install_agents.py`（设置 `LLM_SERVING_SKIP_AGENTS=1` 可跳过）。也可以单独运行：

```sh
.venv/bin/python tools/install_agents.py            # 安装或更新
.venv/bin/python tools/install_agents.py --check    # 只报告，不写；有差异时退出码 1
```

- `~/.claude/CLAUDE.md`：规则写在 `BEGIN/END llm-serving agents` 标记块里。文件不存在就新建；已有文件只替换或追加这个块，
  块外的内容保持不变。改动已有文件前先备份到 `~/llm-serving/.backup/.claude/CLAUDE.md.<时间>-install-agents`
  （按家目录下的相对路径存放，`--backup-dir` 可改）。标记不成对时报错，不写。
- 本地 worker：就在仓库的 `platform/agent-bridge/local-worker`，部署时原位使用（报告 `in place`）。装到另一个 home 时建符号链接；
  那里已有目录或指向别处的链接时不动它，只提示。
- 旧版本写入的标记块（BEGIN 行写着 `edit agents/claude-code/global-CLAUDE.md`）同样被识别并替换，不会重复追加。
- `tools/doctor.py` 会报告这两项是否一致（只打印 WARN，不影响部署检查结果）。

本地 worker 的运行状态（`logs/`、`claude-config/` 内容、`codex-home/` 里除 `config.toml` 和 `rules/default.rules`
以外的文件）留在仓库目录里，但被 `platform/agent-bridge/local-worker/.gitignore` 忽略；API key 从部署目录的 `.api_key` 运行时读入，
不进仓库。用法、沙箱和验收结果见 [worker README](../platform/agent-bridge/local-worker/README.md)。

## 恢复链条

| 部分 | 来源 | 新机器上怎么恢复 |
| --- | --- | --- |
| 全局 CLAUDE.md 规则 | 本仓库 `platform/agent-bridge/global-CLAUDE.md` | `tools/bootstrap.sh` 或 `tools/install_agents.py` |
| 本地 worker | 本仓库 `platform/agent-bridge/local-worker/` | 已在原位 |
| gpu-lock、llama-swap 配置、网关、Strata 路由 | 本仓库 `bin/`、`platform/` | clone 到 `~/llm-serving` 即在原位 |
| `.local/serving.env`、Strata 引擎 JSON、LaunchAgent、key | 本仓库模板 + 本机取值 | `tools/bootstrap.sh` 或 `tools/install_serving.py` |
| llm-collab MCP 服务 | [ain-soph/llm-collab](https://github.com/ain-soph/llm-collab)，commit 固定在 `platform/agent-bridge/pins.json` | `tools/install_agents.py`（clone、`npm ci`、注册三个客户端） |
| Bridge 运行时 | [ain-soph/local-agent-bridge](https://github.com/ain-soph/local-agent-bridge)（分支 `serving`），同上固定 | 同上 |
| 启动器、配置、各 provider 的模型 | 本仓库 `platform/agent-bridge/`（就是 bridge 目录） | 已在原位，安装器只设权限 |
| Claude Code / agy / Codex CLI 与登录 | 各自官方安装 | 手动安装并登录 |

模型、开关、Codex 可执行文件的选择、回滚步骤见 [platform/agent-bridge/README.md](../platform/agent-bridge/README.md)。

### 历史实现与回滚记录

以下为改造前各个版本的记录。当前派发以开头的角色说明和 `scheduler/routing.json` 为准。

旧 bridge 目录里手写的 `mcp`、`server.mjs`、`provider.mjs`、`team.mjs` 与已发布的 llm-collab（`src/` 同名文件）逐行对比后，
只剩下表中的差异；每项都在启动器或配置里补齐，不需要改 llm-collab 本身。

| 旧 wrapper 的行为 | 现在由谁提供 |
| --- | --- |
| 策略文本：协调者顺序、分窗口额度交接、VOTE、GPU 行、Permissions 行、Roles 行 | llm-collab `src/server.mjs`，文字相同（`fullControl` 开时带 Permissions 行）；2026-11-21 起另加等待行和上下文行 |
| （新增，2026-11-30）运行中 Codex 回合的纠正：`steer_collaboration`（`turn/steer`，不取消重来）；Codex token 计入 `usage`/`budget.maxTokens`；验证命令匹配先去掉 `/bin/zsh -lc '…'` 包装；llm-collab 在 work 模式转发 `verificationCommands`/`verificationRole`（只记录到 `turns[].metadata.verificationResults`，review 模式拒绝） | fork `src/collaboration-bridge.mjs`、`scripts/collaboration-worker.mjs`、`src/codex-bridge.mjs`；llm-collab `src/server.mjs`、`src/verification.mjs`（细节见 bridge README） |
| 委派回合完全控制（Claude/agy/Codex 去沙箱、去审批；Codex 自 2026-11-30 走 `codex app-server --stdio`，在 JSON-RPC 上改写 sandbox/approval）；`continue_collaboration` 升级为 implement/yolo | llm-collab `src/provider.mjs`、`src/server.mjs`；`llm-collab.json` 的 `fullControl`、`codexYolo`；app-server 适配器在 fork `src/codex-bridge.mjs`（细节见 bridge README） |
| `workspace` 可为任意目录（`BRIDGE_WORKSPACE_ROOT=/`）、`taskBranch` 私有 checkout | llm-collab；`llm-collab.json` 的 `workspaceRoot: "/"` |
| `AGY_MODEL` 作为 Antigravity 默认路由 | llm-collab `src/server.mjs`；值在 `llm-collab.env` |
| `ANTHROPIC_MODEL`、`CLAUDE_CODE_EFFORT_LEVEL`、`BRIDGE_CODEX_MODEL`、`BRIDGE_CODEX_REASONING_EFFORT` | fork（模型策略、`prepare-codex-home`）；llm-collab 原样传递环境；值在 `llm-collab.env` |
| 配额、交接、投票（`team.mjs`）；投票/交接/状态四个本地工具 | llm-collab `src/team.mjs`（Claude/Codex 的配额收集器从 fork 动态加载，agy 的由 llm-collab 自带，2026-12-13 起读 `agy usage --json`）；2026-11-30 起读数失败时沿用上次成功读数直到该窗口重置（`team_status` 的 `source: last-reading`），未知时标 `unknownReason` |
| （新增，2026-12-13）本地 worker 作 provider `local`（L1 执行者；work 写入者时 Claude Sonnet 自动备用，本地明确失败就接手同一检出；review 只参与不投票）；`local` 的 GPU 闸门（独占/`lsw-apply`/换模型/超过空余额度/超过 60 分钟 → 报错“改用 Claude Sonnet”）；`team_status.executors` | fork `src/local-worker*.mjs`、`provider-failover.mjs`（`conversationRoster`）；llm-collab `src/local.mjs`、`src/server.mjs`、`src/team.mjs`；worker 侧 `gpu-share` 代理 `local-worker/lib/gpu_share_broker.py` |
| （新增，2026-12-13）Fable 与 agy/Astra 平等（L3 三方，Opus 不投票）：长期授权（`llm-collab.json` 的 `claudeFable`）自动带 `allowClaudeFable`；Fable 回合按 Fable 周窗口过 3% 闸门；投票时 Claude 席位（Fable，或额度用完时临时顶上的 Opus）只算一票，原生 chair 回执不算票；本地 worker 不受 Permissions/GPU/等待行约束（策略里单列一行），经 llm-collab 只用常驻模型 | llm-collab `src/server.mjs`、`src/team.mjs`、`src/provider.mjs`、`bin/llm-collab.mjs`；fork `src/provider-quota.mjs`（`modelWindows.fable`） |
| （2026-12-19）L3 的 Claude 席位改为 Opus、不再用 Fable：Roles 策略文字和 L3 圆桌指引改写（Opus 席位出方案、互审、投票；主窗口只编排不投票）；`llm-collab.json` 去掉 `claudeFable`（`allowClaudeFable` 功能保留） | llm-collab `src/server.mjs`、`src/team.mjs`（`95b59d3`）；`llm-collab.json` |
| （2026-12-19）Neon 调度、Astra 主力、Opus 简单任务、Sonnet 杂活，停用 local | llm-collab `16d66de`。回滚时在独立工作树恢复 llm-serving `83fa3a5` 的规则、env 和 pins（llm-collab `95b59d3`），重新安装、检查并重连 |
| （2026-12-20）调度器改为有序清单 Neon 20% → Opus 10% → Astra 5%（起因：Astra 调度器单轮重读约 5.9M token，耗 OpenAI 额度）；清单、预留线和每项启动命令是数据（`scheduler/config.json`），sched 每轮、`team_status` 每次调用重读；`llm-collab --quota` / `sched quota --json` 输出同一判断；停放规则：续接须 `wakeReason`、10 分钟内拒绝、连续两次 blocked 无提交熔断（llm-collab `768f251` `src/park.mjs`），Bridge 遇 blocked 交接即结束运行（local-agent-bridge `255ab0d`），sched 标注 PARKED / CIRCUIT BREAKER 并发一次 `breaker` 提醒 | llm-collab `5a689e6`（`src/team.mjs` `schedulerChoice`、`src/quota-cli.mjs`、`bin/llm-collab.mjs` 的 `scheduler` 键和 `--quota`）；llm-serving `platform/agent-bridge/scheduler/`、`llm-collab.json`、`mcp`（转发参数）。回滚：在独立工作树恢复 llm-serving `a542cfc` 的这些文件和 pins（llm-collab `162ab30`），重新安装、检查、重连，并 `sched stop/start` 各实例 |
| `BRIDGE_LLM_COLLAB_CODEX`：Gatekeeper 卡住时改用 daemon 的 Codex 副本 | `codex-select`（`llm-collab.json` 的 `providers.codex`），每次启动时自动检测 |
| provider 写死 `/opt/homebrew/bin/{claude,agy,codex}`；`PATH` 写死 | 启动器设固定 `PATH`（Homebrew、`~/.local/bin`、系统目录），provider 按名字查找 |
| 私有 Node（`runtime/node`） | 启动器优先用它，否则用安装时的 node 或 Homebrew `node`（`Brewfile`） |
| state、委派 Codex home 在 `state/`、`state/codex/`；`umask 077`；`KEEP_MODELS_WARM=0`；cwd 固定 | llm-collab `bin/llm-collab.mjs`；`stateDirectory: "./state"`，原有 state 直接沿用 |
| `workspace_status` 读 `../../logs/health/STATUS` | `productionRoot: "../.."`；文件缺失时 llm-collab 返回 `null`（旧版会报错） |
| 生产切换说明里点名 `gpu-lock`、`memguard`、`lsw-apply` | llm-collab 改为“按该部署自己的操作规程”；这些规程本来就写在生产目录的 `AGENTS.md`，GPU 行也指向它。接受此文字差异 |

本地 worker 依赖的 `gpu-lock`、llama-swap 配置（读模型 ID、`capacities.gpu`、常驻列表）、`.venv`（PyYAML）和 llama-swap key
都在部署目录 `~/llm-serving`（即本仓库）；本机取值和 key 由 `tools/install_serving.py`（bootstrap 最后一步）生成，见
[serving-restore.md](serving-restore.md)。GPU 锁规则见 [gpu-lock.md](gpu-lock.md)：worker 在常驻模型上用 1 MB 的
`--uses-resident` 份额（不重复记账常驻模型的 51000 MB，期间挡住独占请求、禁止闲置换出），其他模型按其
`capacities.gpu` 用 `--via-swap` 份额。缺 key 时 worker 以退出码 3 停下，缺 `gpu-lock` 时按 GPU 忙以 75 退出。

## Mac mini 实例（2026-11-30 起）

Mac mini（arm64，16 GB）上有一套独立的 llm-collab，三个 CLI 都在 Mac mini 本机运行。

- 安装方式：`git clone https://github.com/ain-soph/llm-serving ~/llm-serving`，然后
  `cd ~/llm-serving && uv run --no-project --python 3.12 python tools/install_agents.py --no-worker`。系统 Python 只有 3.9，
  安装器需要 3.11+（`tomllib`），所以用 Homebrew 的 `uv` 提供 Python，不建 `.venv`。bridge 运行需要的文件
  （`mcp`、`codex-select`、`llm-collab.json`、`llm-collab.env`、`pins.json`）都在仓库里跟踪，不从 Studio 拷任何文件
  （`state/`、key、token 都不拷）。Node、claude、codex、agy 用 Homebrew 版本，各自在 Mac mini 上登录。
- 与 Studio 的区别：
  - 账本分开：`platform/agent-bridge/state/` 是本机的，两台机器互相看不到对方的任务、交接和决议；
  - 没有 GPU 队列（gpu-lock、memguard）和本地 worker，所以用 `--no-worker`（不加也只报 `in place`，不建链接）；
  - `~/llm-serving` 只是 clone，不是线上，`workspace_status` 的 `health` 为 `null`（没有 `logs/health/STATUS`）；
  - `team_status` 里 antigravity 的额度来自 `agy usage --json`（2026-12-13 起，llm-collab `499269a`；Mac mini 要 pull 并重装后才有）；
    读不到时是 `unknown`，不代表没登录。要确认 agy 登录，可以跑不花额度的 `agy models` 或 `agy usage`。
- Mac mini 的 `~/.claude/CLAUDE.md` 受管块之后有手工说明，安装器不会改动。以下为历史记录，旧分工已由上表取代：
  gpu-lock、GPU 阶段等待、本地 worker 在这里不适用，L1 杂活直接交给 Claude Sonnet（不用 `agents: ["local"]`），Codex（Astra）只做 L3
  （2026-12-13 改写，旧版写的是“L1 杂活交给 Codex”；改前的文件备份在 Mac mini 的
  `~/.backup-llm-collab-20261130/CLAUDE.md.20261213-l1-sonnet`）；`~/llm-serving` 只是 clone；账本独立；
  Mac mini 的服务（docker、SWAG 等）和 SWAG 配置改动仍要先问用户。
- 更新：在 Mac mini 上 `cd ~/llm-serving && git pull --ff-only`，再跑上面的安装命令（加 `--check` 只检查），
  然后在各客户端重启 llm-collab MCP。
- 首次安装前，客户端配置备份在 Mac mini 的 `~/.backup-llm-collab-20261130/`（`.claude.json`、`.claude/settings.json`、
  `.codex/config.toml`、`.gemini/config/`），安装器的备份也放在那里（`--backup-dir`）。回滚：`claude mcp remove llm-collab -s user`、
  `codex mcp remove llm-collab`、`agy mcp remove llm-collab`，再删掉 CLAUDE.md 里的受管块和本机说明。

## Rust 编译（用户 2026-12-20）

所有 Rust 编译（build/test/check/clippy，任何仓库、任何 target 包括 wasm32）一律经 `~/workspace/vera-tools/cargo_run`（vera20k）或 `cargo_run --slot-only --`（其他仓库）；不得直接调用 cargo/rustc 编译，不得设 VERA20K_BUILD_SLOTS=1 或很短的 --wait-seconds；优先级按 README 分级（1 上游 PR 验证、2 用户在等/关键路径、3 常规、4 测量批次、5 诊断）。

## CPU 并行（用户多次强调）

用户 2026-12-02、2026-12-20 多次要求「能并行的尽量并行」「CPU 核可以全部用上」（Mac Studio 30 核：sim_run 28 个对局名额，cargo_run 5 个编译名额）。
1. 互不依赖的对局、批次、A/B 对照、双跑和多图验收一次全部提交给 `sim_run`（它自己按名额排队），不逐个跑。
2. 互不依赖的测试分组、探针和负载梯度各档同时跑。
3. 编译用满空闲的 cargo_run 名额（如 Windows 与 macOS 两个 target、互不依赖的 crate 测试同时提交）。
4. 只有真实的数据依赖才串行，并在汇报里写明原因。
5. 跑过任务的汇报或 HANDOFF 写明总墙钟时间、任务数、峰值和平均并发度。
6. 简便做法：`par-run -f jobs.txt`（每行一条 shell 命令）或 `par-run '命令1' '命令2' …`，默认全部同时启动，日志和退出码写进输出目录，
   最后打印墙钟、任务数、峰值并发和失败数；任一失败则退出码非 0。超过 30 分钟的批次脱离启动并加 `--marker 文件`。
7. 检查：`par-audit <协作 ID>` 按 ext.log（cargo_run）和 sim-jobs.log（sim_run）统计该协作工作区里的任务，给出
   `PARALLEL ok` 或 `SERIAL`。调度器在 READY 里附上结论；SERIAL 的结果不按原样验收，下次续接时要求执行者把剩余的跑法改为并行或重跑，并记入台账。
8. 排队按任务（用户 2026-12-20）：同一优先级内，一个任务的对局和编译一起做，最早的任务先做完。有效优先级 = 优先级 × 100 + min(任务序号, 99)，序号是该任务在这一档活跃任务里按首次到达的名次（不是计数，老任务做完后往下挪；空闲 20 分钟后再来算新任务）。能设就设 `VERA20K_TASK=<协作 ID 或任务名>`，一个任务的整批对局/编译一次提交。

## 窗口与调度器实例

大任务启用自己的实例。角色表、派发规则、等待与停放、Rust 编译、CPU 并行规则在任何派发
agent 的场合都适用。在已配置 llm-collab 的机器上，每个这样的窗口选一个新的小写实例名，替换下例的 window-a。绝不共享实例、会话或子任务。项目文件写明范围、路径和约束。

```sh
sched=~/llm-serving/platform/agent-bridge/scheduler/sched
"$sched" init window-a --project-brief ./project.md
"$sched" start window-a
"$sched" send window-a "请按项目说明开始调度"
"$sched" watch window-a
```

将最后一条作为单独的后台命令运行，每次收到未读提醒后重新挂起。也可用 `send window-a --file request.md`。用 `status window-a` 查看状态，`stop window-a` 请求安全退出。台账、收件箱、回复和日志在 `~/.local/state/llm-scheduler/window-a/`。迁移见仓库的 `platform/agent-bridge/scheduler/MIGRATING.md`。

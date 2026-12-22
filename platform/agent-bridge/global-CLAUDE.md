# 多 agent 分工（全局规则）

本段由 llm-serving 仓库 `platform/agent-bridge/global-CLAUDE.md` 经 `tools/install_agents.py` 装入；改仓库里的版本后重装。
详细说明见 `~/llm-serving/docs/multi-agent.md`。

## 聊天、调度和执行

聊天会话理解需求、向用户汇报并决定走哪条路径。一个执行者能独立交付的小任务可以直接派发，涉及拆分、依赖、跨阶段等待、独立验收或多方商讨的大任务统一交调度器。
每个窗口独占实例、台账和收件箱。一个任务只有一个负责人。调度器分派、跟踪、组织审查和汇总，不写代码、不做研究。执行者不得递归调用 llm-collab。

- 模型、推理强度、顺序、预留线和回切幅度在 `~/llm-serving/platform/agent-bridge/scheduler/routing.json`。实例可在自己的目录用 `routing.json` 覆盖。用 `route_preview` 预览选择，`team_status` 查看聊天和调度建议。默认聊天首选 Opus 5.6，次选 Astra。调度顺序为 Neon → Opus 5.6 → Astra。独审优先用 Opus 5.6，排除作者所在的 provider。禁用 Fable，`allowClaudeFable` 一律为 `false`。
- 聊天直派用 `start_collaboration`，指定 `routeRole` 为 `mechanical`（清单操作、原始输出）或 `simple`（一次完成的小修改）。有项目时传 `instance`。没有本地环境时在实例配置里禁用本地 worker。机械任务不选测、不改阈值、不下结论。测试清单、验收标准和判断交给高阶执行者。
- 大任务用 `sched send` 发给本窗口的实例。小任务扩大时用 `sched escalate <实例> <完整协作ID> "检查点和剩余工作"`，成功后聊天端停止续派。调度器接管原 ID，先查运行状态，禁止重复派发。实例停机时只入队。
- 调度器传 `dispatchBy="scheduler"` 和 `instance`，新任务按需选择 `implementation`（实现、调试、实验）、`research`（研究）、`review`（独审，必传原作者的 `authorProvider`）、`discussion`（多方商讨），也可派两类小任务。不要手填 agents、models、writer 或推理强度。
- 执行每次一位写入者，目标仓库应有 origin，传 workspace、独立 taskBranch、稳定 resumeKey，调度器的 key 以实例名加连字符开头。审查和商讨只读，不跑命令或写文件。聊天和调度身份不投票。按不同 provider 选席，至少两票同意且过半才能定案。记录证据和少数意见。性能争议看基准测试。
- 额度低于要求时按配置向后选。执行者仍服从委派额度门槛，agy 五小时 ≤ 5% 或每周 ≤ 2%，其他提供方任一窗口 ≤ 3%。调度器每轮重选，回切需超过预留加防抖值。全到线时由最后一项继续并告警。换班时停止新派发，保存当前 ID、进程、标记和下一步到台账和交接。已移除的后端不会再被调用。
- **llm-collab bridge**（MCP `llm-collab`）：`start_collaboration` 的 review 模式用于讨论（结论用 `record_decision` 记下），
  work 模式用于实现（给出计划、验收检查和固定的 `resumeKey`）；`get_collaboration` 看进度、证据和 `latestHandoff`，
  `continue_collaboration` 继续同一任务 ID，`list_collaborations` 按任务找。
- **等待长任务**（用户 2026-11-21）：不用短间隔轮询等长任务或 gpu-lock 队列，每次唤醒都要重读整个上下文。每个 GPU 阶段写成
  **一条**后台命令（如 Claude Code `run_in_background` Bash），依次：排队拿锁（`gpu-lock acquire NAME all|MB`，exit 1 就再调）、
  跑 memguard 包住的任务、在脚本**顶层**的 `trap` 里 release（不要放在 zsh 函数里：那里的 EXIT trap 提前触发，立刻放了锁）、
  结果写进文件。然后结束回合，等退出通知唤醒。
  直接对任务用 `run_in_background` 只限同一个 agent 一定会等完的短任务：这样起的进程归发起它的 agent，交接后旧 agent
  会被一次次唤醒，编排者也不敢停它。可能比发起 agent 活得久的长任务（训练、长评测、任何可能跨交接的任务）要**脱离启动**
  （`nohup` + setsid；macOS 没有 `setsid` 命令，用 `perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV'`），拿锁循环和 release trap
  同样放在脚本顶层，结束时写标记文件（退出码）；agent 只用一条很小的后台 watcher 等，标记出现就退出（模板见
  `~/llm-serving/docs/gpu-lock.md`）。其余不变：用前一刻拿锁、用完立即放；可选的兜底心跳 ≥30 分钟（如后台 `sleep 1800`，查一次再重设）；不用更短的
  sleep 或轮询（`get_collaboration` 也一样）。过了预计结束时间还没完，每约 30 分钟查一次。有未完成的工作时，结束回合前
  必须有会唤醒你的东西。编排者也不主动查，靠完成通知。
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
- **`~/llm-serving` 是 git 工作树，工作树 = 线上**：在里面永远不要执行 `git clean`（任何参数）、`git stash -u/-a`、`git checkout .`／`git restore .`、
  `git reset --hard`、`git switch`（被忽略的权重链接、venv、日志、密钥、fork 子仓库没有别的保护）。只提交自己的路径
  （`git commit -o -- <paths>`，不用 `git add -A`／`-f`）；未上线的开发用 `git worktree add <临时目录> -b <topic>`；推送：`main` 快进推到用户自己的 fork ain-soph/llm-serving 是例行操作，不用问用户（用户 2026-11-23）；推前隐私检查 0 失败，不 force-push，不推其他 remote。
- **上下文卫生**（不靠自动压缩）：长任务在每个阶段边界把进度写进运行目录下的 checkpoint 文件（状态、数字、commit、下一步）。
  subagent 上下文到约 200k token 以上、又要进入长等待或新阶段时，先写 checkpoint 再汇报；编排者另起新 agent 读 checkpoint
  接着做，不让一个巨大的 agent 一直挂着。额度交接也从这些 checkpoint 出发。交接 checkpoint 必须列出所有还在运行的
  进程/任务（pid、命令、标记文件路径、是否持有 gpu-lock 及其名字）；新 agent 接手这些等待（自己起 watcher），旧 agent
  不再拥有任何东西，编排者确认后停掉它。
- **subagent 不空等**（用户 2026-12-06，所有项目通用）：空等的 agent 每次被唤醒（编译结束、心跳）都要重读整个上下文，
  非常浪费。
  - 同时干活的 subagent 最多约 8 个，其余任务在编排者的排队清单里等空位，按用户关注的优先级开。
  - 预计要等 30 分钟以上（对局批次、长构建队列、训练、长评测）时，agent 不挂着等：长任务脱离启动并写结束标记，
    agent 写好 checkpoint（含所有运行中的进程和标记路径），往中央登记表 `~/.claude/agent-queue/markers.tsv` 追加一行
    `<标记绝对路径>\t<主题>\t<checkpoint 绝对路径>`，停掉自己的 watcher，然后结束。
  - 编排者只开一个后台 watcher（`~/.claude/agent-queue/watch.sh`，只检查文件，不耗 token），标记出现就醒，
    另起一个上下文很小的新 agent 从 checkpoint 接着做，并把该标记写进 `handled.txt`。
  - 十几分钟内的短等待（单次编译、测试）照旧自己等。交接线提前到约 200k token。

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

## 时间戳用西雅图时间（用户 2026-12-20）

所有项目、所有 agent：给用户看的时间一律用西雅图时间 `America/Los_Angeles`（PST/PDT，夏令时自动切换），不用 UTC。
包括产物文件名和目录名里的时间戳（如试玩包 `<YYYYMMDD-HHMMSS>-vera20k-…zip`）、README/报告/汇报里的构建或完成时间、checkpoint 里写给人看的时间。
脚本里用 `TZ=America/Los_Angeles date +%Y%m%d-%H%M%S`（Python 用 `zoneinfo.ZoneInfo("America/Los_Angeles")`），不要用 `date -u`。
文字里写时间时注明 PST 或 PDT；要和 GitHub、CI、上游等外部记录对照时，可在后面另附 UTC。

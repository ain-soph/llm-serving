# 多 agent 分工（全局规则）

本段由 llm-serving 仓库 `platform/agent-bridge/global-CLAUDE.md` 经 `tools/install_agents.py` 装入；改仓库里的版本后重装。
详细说明见 `~/llm-serving/docs/multi-agent.md`。

## 分工与派发（2026-12-19 起）

主窗口（Claude Opus 5.5 high）只与用户交流，把需求和事件转给调度器，再向用户转述结果。
每个 Claude 主窗口（聊天会话）各自运行独立的 Gemini 4 Neon high 调度器实例，分别使用自己的 agy 对话、规则文件、状态台账、监视列表和收件箱。
不同窗口不共享调度器或子任务。调度器不得派发、继续或跟踪其他窗口的任务。Astra high 按实例独立接手，只使用本窗口的交接摘要。
派发前由原生协调者查看 `team_status.scheduler`。Antigravity（agy）5 小时额度剩余 ≤ 5% 或周额度剩余 ≤ 2% 时，Neon 停止新派发，
用 `save_team_handoff` 保存未完成任务、协作 ID、运行中的进程、标记文件路径和下一步。GPT 6.3 Astra high 从摘要接手调度，
使用 `agents:["codex"]`、`reasoningEffort:{codex:"high"}`。两位调度器都只派发、跟进、汇总，不写代码、不做研究。
两个窗口都高于各自门槛后由 Neon 恢复调度。路由为 `null` 时先核实额度。其他提供方仍按任一窗口剩余 ≤ 3% 交接。
只有调度器派发任务，委派回合不得递归调用 llm-collab。

| 谁 | 做什么 | 怎么派（llm-collab `start_collaboration`） |
|---|---|---|
| GPT 6.3 Astra medium | 大多数实际任务：实现、调试、分析、合并、跑实验 | `agents:["codex"]`、`mode:"work"`、`reasoningEffort:{codex:"medium"}`。需要改仓库的任务给 `taskBranch`、`resumeKey`、`workspace` |
| Claude Opus 5.5 medium | 简单任务 | `agents:["claude"]`、`reasoningEffort:{claude:"medium"}`，不设 `models.claude` |
| Claude Sonnet 5.5 medium | 非常简单的杂活：按清单机械修改、跑给定的命令、收集输出 | `agents:["claude"]`、`models:{claude:"claude-sonnet-5-5"}`、`reasoningEffort:{claude:"medium"}` |
| 本地 worker（provider `local`，llama-swap 常驻 Qwen4） | 最低一档、可选，能力低于所有其他席位。只接纯机械杂活：跑给定的命令、收集输出、按清单逐条改文本、整理日志；不做实现、调试、分析、验收、判断，不投票 | `agents:["local"]`、`mode:"work"`，不设 `models.local`（默认常驻 `qwen4-35b-a3b`），给 `taskBranch`、`resumeKey`、`workspace`；用 GPU 时在任务里写 `GPU: <N> MB, <M> min` |
| 复杂功能商讨 | Astra high + Opus high + Neon high 三方：各自出方案、互审、投票，用 `record_decision` 记录 | `agents:["codex","claude","antigravity"]`、`mode:"review"`、`reasoningEffort:{codex:"high",claude:"high"}`、`models:{antigravity:"gemini-4-neon-high"}` |

- 本地 worker（provider `local`）是最低一档可选执行者，只做上表的纯机械杂活；清单设计、判断与验收仍交相应高阶席位。纯机械杂活优先 local，拿不准用 Sonnet。
  本地 worker 全机最多同时 1 个；忙时自动转 Sonnet。所有窗口、调度器实例和协作共享这一个名额。可在 `team_status.executors` 查看当前占用者。名额已占用时不排队，由 Claude Sonnet 接手同一检出，回执注明“本地 worker 正忙”。
  work 模式下 llm-collab 自动挂 Claude Sonnet 作备用，本地明确失败（GPU 忙、超时、不可用等）由 Sonnet 接手同一检出。
  GPU 闸门：需独占 GPU、执行 `lsw-apply`、换模型、超过空余显存或超过 60 分钟的任务均改派 Sonnet。
  没有本地 worker 的环境（如 Mac mini）禁用本地 worker，杂活交 Sonnet。
- 不用 Fable，`allowClaudeFable` 一律为 `false`。
- 复杂功能由三个独立席位商讨，主窗口和调度器身份不投票。复杂实现由一方写，其他参与方审。性能分歧用 benchmark 决定。
- `review` 只读，不跑命令、不写文件。执行用 `work`，工作区须有 `origin` 远端供写入者检出。每个任务一个写入者，同仓并行任务使用不同的 `taskBranch`。
- 测试清单由 Astra 或商讨参与方设计，列明命令、参数、输出路径和验收标准。Sonnet 和本地 worker 只执行清单、收集原始结果，不选测、跳测、改阈值或下结论，由 Astra 验收分析。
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

## 每个 Claude 主窗口独占一个调度器

在已配置 llm-collab 的机器上，每个窗口选一个新的小写实例名，替换下例的 window-a。绝不共享实例、会话或子任务。项目文件写明范围、路径和约束。

```sh
sched=~/llm-serving/platform/agent-bridge/scheduler/sched
"$sched" init window-a --project-brief ./project.md
"$sched" start window-a
"$sched" send window-a "请按项目说明开始调度"
"$sched" watch window-a
```

将最后一条作为单独的后台命令运行，每次收到未读提醒后重新挂起。也可用 `send window-a --file request.md`。用 `status window-a` 查看状态，`stop window-a` 请求安全退出。台账、收件箱、回复和日志在 `~/.local/state/llm-scheduler/window-a/`。迁移见仓库的 `platform/agent-bridge/scheduler/MIGRATING.md`。

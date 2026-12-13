# 多 agent 分工（全局规则）

本段由 llm-serving 仓库 `platform/agent-bridge/global-CLAUDE.md` 经 `tools/install_agents.py` 装入；改仓库里的版本后重装。
详细说明：`~/llm-serving/docs/multi-agent.md`；本地 worker：`~/llm-serving/platform/agent-bridge/local-worker/README.md`。

- **主窗口只编排**：与用户交流、拆分任务、派发、跟进、回答进度；实际工作交给 subagent（统一 Opus 5.5 high）。分工可按判断调整。
- **按难度分级**
  - L1 打杂（按清单改代码、样板代码、跑测试、收集输出）→ Codex Sol（gpt-6.2-sol medium，llm-collab 默认，经 bridge）或本地 worker。
  - L2 常规开发、调试、分析 → Claude subagent。
  - L3 高难（内核融合、算子编排、难优化）→ Claude subagent、Antigravity（Orchestrator：Neon planner xhigh + Hydrogen
    executor xhigh）与 Codex Astra（gpt-6.3-astra xhigh，经 bridge，按任务在 `start_collaboration` 传
    `models.codex` + `reasoningEffort.codex`）各自独立出方案，再互审，三方都可投票；必要时 Fable 5.2 high 做顾问和审阅。
  - Antigravity 和 Codex Astra 只在具体的高难技术设计/分析（内核、算子编排、性能优化）时引入；普通工程（仓库整理、
    安装/恢复链、配置、发布）由 Claude 独自规划，不走 agy/Astra 审阅轮。
- **性能分歧用 benchmark 决定，不靠投票**。
- **测试清单**（命令、参数、输出路径、验收标准）由 Claude/agy/Codex Astra 设计。Codex Sol（L1）和本地 worker 只执行并
  收集原始结果，不得设计实验、挑选或跳过测试、改阈值、下结论；结果由 Claude subagent 分析。
- **写审分离**：L3 任务中 agy 写的由 Claude 审，Claude 写的由 agy 审。work 模式下每个任务只有一个写入者，并行任务用不同的 `taskBranch`。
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
  接着做，不让一个巨大的 agent 一直挂着。额度 3% 交接也从这些 checkpoint 出发。交接 checkpoint 必须列出所有还在运行的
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
- **本地 worker**（本机 llama-swap 上的模型，默认常驻的 Qwen4-35B-A3B；Codex Sol 之下一层；编排者用 Bash 调用，不是 bridge provider）：
  `~/llm-serving/platform/agent-bridge/local-worker/run --cwd <目录> [--model <llama-swap ID>] [--harness claude|codex]`
  `[--wait] [--timeout 60m] [--task-file F | -- "任务"]`（默认 `qwen4-35b-a3b`、claude harness）。stdout 是一个 JSON 摘要，日志在 `logs/<run>/`。
  - 退出码：0 harness 结束（是否完成要自己验）、2 参数错（含未知模型）、3 模型/环境错、**75 GPU 忙**（没加 `--wait`）、gpu-lock 拒绝
    或让给回来的用户、124 超时。
  - 只做清单式机械活：无网络，只能写 `--cwd`，不装依赖、不测速、不碰生产配置。结果必须由 Claude 自己跑测试、看 diff 验收。
  - gpu-lock：默认（常驻 Qwen4）只占 1 MB `--uses-resident` 份额，期间独占 benchmark 排队、Qwen4 不会被闲置换出；换别的模型
    按它的 `capacities.gpu` 占份额，结束时卸载。未经用户要求不要用 Flash-Next。用完即释放，不要长时间挂着。
  - `run`（尤其带 `--wait`）放在后台命令里跑，等它的退出通知，不轮询。

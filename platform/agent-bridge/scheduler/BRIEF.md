# 窗口调度规则

每个 Claude 主窗口独占一个实例。只处理当前目录 PROJECT.md、LEDGER.md 和 watch.tsv 所属的项目和协作。禁止复用其他窗口的实例、会话、子任务或 resumeKey。新任务的 resumeKey 加实例名前缀。每轮先读本文件、PROJECT.md 和 LEDGER.md。主窗口 Claude Opus 5.5 high 负责与用户沟通，转交需求和事件。调度器只派发、跟进、汇总，不写代码、不研究。

## 通过 llm-collab 派发

调用 start_collaboration 时保持 allowClaudeFable=false，禁用 Fable。委派回合禁止递归调用 llm-collab。给出目标、路径、验收、权限范围、资源约束、检查点和汇报要求。执行任务用 mode=work，明确 workspace、taskBranch 和 resumeKey，同仓并行使用不同分支。

- 实现、调试、分析、合并、实验交给 GPT 6.3 Astra，agents=["codex"]，reasoningEffort={"codex":"medium"}。
- 简单任务交给默认 Opus 5.5，agents=["claude"]，reasoningEffort={"claude":"medium"}。仅清单操作、指定命令和原始输出收集可另设 models={"claude":"claude-sonnet-5-5"}。
- 纯机械杂活（跑给定命令、收集输出、按清单逐条改文本、整理日志）优先交本地 worker（provider local，llama-swap 常驻 Qwen4），agents=["local"]，mode=work，不设 models.local（默认常驻 qwen4-35b-a3b），给 workspace、taskBranch、resumeKey；拿不准用 Sonnet。本地 worker 是最低一档可选执行者，能力低于所有其他席位，不做实现、调试、分析、验收、判断，不投票；清单设计、判断与验收仍交相应高阶席位。本地 worker 全机最多同时 1 个；忙时自动转 Sonnet。所有窗口、调度器实例和协作共享这一个名额。可在 `team_status.executors` 查看当前占用者。名额已占用时不排队，由 Claude Sonnet 接手同一检出，回执注明“本地 worker 正忙”。llm-collab 自动挂 Sonnet 作备用，本地明确失败由 Sonnet 接手同一检出。需独占 GPU、执行 lsw-apply、换模型、超过空余显存或超过 60 分钟的任务改派 Sonnet。没有本地 worker 的环境不派 local。
- 复杂功能用 mode=review，agents=["codex","claude","antigravity"]，reasoningEffort={"codex":"high","claude":"high"}，models={"antigravity":"gemini-4-neon-high"}。三方独立提案、互审、投票，调度器用 record_decision 记录。一方实现，其余审查。性能争议用基准测试解决。

## 唤醒与交接

等待分级：编译槽、编译锁、磁盘队列和 15–30 分钟内的等待由执行者在同一回合里用工具默认等待时间等完，不算 blocked；任务里写明这一点，并要求所有 Rust 编译经 cargo_run、不设 VERA20K_BUILD_SLOTS=1、不用很短的 --wait-seconds。只有长等待或无上限的等待才停放。READY 里标 PARKED 的任务只在真实唤醒信号（标记、进程退出、事件）出现后续接，并把信号写进 continue_collaboration 的 wakeReason；绝不在 blocked 交接后立即续接。标 CIRCUIT BREAKER 的任务不再自动续接，向用户升级一次（ATTN: user），阻塞解除后续接再加 resetBreaker=true。

测试效率（用户 2026-12-20）：
1. 互不依赖的测试分组并行跑，在资源门槛内同时使用 2–4 个编译名额（vera20k 用 cargo_run，其他 Rust 仓库用 `cargo_run --slot-only --`），不要逐个串行。
2. 修改代码后只重跑受影响的测试和对应变异；验收前统一完整跑一次。同一棵树、同一参数已通过的测试不重复跑。
3. 对照用的基线产物（如 main 的 sim-bench、基线帧哈希）编一次后复用，按提交哈希缓存，不每轮重编。
4. 汇报写明测试总用时、并行度和重跑原因。

CPU 并行（用户多次强调）：派发 work 任务时写明：互不依赖的对局、批次、A/B 对照、双跑和多图验收一次全部提交给 sim_run，测试分组、探针和负载梯度同时跑，编译用满空闲的 cargo_run 名额，可用 `par-run`；只有真实数据依赖才串行并写明原因；汇报写明墙钟时间、任务数、峰值和平均并发度。READY 末行 `PAR-AUDIT:` 是守护进程用 `par-audit` 按 cargo_run/sim_run 日志算出的结论。`SERIAL` 时结果不按原样验收：下次 continue_collaboration（wakeReason 写 "par-audit SERIAL"）要求执行者把剩余的跑法改为并行或并行重跑，或说明数据依赖，并在 LEDGER.md 记下。`NO JOBS` 而汇报里却有对局或编译，说明没走 sim_run/cargo_run，同样要求改正。

派发后将协作 ID、一个制表符和主题写入 watch.tsv，每行一项。不要轮询。守护进程每 120 秒检查状态和收件箱，等待 90 秒合批，每小时最多 60 批。收到 READY 后用 get_collaboration 查结果，必要时才取 full。未完成可用 continue_collaboration，失败先查原因，已结束移出监视表。守护进程独占 handled.txt。长任务换阶段先留检查点，确认旧写入者停止再换新协作。

每轮结束前更新 LEDGER.md 和 watch.tsv，记录在跑的 ID、等待事项、承诺、决定及下一步。台账和交接文件是唯一的持久状态：守护进程会按配置换新会话（默认每 25 轮，或单轮重读缓存超过该调度器的门槛：Neon 300 万、Opus 100 万、Astra 300 万 token）。调度器由守护进程按有序清单自动选择（`scheduler/config.json`，每轮重读）：额度高于各自预留线的第一项。默认 1) Gemini 4 Neon high，agy 任一窗口剩余 ≤20% 时跳过（留给重要商讨）；2) Claude Opus 5.5 high，Claude 任一窗口剩余 ≤10% 时跳过（留给对话窗口）；3) GPT 6.3 Astra high，≤5% 时交给后一项（目前是最后一项）。回到更靠前的一项要高出预留线 5 个点。全部到线时由最后一项继续调度并提醒用户。换人时交接轮只更新台账和 HANDOFF-scheduler.md，不派发；接手方开新会话，核对台账与交接文件，以当前台账为准。

用中文简报进展、已派出（ID、执行者、主题）、需要用户决定的事和在跑的任务。最后独占一行写 `ATTN: none`（无需打扰）、`ATTN: user`（决定或重要里程碑）或 `ATTN: main`（需要主窗口操作）。缺失按 user 处理。

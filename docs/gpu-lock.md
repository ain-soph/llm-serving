# GPU 锁（gpu-lock）使用规则

几个 agent 同时在一台 Mac 上工作时，用 `~/llm-serving/bin/gpu-lock` 按显存预约共享 GPU。脚本就是本仓库的
[`bin/gpu-lock`](../bin/gpu-lock)（仓库即部署目录，见 [serving-restore.md](serving-restore.md)）。本页是部署目录 `AGENTS.md` 中规则 1（gpu-lock v2）的公开版；规则正文以
生产 `AGENTS.md` 为准，两边改动要同步。

## 规则 1：GPU 锁 = 显存预约

**什么时候需要**：加载约 2 GB 以上的模型（直接加载或经 llama-swap）、跑 benchmark、暂停/恢复/重启 llama-swap、应用
llama-swap 配置改动。调研、下载、编译、写文件和只用 CPU 的转换不需要。多个 agent 可以**同时**持有份额，只要预约总和
不超过池大小（`bin/gpu-pool` 计算：`iogpu.wired_limit_mb` 减去系统基线和常驻模型）。

- **加入**：`gpu-lock acquire NAME MB`（每次调用最多等约 9 分钟）或 `gpu-lock try NAME MB`（exit 0 = 拿到份额，1 = 仍在排队）。
  **MB = 本次会话要加载的全部内容实测的 GPU wired 峰值 + 余量**（与 llama-swap `capacities.gpu` 同一规则；例如小 ASR
  模型 3000–6000，Flash-Next 67000–76000）。不知道就先用独占份额测一次。不得加载超过所申报的量；用新 MB 再次
  `acquire NAME MB` 可调整：缩小总能成功，扩大只能用空闲额度。
- **预计用时**：提交时可加 `--eta-min MINUTES`，填写本次 GPU 会话预计占用的整数分钟数。例如
  `gpu-lock acquire eval 8000 --eta-min 25`。拿到份额后才开始倒计时。可用
  `gpu-lock heartbeat eval --eta-min 10` 更新为从现在起预计还要 10 分钟。预计用时供 agent 安排工作参考，调度继续按显存和队列规则执行。
- **不写 MB（或 `all`）= 独占**整个池。**凡是要报告的速度测量都必须独占**（decode/prefill tok/s、吞吐、延迟、TTFT、ASR
  实时率、图像/视频渲染时间）：共享 GPU 和内存带宽的邻居会扭曲结果。持有较小份额时先扩到整个池
  （`gpu-lock acquire NAME all`）。`lsw-apply` 也要求独占。质量评测、功能检查可以共享；共享时测得的速度不得写进报告。
- **优先级与回填**。提交时用 `--priority low|normal|high`，默认 `normal`。每累计 30 分钟升一档，最高到 `high`。
  先按有效优先级，再按原始入队顺序。每张票据的等待加成单独计时。任务靠等待升档并获得份额（即越过了按基础优先级本应排在
  它前面的票据：更高档的，或同档更早入队的）后，只扣它实际用掉的档数（每档 30 分钟），扣给排在它后面、基础优先级与它相同、
  比它晚入队且有效档位仍低于它的票据，最低扣到零。加成只靠票据自己等待增长：已经到同档的票据是自己挣来的，不扣（放得下的
  一批会接连或同时拿到份额，而不是每小时一个）；比它早入队的票据也不扣，同档最早的票据不会被后来者反复扣光（2026-12-06 修正）。
  其他档的票据不扣（低档票据只靠等待加成防止饿死），
  没有靠升档越过任何人的授予也不扣任何人。新到的更高档票据不会被永远挡住：档位最高到 high，同档按入队顺序，能排在它前面的
  只有比它早入队的有限几张（2026-12-05 修正：此前每次授予等过 30 分钟的票据都会把整个队列的加成清零，`--priority low`
  在持续有 normal 票据时永远升不上去）。
  原始入队时间和回填保护时钟照常走。前面的请求显存不足时，后面的任务可以回填，直到前面的请求等超过 20 分钟。
  轮到后有 5 分钟来取走份额，过时让出这轮。旧式 `acquire` 或 `try` 票据超过 15 分钟未轮询会被清理。
- **单片时限与轮转**。新 GPU 任务使用 `gpu-lock run NAME [MB|all] [options] -- COMMAND`（经 :8080 用 llama-swap 模型的共享份额加 `--via-swap`，见下文）。
  默认每片最多 30 分钟（`--priority low` 时 15 分钟），可用 `--lease-min` 设置为 1 到 60 分钟。任务可在安全点检查 `GPU_LOCK_YIELD_FILE`（用户回来要地方时出现，见[常驻模型](#常驻模型保留与闲置换出2026-12-05)）。运行器按预约显存监测进程组，临近时限发 TERM，到期仍运行则发 KILL，
  等进程组退出才释放份额。让工作留在托管进程组内，命令可读取 `GPU_LOCK_DEADLINE_EPOCH_S` 提前保存进度。
  `--slices N` 提前提交 N 片，同一任务一次只参与一个排队位置。每片运行相同的命令，它可用 `GPU_LOCK_SLICE` 和
  `GPU_LOCK_SLICES` 取到片号和总片数。一片完成后，下一片重新入队。有其它任务能运行时先让它拿到一轮。
  用 `--from-slice K` 从检查点恢复。超时退出码为 124。直接 `acquire` / `try` 仍由调用方管理进程和释放锁，
  硬时限由 `run` 执行。
- **只在真正使用 GPU 时持有份额**：GPU 工作开始前一刻再 acquire；分析结果、写报告、下载或等待时不得持有；GPU 工作一结束
  立即 release。会话脚本必须在退出 trap 里释放（正常结束、出错或中断都要释放）。
- **等待：一条后台命令，不轮询**（用户 2026-11-21）：agent 每次唤醒都要重读整个上下文（H3 subagent 曾每 3 分钟醒一次，
  每次 400–470k token）。在一条后台命令中提交 `gpu-lock run`，由它负责轮询和释放。使用旧式调用的脚本应在同一条后台命令中
  在 exit 1 时重复
  `gpu-lock acquire NAME all|MB`（exit 4 停下）；在脚本**顶层**设 `trap '…/gpu-lock release NAME' EXIT INT TERM`（不要放在
  zsh 函数里：那里的 EXIT trap 提前触发，立刻放了锁）；跑 memguard 包住的任务（长任务在后台每 ≤20 分钟 heartbeat）；结果写进
  文件。然后结束回合，等退出通知唤醒。直接对任务用 `run_in_background` 只限同一个 agent 一定会等完的短任务：这样起的进程
  归发起它的 agent，交接后旧 agent 会被一次次唤醒，编排者也不敢停它。可能比发起 agent 活得久的长任务（训练、长评测、
  任何可能跨交接的任务）**脱离启动**（`nohup` + setsid），拿锁循环和 release trap 同样在脚本顶层，结束时写标记文件
  （退出码）；agent 只用一条很小的后台 watcher 等，标记出现就退出（见下面的[模板](#模板脱离启动的长任务)）。
  可选兜底心跳 ≥30 分钟（如后台 `sleep 1800`，查一次再重设），不用更短的 sleep 或轮询；
  过了预计结束时间每约 30 分钟查一次。有未完成的工作时，结束回合前必须有会唤醒你的东西；编排者也不主动查。长任务在每个
  阶段边界把 checkpoint（状态、数字、commit、下一步）写进运行目录；subagent 上下文约 300k token 以上且要进入长等待或新阶段
  时，写好 checkpoint 再汇报，由编排者另起新 agent 接着做。交接 checkpoint 必须列出所有还在运行的进程/任务（pid、命令、
  标记文件路径、是否持有 gpu-lock 及其名字）；新 agent 接手这些等待（自己起 watcher），旧 agent 不再拥有任何东西，
  编排者确认后停掉它。
- 把 GPU 工作集中在一个会话里（最长约 90 分钟；每 ≤20 分钟 `gpu-lock heartbeat NAME`；60 分钟没有心跳的份额会被丢弃），
  安排测试顺序以减少模型重复加载。
- **llama-swap 怎么配合（2026-12-02 起，用户批准；设计见 `reports/gpu-lock-budget-admission.md`）**：
  - **共享份额（MB < 池）不再暂停 llama-swap**；用户在用时也不挤掉常驻模型，用户闲置 10 分钟后才可以
    （见[常驻模型](#常驻模型保留与闲置换出2026-12-05)）。 gpu-lock 在 llama-swap 里加载"占位模型" `gpu-reserve-<MB>`
    （`platform/llama-swap/conf.d/gpu-reserve.yaml`，大小 1000/2000/…/64000 MB），合计 = 所有共享份额之和向上取整到
    1000 MB 的二进制分解（例如 34000 = 32000 + 2000），并给每个占位挂一个一直不结束的请求（`bin/lsw-ballast` 的
    hold 进程）。llama-swap 不会逐出有在途请求的模型，所以它自己的容量路由器替你守住这块内存：放得下的模型照常
    服务，放不下的请求**排队等待**，份额释放后立即加载。占位只是约 20 MB 的 HTTP stub，不占 GPU 内存。
  - 新的共享份额要等 llama-swap 腾出地方：它等被逐出模型的在途请求结束后才逐出（不切断回答）；
    acquire/try 期间报告 "making room in llama-swap …"（这时 acquire 每 5 s 轮询）。超过 120 s
    （`GPU_LOCK_DRAIN_S`）gpu-lock 自己卸载模型（按 evict_cost 最便宜的组合），只切断这些模型上 **agent 的**请求：
    正在服务用户请求的模型不卸载（`lsw-ballast make-room --keep`），腾不出地方就一直等用户回答结束（见下面的
    [用户请求优先](#用户请求优先2026-12-04)）；再过 60 s 还不行，或 llama-swap API 出错，回退为暂停 llama-swap
    （同样先等用户请求结束），直到持有者走光（有 `--via-swap` 持有者时不暂停，继续等）。
  - **`--via-swap`**：份额给 llama-swap 自己加载的模型用时（如 local-worker 经 llama-swap 用 Flash-Next）加这个选项，
    gpu-lock 不为它放占位。**经 llama-swap（:8080）用模型的共享份额必须加它**：不加的话占位和你的模型抢同一块池，
    份额较大时你的请求会排在自己的占位后面一直等到释放。份额仍按模型的 capacities 申报。
    `acquire`、`try`、`run` 都接受它，例如 `gpu-lock run NAME 26000 --via-swap -- python eval.py`。训练、指标计算等
    自己加载模型（不经 :8080）的份额不要加。
  - **`--uses-resident`**（2026-12-13，`acquire`/`try`，隐含 `--via-swap`）：份额是给经 llama-swap 用**常驻模型**的工作
    （local-worker 默认跑在 Qwen4 上）。MB = 这项工作在常驻模型自身容量之外**额外**要的（local-worker：1）；常驻模型的
    容量本来就按下面“常驻模型”的规则记账，再按 51000 申请就重复了。只要有这种持有者**或排队票据**，常驻模型就不做
    闲置换出（原因显示 "NAME work(s) on them (--uses-resident)"；agent 的请求是本机的，不算用户使用，否则 worker 两次
    请求之间 Qwen4 可能被换下），它本身也只在常驻模型放得下时发放。和任何持有者一样，它让独占请求排队（独占暂停
    llama-swap 时不等本机请求）。不能和独占（`all`）一起用（exit 2）。
  - **独占份额（不写 MB / `all`）照旧暂停 llama-swap**，但只在没有用户回答在输出时暂停：来自本机之外的用户请求
    （`bin/lsw-inflight` 统计）还在输出或 prefill，就**不限时**等它结束（见[用户请求优先](#用户请求优先2026-12-04)）。
    本机发出的请求（agent、regress）不等待。最后一个持有者离开时恢复（不预加载）；队首是独占请求时保持暂停。
    `lsw-apply` 重启后 llama-swap 处于未暂停状态，会话期间用户可以再聊；`lsw-apply` 本身重启前也等用户回答结束，
    你的测试引起的模型换出由 llama-swap 等请求结束后才做。
  - 释放时 gpu-lock 停掉 hold 并显式卸载多余的占位（空闲占位留在 llama-swap 里会被规划器错选，排队请求就一直等）。
    份额变化时先加载新占位再卸载旧的；只有接近池上限、新旧合计放不下时才先卸旧的（短暂少占，通常不到 1 s）。
  - **自愈**：每次调用 gpu-lock（包括 heartbeat、status）都检查占位，hold 死了就重挂，llama-swap 重启后 hold 自己
    重连（约 2–4 s；重启时常驻模型（2026-12-04 起 Qwen4，之前 Flash-Next）的预加载可能先开始，它加载完、请求结束后才会被占位逐出）。
    `gpu-lock sync` 只做这一步；`bin/health-check`（LaunchAgent `com.local.health`）每次运行时也调用它。
  - 内存检查（发放份额前）：暂停模式 wired ≤ 6000 + 已预约；占位模式 wired ≤ 6000 + 占位份额 + llama-swap 已加载
    模型的 capacities 之和（`bin/lsw-capacities` 从配置读取）+ 常驻嵌入模型 3160。
  - 不要自己 `POST /api/models/pause`：共享份额已由占位保护。有人在持有者存在时暂停了 llama-swap，gpu-lock 会把它
    当作暂停模式，直到持有者走光才恢复。
  - `gpu-lock release NAME` 归还份额；`gpu-lock cancel NAME` 撤销不再需要的排队票据（先停掉还在等待的 `acquire`
    循环，否则它会再次排队；不要手工删除 `.locks/queue` 里的文件）。需要第二个会话就重新排队。
- **每次 try/acquire 都做死锁检查**：永远无法满足的请求（持有者互相等待对方扩容，或脚本在持有一个份额的同时申请第二个、
  两者加起来放不下）以 **exit 4** 拒绝且不排队。exit 4 不要循环重试：先释放或缩小份额。只对 exit 1 重试。stderr 上的
  警告表示你的 agent 进程还持有别的份额且这次请求现在放不下：不要一边持有那个份额一边在前台等待。排队前自己确认你持有
  或等待的东西不依赖这个请求。
- `gpu-lock status` 显示持有者及其 MB、空闲 MB、队列和 llama-swap 的占位。共享运行时在 benchmark 日志里记下同时持有者。

### 用户请求优先（2026-12-04）

起因：2026-12-04 23:36 用户在 Open WebUI 里和 qwen4-35b-a3b 聊天，思考输出正长；另一个 agent 拿独占份额做
lsw-apply，gpu-lock 当时只等用户请求 120 s，23:38:56 打出 "pausing anyway" 暂停了 llama-swap，回答被切断（Strata
返回 "this instance is draining"）。推理模型一个回答能输出 10 分钟以上，任何固定的短时限都会再切断。

现在的规则：**agent 的工作永远不切断用户正在输出的回答**。

- "用户请求" = 客户端（`X-Forwarded-For`，否则 remote_ip）不是本机的在途请求（`bin/lsw-inflight`）。每次检查时它按
  llama-swap `/api/events` 快照里每个请求的 `resp_bytes` 分三类：
  - **active**：还在输出，或还没输出但它的模型已加载/正在加载（prefill、加载中）——等它，不限时；
  - **stuck**（安全阀）：`GPU_LOCK_USER_STALL_S` 秒（默认 1800 = 30 分钟，0 = 永不）没有新的输出字节，或运行超过
    `GPU_LOCK_USER_MAX_S` 秒（默认 0 = 不设上限）——不再等；
  - **queued**：0 字节、模型既没加载也不在加载：llama-swap 正替它等地方（可能正是某个份额的占位占着），等它可能死锁，
    所以不等；暂停时它收到 "inference is paused"，客户端可以重发。
  每个请求的字节数和最后增长时间记在 `.locks/user-requests.json`（lsw-apply 用 `.locks/lsw-apply-users.json`）。
  因安全阀被切断的请求逐条记进 `.locks/user-cutoffs.log`（时间、份额名、动作、模型、客户端、原因），输出里也会写明
  "… although llama-swap still has N user request(s) (safety valve)"。
- 用到这条规则的地方：独占份额暂停前（gpu-lock）、共享份额腾地方时 gpu-lock 自己卸载模型（`make-room --keep`）和
  回退暂停前、`lsw-apply` 重启前、local-worker 结束时卸载 uncensored 模型前（有用户在用就不卸，交给 llama-swap
  以后自己逐出）。llama-swap 自己的换出本来就等在途请求结束。
- 等待时 `acquire`/`try` 照常 exit 1（"waiting for N user request(s) on llama-swap [模型] to finish before …"），
  `acquire` 每 5 s 检查一次，回答一结束就在两轮对话之间拿到份额；排队位置和其他规则不变，已有的拿锁循环不用改。
  `lsw-apply` 在持有独占份额时阻塞等待（每分钟一行进度，每 10 分钟替份额 heartbeat）。用户连续聊天时 agent 会一直等，
  这是有意的。
- `GPU_LOCK_DRAIN_S`（120 s）现在只管 agent 自己的请求：llama-swap 这么久还没腾出地方，gpu-lock 才卸载模型。
- 顺带：gpu-lock 找调用链时把 Python/perl 脚本也当作链上的一环（之前 `bin/regress` 在一个持有独占份额的会话脚本里
  再申请独占份额，自己等自己，没被识别成死锁；现在 exit 4）。Python 程序本身持有一个份额再申请另一个，仍只警告。

**lsw-apply 不再做无用的重启**：llama-swap 的重启和它自己的热加载（SIGHUP / `-watch-config`）都会停掉**所有**模型，
不管配置变没变（reload 建新的 server 再关旧的），不改 llama-swap 就做不到"只重启改了的模型"。能省的是什么都没变的
重启：`serve.sh` 每次启动把生效配置的哈希（config.yaml、conf.d/*.yaml、它们引用的 `${env.*}` 值、API key、llama-swap
二进制路径）连同 pid 写进 `.locks/lsw-config.started`；`lsw-apply NAME` 发现正在运行的 llama-swap 就是用这份配置
启动的，就不重启（`--force` 照样重启）。2026-12-04 23:39 那次 apply 本身是需要的（23:28 改了常驻预加载和
conf.d/qwen4.yaml、strata.yaml），qwen4 也不是被它重启的：23:38:56 的暂停已经卸载了全部模型。

### 常驻模型：保留与闲置换出（2026-12-05）

起因：2026-12-05 凌晨 Qwen4（常驻默认聊天模型，51000 MB）被换出两次：一次是低优先级共享份额 28000 MB 持有时又放进
一个 16000 MB 的共享份额（占位目标 44000 = 32000 + 8000 + 4000，加 Qwen4 超过池 82032），llama-swap 为加载
`gpu-reserve-32000` 逐出了它；一次是 27000 的共享份额旁边放进一个 11000 MB 的 `--via-swap` 份额，它的模型
（audio-analysis）把 Qwen4 挤了出去。32000 不是 28000 取整放大：占位取整最多多 999 MB，调整份额时"先加后卸"
在上限内用的槽都 ≤ 16000。用户随后定了规则："排队的时候如果 Qwen4 持续 10 分钟以上没用，那也能换下去，让更多任务
可以一起跑"；并问"如果本身要求就比常驻模型剩下的内存多，会死锁吗"——不会，见下。

- **常驻模型** = llama-swap 配置 `config.yaml` 的 `hooks.on_startup.preload`（`bin/lsw-capacities` 输出 `preload`），
  按 `capacities.gpu` 计（现在 qwen4-35b-a3b 51000 MB；embeddinggemma-2 没有 capacities，本来就在池外）。不写死名字。
- **用户在的时候**（10 分钟内用户用过常驻模型，或有用户请求在途/在 llama-swap 排队）：每个共享份额——占位份额
  （按 1000 MB 取整）**和 `--via-swap` 份额**——加起来都要放得下常驻模型旁边：现在合计 **82032 − 51000 = 31032 →
  31000 MB**。放不下的照常排队（"waiting for shared shares to leave room for the resident model(s) …, or for user
  idleness: …"）。make-room 不卸常驻模型。
- **闲置换出**：没有用户请求在途或排队，且常驻模型 `GPU_LOCK_RESIDENT_IDLE_S`（默认 600 s）内没有用户请求
  （读 llama-swap 自己的 `activity.sqlite`，只读；本机 agent 的请求不算），排队的共享份额就按整个池发放，llama-swap
  会把常驻模型换出去。每次都写进 `.locks/resident.log`（"idle eviction: NAME granted … MB …"），并起一个
  watcher（`gpu-lock _resident_watch`，每 10 s 做一次 `sync`，模型回来就退出）。用户有请求在途时绝不换出。
- **比常驻模型旁边剩下的还大的请求不会饿死，也不会卡住别人**：它在等用户闲置时不占位置、不触发"禁止插队"；
  用户闲置满 10 分钟后它就是普通请求，排队超过 20 分钟的回填保护会让持有者放手，它拿到份额（常驻模型换出）。
  想直接失败而不是等的调用方加 `--fit-resident`（exit 4；`acquire`、`try`、`run` 都接受，`run` 自 2026-12-13 起）。超过整个池：
  exit 2，"more than the whole pool"。
- **查空余**：`gpu-lock status` 在有常驻模型时多打一行（2026-12-13）：
  `resident: <模型> <MB> MB; shared shares beside them at most <N> MB in all while users are around (pool <池> MB)`。
  本地 worker 的 `gpu-share` 和 llm-collab 的 `local` 闸门从这一行算上限，不写死 31000。
- **用户回来**（有用户请求因为没地方而在 llama-swap 里排队）：
  1. 不再发放放不下常驻模型旁边的新份额（用户不闲置，上面的限制恢复）；
  2. 请持有者让出：给每个持有者（`--priority high` 除外）写 `.locks/yield/NAME`。`gpu-lock run` 的任务从环境变量
     `GPU_LOCK_YIELD_FILE` 拿到这个路径，**在安全点检查它：存好检查点、exit 0，这一片提前结束**，下一片重新排队；
     直接 acquire 的持有者在 `gpu-lock heartbeat` 的 stderr 上看到 "YIELD requested"。gpu-lock 从不在任务中途杀它，
     最晚由租约到期结束一片；
  3. 能放下就立刻加载常驻模型（`GET /upstream/<model>/`）；开始加载（starting）就撤销所有 yield，**加载完成（ready）**
     才在 resident.log 记 "resident model(s) back …; the returning user waited N s"（2026-12-05 起；之前在 starting
     就记，少算了加载时间）。
  llama-swap 不会为加载 Qwen4 去逐出占位模型（占位有一直在途的 hold 请求），用户请求在 llama-swap 队列里等真内存
  腾出来，不会 OOM。**占位调整不留空档**（2026-12-05 演练发现并修复）：份额变小时，占位要从一组槽换成另一组
  （如 64000+4000+2000 → 32000+8000+2000+1000），靠近池上限时 lsw-ballast 原本要先放掉大槽再补小槽，中间有一瞬间
  占位不足；用户请求正在 llama-swap 排队时，它会立刻占掉这个空档——01:12 演练中 Qwen4 就这样装进了被放掉的 64000
  槽，旁边还有 43000 MB 的任务在跑（合计 94000 MB > 池，实际 wired 峰值 66.8 GB，没有 OOM 但没有余量）。现在
  有用户请求在排队、而它要的模型放不进新目标旁边时，gpu-lock 让 `lsw-ballast sync --no-hole`：留着旧槽（多占，
  至少不少于目标），等持有者继续离开、调整不再需要空档（或排队的模型放得下）时再换。
- **常驻模型不在时一直有 watcher**：只要常驻模型没加载、又有份额在持有（不只是闲置换出之后：独占份额走后
  llama-swap 是空的，或者 llama-swap 服务完用户后又把它换出），gpu-lock 就写 `.locks/resident-evicted`、记
  "out while shares are held"，起 watcher，用户回来 10 s 内就会发现。
- **用户最多等多久**：持有者让出的时间 + 发现间隔（watcher 10 s）+ Qwen4 加载（页缓存热时约 10 s，冷读 SSD 约
  20–30 s）。让出的时间取决于任务：遵守 `GPU_LOCK_YIELD_FILE` 的任务是到下一个安全点（建议 ≤ 1–2 分钟一个）；
  不遵守的 `gpu-lock run` 任务最多到这一片租约结束——**低优先级任务的片长默认 15 分钟**（`--priority low` 时
  `--lease-min` 默认 15，建议不要更长；但调用方可以显式设到 60，2026-12-05 就有 `--lease-min 30/45/50` 的低优先级
  任务，那时最坏就是它们的租约）；直接 acquire 的持有者没有上限，所以长时间的低优先级 GPU 工作请用
  `gpu-lock run --priority low`。最坏情况约 15 分钟 + 30 s（默认片长）；遵守 yield 时通常 1–2 分钟内。
  **实测（2026-12-05 01:11 演练，经 SWAG 的短对话）**：发送后 4 s 记 "user is back"（watcher 发现），遵守 yield 的
  sq_xvclong 9 s 后看到 yield 文件，存好 step 3190 的检查点、exit 0，31 s 后让出份额；Qwen4 加载约 19 s（页缓存热），
  首 token 54 s。这次 Qwen4 能这么快回来，是因为上面说的占位空档（另外三个不遵守 yield 的任务还占着 43000 MB），
  修复后要等它们中的一个结束（这次是 ~9 分钟）。客户端（Open WebUI）
  在这期间等着，不报错（除非它自己的超时更短）。
- **恢复**：每次 gpu-lock 调用（包括 watcher 和 health-check 的 sync）检查常驻模型：llama-swap 在运行、没暂停、
  它既没加载也不在加载、放得下（占位 + `--via-swap` 份额 + 它 ≤ 池；没有份额的残留模型可以让 llama-swap 按
  evict_cost 逐出），就后台加载，一次一个（`.locks/resident-warm.pid`），写 resident.log。两种情况不加载：有独占
  请求在排队（它马上要暂停 llama-swap；**例外：有用户请求在等常驻模型**——暂停会把这个请求拒掉（"inference is
  paused"），加载后它是在途回答，独占请求按"不切断用户回答"规则等它，2026-12-05 起），或用户闲置且有共享请求在排队（它们可以用这块地方）。只在等用户闲置的
  请求从不挡住加载，加载也不等任何份额：没有循环等待。
- gpu-top 的队列状态按同一规则推算（不检查用户是否闲置，只提示）。

### 模板：脱离启动的长任务### 模板：脱离启动的长任务

训练、长评测等可能跨交接的任务（2026-12-01 起）。`job.zsh` 放在运行目录里：

```zsh
#!/bin/zsh
NAME=train-x                                  # 唯一的 gpu-lock 名字
RUN=${0:A:h}                                  # 运行目录：日志、结果、标记文件
GL=~/llm-serving/bin/gpu-lock
print $$ > $RUN/job.pid                       # setsid 后本进程是组长：pgid = pid
HB=
# 顶层 trap，不要放进函数（zsh 函数里的 EXIT trap 在函数返回时就触发，立刻放了锁）：
# 停心跳、撤销没拿到份额的排队票据、释放份额，最后写退出码标记
trap 'rc=$?; [[ -n $HB ]] && kill $HB 2>/dev/null; $GL cancel $NAME >/dev/null 2>&1;
      $GL release $NAME >>$RUN/lock.log 2>&1; print $rc > $RUN/done.rc' EXIT
trap 'exit 130' INT; trap 'exit 143' TERM HUP
while true; do                                # 用前一刻排队；只对 exit 1 重试，exit 4 等直接退出
  $GL acquire $NAME all --eta-min 240 >>$RUN/lock.log 2>&1; r=$?
  (( r == 0 )) && break; (( r == 1 )) || exit $r
done
( while sleep 900; do $GL heartbeat $NAME >/dev/null 2>&1; done ) & HB=$!
~/llm-serving/bin/memguard --max-gb 70 -- ~/llm-serving/.venv/bin/python train.py >$RUN/job.log 2>&1
```

启动（脱离发起它的 agent；macOS 没有 `setsid` 命令，用 perl 的 `POSIX::setsid`）：

```zsh
rm -f $RUN/done.rc
nohup perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' /bin/zsh $RUN/job.zsh >$RUN/nohup.log 2>&1 &
```

等待：一条很小的 `run_in_background` watcher，标记出现（或进程已不在）就退出，靠它的退出通知唤醒；它内部的 `sleep` 不唤醒 agent。
交接时 checkpoint 写下 pid、命令、`$RUN/done.rc`、gpu-lock 名字；新 agent 只需重起这条 watcher。

```zsh
RUN=…; while [[ ! -e $RUN/done.rc ]]; do sleep 60; kill -0 $(<$RUN/job.pid) 2>/dev/null || break; done
cat $RUN/done.rc 2>/dev/null || echo "job exited without done.rc"
```

停止：`kill -TERM -- -$(<$RUN/job.pid)`（整个进程组；只发给 zsh 的 TERM 要等前台任务结束才处理）。trap 照样释放锁、写
`done.rc`（143）。2026-12-01 用假 gpu-lock 验证过：正常结束写任务退出码；心跳子 shell 退出不触发 release；组 kill 立即释放。

## 查看占用：gpu-top

`~/llm-serving/bin/gpu-top`（[`bin/gpu-top`](../bin/gpu-top)）像
`top` / `nvidia-smi` 一样显示池子、持有者、队列、llama-swap 和系统实测内存。**严格只读**：不调用 gpu-lock、不写
`.locks`、不拿 gpu-lock 的状态互斥锁，也就不能代替 acquire/release，等待时也不要用它轮询。

```sh
gpu-top            # 全屏，每 2 s 刷新（-d 秒数可改）；q 退出，空格立即刷新
gpu-top --once     # 打印一次后退出（stdout 不是终端时自动如此）
gpu-top --json     # 一次快照的 JSON，给 agent 用；--no-swap 不问 llama-swap
```

- 顶部：池总量 / 已预约 / 空闲（MB 与 GB）。超过 60 分钟没心跳的份额单列（gpu-lock 下次调用时丢弃，不计入）。
- **持有者**：名字、MB（整池显示 `all`）、已持有时长（HELD）、距上次心跳（BEAT）、拿份额的 shell pid、是否还活着
  （`yes`；`agent` = 那个 shell 已退出但 agent 进程还在；`DEAD` = 都已退出，份额漏了，需 release 或等它过期）、agent 进程、
  命令行（截断）。ETA 显示预计还要占用多久（`+` 表示超过了申报的预计时间，`-` 表示未申报）。
- **队列**：顺序、名字、请求量（持有者扩容显示 `旧->新`）、已等待、距上次轮询、正在等待的 `gpu-lock acquire|try` 进程 pid，
  以及按 gpu-lock 同一套规则（先到先得、插队、20 分钟后禁止插队、5 分钟轮次、死锁拒绝）在当前快照上推算的状态：
  `ready`（下次轮询就会拿到，前提是下面的内存检查通过）、`waiting`（附原因）、`deadlock`（下次轮询会被 exit 4 拒绝）、
  `stale`（超过 15 分钟没轮询，下次调用被清掉）。这是推算，不是 gpu-lock 的决定。
  EST RUN 显示任务申报的 GPU 占用时长。显存不足的较早请求会显示回填保护倒计时或已生效。保护触发后，
  `gpu-lock acquire` / `try` 会显示挡住回填的请求和它还差的显存。
  PRI 是有效优先级，BOOST 是离下次升档的时长。托管任务也会显示片号和持锁时限。
- JSON 中，持有者的 `estimated_release_epoch_s` 和 `estimated_remaining_s` 分别是预计释放时间和剩余秒数。
  排队任务的 `estimated_duration_s` 是申报时长。`backfill_protect_in_s` 是离回填保护生效的秒数，`0` 表示已生效。
- llama-swap：是否暂停、已加载的模型（不含占位）、在途请求数（其中来自本机之外、gpu-lock 暂停前会等的有几个，规则同
  `lsw-inflight`），以及 gpu-lock 的占位（`gpu-lock placeholders: 34000 MB [32000 2000]`；`(no hold)` = hold 进程已死，
  `(waiting)` = hold 还在排队等 llama-swap 腾地方）或 "llama-swap paused for the holders"。
- **系统实测**（不是记账）：`vm_stat` 的 wired、`sysctl` 的内存压力 / 可用百分比 / 压缩 / swap，以及 gpu-lock 发放份额前的
  内存检查此刻是否通过（暂停模式 wired ≤ 6000 + 已预约；占位模式按上面的公式，capacities 读 `.locks/lsw-capacities.json`）。

读状态的方式：gpu-lock 每次改状态都在 `.locks/mutex` 目录互斥锁里进行。gpu-top 不拿这个锁，而是像 seqlock 一样读：读前读后都
没有 mutex、目录列表和各文件 mtime/大小前后一致，才算一致快照；否则隔 50 ms 重读，最多 6 次。互斥锁一直被占（第一个持有者
暂停 llama-swap 时可占几十秒）就显示上次读到的内容并标 `STATE BUSY`，不会卡住。读的途中消失的文件跳过；只写了一半的文件
标 `?`，按 gpu-lock 的规则计（没有数字 = 整个池）。JSON 里 `state.consistent` / `state.busy` 表示这一点。

示例（2026-11-21，一个独占持有者、6 个排队；排第一的 `mpm_tests` 已等满 20 分钟，后面的都不能插队）：

```text
gpu-top  2026-11-21 23:54:05   pool 82032 MB (80.1 GB)   reserved 82032 MB (80.1 GB)   free 0 MB (0.0 GB)
[############################################################] 100%
llama-swap: PAUSED   loaded: none   in flight: 0 (0 from outside)
memory (measured, not reservations): wired 7690 MB (7.5 GB) of limit 88064 MB; pressure normal, 89% available; compressed 0.5 GB; swap used 0.8 GB
gpu-lock memory check (wired <= 6000 + reserved = 88032 MB): ok

HOLDERS (1)
NAME                     MB    HELD    BEAT    PID ALIVE  AGENT          COMMAND
a1121                   all  15m31s      6s  38809 yes    73217 claude   /bin/zsh ./s4.sh

QUEUE (6)
 # NAME                        WANTS  WAITED    POLL    PID STATUS
 1 mpm_tests                    8000  46m37s     25s  81578 waiting: needs 8000 MB, 0 MB free for it
 2 qwen3mlxaudio                 all  41m03s     22s  57876 waiting: nobody may pass mpm_tests (waiting > 20 min)
 3 strata_rebase                 all  35m47s      8s  30124 waiting: nobody may pass mpm_tests (waiting > 20 min)
 4 mflux_fusion_pr_g3           8000   9m16s     13s  83580 waiting: nobody may pass mpm_tests (waiting > 20 min)
 5 lora_compat                 30000   5m10s      8s  51545 waiting: nobody may pass mpm_tests (waiting > 20 min)
 6 lora_compat_h3              12000   3m10s      9s  78413 waiting: nobody may pass mpm_tests (waiting > 20 min)
```

`gpu-lock status` 也能看，但它会拿互斥锁并顺带清理过期份额和票据；只想看时用 gpu-top。测试：`tests/test_gpu_top.py`
（假状态目录，不调用 gpu-lock）。

## 相关规则

- 规则 2：只有持有份额时才能在 llama-swap 之外起服务做直接测试。共享份额由占位模型保护（llama-swap 不会把模型加载进
  你的份额），不要自己暂停 llama-swap；独占份额时脚本已暂停它。别人持有份额时不要自己 resume llama-swap。
  自测服务用 18100–18199 端口，释放份额前先停掉。
- 大内存任务用 `bin/memguard` 包一层（见 [operations.md](operations.md)）：gpu-lock 只记账，不限制实际占用。

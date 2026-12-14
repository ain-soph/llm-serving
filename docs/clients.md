# 客户端接入

所有模型都经网关 `http://<主机>:8080/v1`（OpenAI 兼容，Bearer key 来自状态目录的 `api_key`）。下面是我们给几个常用客户端填的设置；
具体的配置脚本属于各自的部署，不在本仓库。

| 客户端 | 功能 | 设置 |
| --- | --- | --- |
| Open WebUI | 对话（默认） | OpenAI 连接 → 网关；**默认模型 `qwen4-35b-a3b`**（2026-12-04 起，管理员设置 `DEFAULT_MODELS = qwen4-35b-a3b`；之前是 `qwen3.8-flash-next`。不设时新对话会选模型列表里第一个可见的模型，而视频管道函数 `minimax_h3_video.*` 排在 OpenAI 连接的模型前面），连接的模型列表里排第一。模型设置名称 “Qwen4 35B A3B”、原生函数调用、高级参数 `top_k = 20`（同 Flash-Next：服务端看到采样字段后按思考状态补齐模型卡其余项），能力、工具（MCP local-models）、默认终端从 Flash-Next 行复制，视觉开。推理强度不预设（服务端默认 high = 思考），对话里在高级参数 Reasoning Effort 填 `off` / `low` / `high` / `xhigh`。Open WebUI 没有上下文长度字段（1,048,576 写在说明里）。脚本 `clients/open-webui/set_qwen4_default.py`（容器内 admin API，show / apply / rollback），验收 `test_qwen4_default.py` |
| Open WebUI | 按需对话模型 | `qwen3.8-flash-next`（名称 “Qwen3.8 Flash Next”，`top_k = 20`）与 `hy4-flash`（“Tencent Hy4 Flash”、`temperature 0.9`、`top_p 1.0`（官方建议））：原生函数调用，能力和工具同 Qwen4；任务模型跟随当前对话模型（见“任务模型”一行）。2026-12-04 起常驻模型是 Qwen4，说明写“按需加载，与常驻的 Qwen4 互相切换，切换后第一次请求多等约 10–25 秒”（hy4：15–25 秒）。名称和说明的唯一来源是 `set_qwen4_default.py` 的 `LABELS` |
| Open WebUI | 无审查对话模型 | `qwen3.8-flash-next-uncensored`：名称 “Qwen3.8 Flash Next Uncensored”，说明写“按需加载，与常驻的 Qwen4 互相切换，切换后第一次请求多等约 20–30 秒”（2026-12-04 起；之前写与 Flash-Next 互相切换）。11-24 至 11-26 权重只在 Mac mini 归档里，名称和说明曾标“已归档”；2026-11-26 拷回。说明的来源是 `clients/open-webui/set_qwen4_default.py` 的 `LABELS`（旧的 `set_default_model.py` `labels` 模式会写回旧说明，不要再跑） |
| Open WebUI | 无审查 Qwen4 | `qwen4-35b-a3b-uncensored`（2026-12-13 补上：12-10 部署 llama-swap 入口时漏了客户端这一步，连接的模型白名单 `model_ids` 里没有它，所以看不到）：名称 “Qwen4 35B A3B (uncensored)”，在连接的模型列表里紧跟 `qwen4-35b-a3b`；参数、能力（含视觉）、工具（MCP local-models）、默认终端 `container` 都从 `qwen4-35b-a3b` 行复制；说明写“按需加载，与常驻的 Qwen4 互相切换：切换后的第一次请求要多等一会”，推理强度同 Qwen4（高级参数 Reasoning Effort：`off` / `low` / `high` / `xhigh`）。说明不写权重来源（12-13 权重换成另一份去审查版，ID 不变，界面不用改）。默认模型仍是 `qwen4-35b-a3b`；任务模型（0.14 起叫“系统模型”，`/api/v1/system_model/config`，标题、追问、标签各自的模型都为空）= 当前对话模型，所以无审查对话的标题等也发给它，不会每轮把 Qwen4 换回来。脚本 `clients/open-webui/add_qwen4_uncensored.py`（容器内 admin API，show / apply / rollback；`/openai/config/update` 会整体替换连接配置，脚本只改 `model_ids` 并核对其余不变）。备份 `/app/backend/data/config-backup-20261213-qwen4-uncens-openai.json`、`webui.db.20261213-qwen4-uncens` |
| Open WebUI | 朗读（TTS） | 引擎 OpenAI，地址网关，模型 `qwen3-tts`，音色 `vivian` |
| Open WebUI | 语音转文字 | 引擎 OpenAI，模型 `qwen3-asr-1.7b`（默认；中文、中英混合、长音频）；另有 `whisper-large-v3`（多语种，词级时间戳）；`haas-ja-v1.0`（只日语，2026-11-30 起可选，未设为默认；MCP `transcribe` 的 `model` 可选它，`list_models` 自动列出） |
| Open WebUI | 出图／编辑 | 图片连接 → 网关；出图和编辑的默认都是 `minimax-h3-image`（2026-12-13 起；之前是 `qwen-image-2.1-turbo`，它的权重已归档，第一次用要从 mini 恢复）。模型列表依次为 `minimax-h3-image`、`z-image-turbo`（12-13 加；只能文生图，没有 `/v1/images/edits`，编辑时选它会报错；图片连接的能力开关是整个连接共用的，不能按模型关掉编辑）、`minimax-h3-image-pe`（官方提示词扩写，多 15–30 s；`-pe-expander` 是内部模型，不列出）、`qwen-image-2.1-turbo`、`-turbo-pe`、`qwen-image-2.1`（归档，选了会先恢复）。生效的设置是 `IMAGE_GENERATION_DEFAULT_MODEL` / `IMAGE_EDIT_DEFAULT_MODEL`（`/api/v1/images/config`，值为 `<连接 id>:<模型>`；旧字段 `image_generation.model` 只用于迁移）。脚本 `clients/open-webui/set_image_defaults_h3.py`（容器内 admin API，show / apply / rollback；只输出连接的 id、url、model_ids，不输出连接对象）。备份 `/app/backend/data/config-backup-20261213-image-defaults.json`（图片设置）和 `-all.json`（全部配置导出）。12-13 验收（不指定模型）：文生图 1024² 茶壶 4.3 s、编辑（茶壶改蓝，其余不变）9.7 s，都到 `minimax-h3-image`（上游日志 refs=0 / refs=1），Qwen4 一直在（共享份额，不作速度数据） |
| Open WebUI | 检索 | 嵌入 `embeddinggemma-2`；混合检索 + 重排 `qwen3-reranker-4b`（TOP_K 20 → 6） |
| Open WebUI | 图片型 PDF | `PDF_EXTRACT_IMAGES=true`：上传扫描件／图片型 PDF 时对页内图片做 OCR（Open WebUI 自带 RapidOCR，不经网关）。2026-11-23 端到端：4 行中英文发票 2.0 s 识别正确 |
| Open WebUI | 任务模型（标题、标签、追问） | `TASK_MODEL_EXTERNAL` 为空 = 用当前对话模型（2026-11-26 起；默认对话模型是 Qwen4，所以默认情况下任务也发给 Qwen4，不会每轮把 Flash-Next 换进来；11-23 至 11-26 固定为 `qwen3.8-flash-next`，两个 Flash-Next 不能同驻，uncensored / hy4-flash 对话每轮回复后都被换成 censored 版做追问/标题/标签，下一轮再换回；`clients/open-webui/set_task_model.py`，视频管道 v1.2.1 对任务请求直接返回空，不渲染）；`TASK_MODEL_PARAMS = {"chat_template_kwargs": {"enable_thinking": false}, "max_tokens": 1000}`（关思考，避免标题生成等待长推理）。2026-11-23 端到端：标题生成 200，0.4 s；返回的是 JSON 串 `{"title": …}`，Open WebUI 自己解析 |
| LobeChat | 对话、出图、TTS、ASR | 自定义 OpenAI 兼容提供方指向网关，按类型添加模型 ID（图片、`qwen3-tts`、`qwen3-tts-design`）；`minimax-h3-image-pe` 是一行 image 类型，参数同 `minimax-h3-image`，显示名注明“官方提示词扩写，较慢” |
| LobeChat | 出图默认 | LobeChat 没有服务端的“默认图片模型”设置（`user_settings.image` 只有每次张数 `defaultImageNum`）。图片页用浏览器 localStorage 里上次选的模型（`LOBE_SYSTEM_STATUS.lastSelectedImageModel` / `lastSelectedImageProvider`，不同步到服务器）；没选过（或选的已停用）时用 `google/gemini-3.1-flash-image`（已停用），否则用**第一个有启用图片模型的提供方**的第一个图片模型（提供方按 `ai_providers.sort`，见下面“提供方顺序”一行；提供方内按 `ai_models.sort`，空值排后；服务端 `image.createImage` 不带模型时同样这样选，`lh generate image` 不带 `-m` 就是走这条）。2026-12-13：vllm 内排序 `minimax-h3-image` 1、`z-image-turbo` 2（新行，只能文生图，不带参考图参数，尺寸最大每边 2048）、`minimax-h3-image-pe` 3，`qwen-image-2.1-turbo` / `-pe` / `qwen-image-2.1` 仍是 10 / 11 / 12 且启用。SQL `clients/lobechat/image-defaults-20261213.sql`（回滚 `-rollback.sql`），备份 mini `~/docker/config/lobechat/lobechat-tables.sql.20261213-image-defaults`。2026-12-13 起 vllm 排在提供方最前、`lobebase` 停用（见下一行），所以新浏览器（没在图片页选过模型）默认就是 `vllm/minimax-h3-image`。12-13 线上冒烟：`lh generate image` 不带 `-m`、1024²，服务端选中 `vllm/minimax-h3-image`，12.7 s 成功（含 H3 冷加载，共享份额，不作速度数据），图正常；之前 embeddinggemma-2 + qwen4-35b-a3b，之后多了 `minimax-h3-image`（测完卸下），Qwen4 一直在。之前（vllm 不在最前时）实测选中 `lobebase/gpt-image-2.6-flare`，失败 InvalidProviderAPIKey。已经在图片页选过模型的浏览器用自己记住的那个（选的模型仍启用时）：在图片页选一次 H3 就改过来；记住的是 `lobebase/*` 的浏览器，因为 lobebase 已停用，会自动回到 H3 |
| LobeChat | 提供方顺序、停用 LobeBase | 2026-12-13（用户决定）：提供方顺序 `vllm` → `chat-follow` → `anthropic` → `google` → `openai` → `chatgpt`，对话模型下拉、图片页、视频页都按这个顺序列提供方，没选过模型的浏览器在图片页/视频页默认用 vllm 的第一个模型。机制（2.3.9 源码 `packages/database/src/repositories/aiInfra/index.ts` `getUserEnabledProviderList`）：启用的提供方先按内置列表顺序（`lobebase` 在最前，vllm 靠后），再按 `ai_providers.sort` 排（`a.sort - b.sort`）；没有 sort 的比较结果是 NaN＝“相等”，保持内置位置，所以每个启用的提供方都要有 sort：vllm 1、chat-follow 2、anthropic 10、google 11、openai 12、chatgpt 13（就是设置里拖动提供方顺序写的那一列，所有浏览器生效，重启不变）。以后新启用提供方（env 加 key 或设置里打开），也要给它 sort ≥ 10（或在设置里拖一次），否则它保持内置位置，可能排到 vllm 前面。`lobebase`（LobeHub 自家的云网关，2.3.9 默认开启并排在最前，自托管没有密钥，没用）：`lobechat.env` 加 `ENABLED_LOBEBASE=0`（`packages/env/src/llm.ts`：`ENABLED_LOBEBASE = process.env.ENABLED_LOBEBASE !== '0'`），只重建 lobechat 容器（`docker compose up -d --no-deps lobechat`，postgres / rustfs 不动）；另外 `ai_providers` 加一行 `lobebase enabled=false sort=90`，env 行丢了也仍是关闭（用户行的 enabled=false 优先于服务端默认）。提供方停用后它的对话、图片、视频模型都不再列出。google / openai 的密钥和模型不变。代码里没有模型的助手回落到的 `DEFAULT_PROVIDER` 是 `lobebase`（以前也因没有密钥用不了），我们的默认助手、收件箱和系统助手都显式指向 vllm / chat-follow，不受影响。SQL `clients/lobechat/provider-order-20261213.sql`（回滚 `-rollback.sql`，再删掉 env 那一行并 `docker compose up -d --no-deps lobechat`），备份 mini `~/docker/config/lobechat/lobechat-tables.sql.20261213-provider-order`、`lobechat.env.20261213-provider-order`。冒烟（12-13）：`lh provider list` 里 lobebase 已不是启用；`vllm/qwen4-35b-a3b` 和 `chat-follow/chat-follow` 对话都正常；图片见上面“出图默认”一行。LobeChat 升级后复查：新版本可能改内置顺序或 lobebase 的开关名 |
| LobeChat | 默认对话模型 | 同一提供方的 chat 类型行 `qwen4-35b-a3b`（2026-12-04，`source custom`，同 hy4 的做法，`VLLM_MODEL_LIST` 没改）：显示名 “Qwen4 35B A3B”，能力视觉、函数调用、推理，上下文 1048576，`settings.extendParams = ["qwen38ReasoningEffort"]`（LobeChat 自带的推理强度选项 none / low / medium / xhigh，服务端映射为 off / low / high / xhigh），`sort 0` 排在最前。默认：新助手 `user_settings.default_agent`、收件箱助手（inbox，“Lobe AI”）、全部系统助手（话题命名、翻译、历史摘要、记忆等 `system_agent` 里原来指向 `vllm/qwen3.8-flash-next` 的项）都改为 `qwen4-35b-a3b`；嵌入、ASR 和用 deepseek 的 task-agent / agent-builder 不变。SQL `clients/lobechat/qwen4-default-20261204.sql`（回滚 `-rollback.sql`）。系统助手 2026-12-13 起改为 `chat-follow`，见下面“系统助手”一行 |
| LobeChat | 按需对话模型 | 同一提供方的 chat 类型 `qwen3.8-flash-next`、`hy4-flash`（显示名 “Tencent Hy4 Flash”，能力：视觉、函数调用、推理，上下文 131072）；说明同 Open WebUI（与常驻的 Qwen4 互相切换） |
| LobeChat | 无审查对话模型 | `qwen3.8-flash-next-uncensored` 的 `ai_models` 行：显示名 “Qwen3.8 Flash Next Uncensored”，说明同 Open WebUI（行里的显示名优先于 `VLLM_MODEL_LIST` 里的名字）。2026-12-04 说明改为与常驻的 Qwen4 互相切换（`qwen4-default-20261204.sql`） |
| LobeChat | 无审查 Qwen4 | `qwen4-35b-a3b-uncensored` 的 `ai_models` 行（2026-12-13 补上，原因同 Open WebUI：`VLLM_MODEL_LIST` 以 `-all` 开头，没有启用的行就看不到；env 不改，不重建容器）：显示名 “Qwen4 35B A3B (uncensored)”，`sort 1` 紧跟 Qwen4，能力、上下文、`extendParams` 同 `qwen4-35b-a3b`，说明同 Open WebUI（推理强度 none / low / medium = high / xhigh）。SQL `clients/lobechat/qwen4-uncensored-20261213.sql`（回滚 `-rollback.sql`），备份 mini `~/docker/config/lobechat/lobechat-tables.sql.20261213-qwen4-uncens`。系统助手原来固定用 `vllm/qwen4-35b-a3b`，在无审查对话里会来回切换，2026-12-13 已修，见下一行 |
| LobeChat | 系统助手（话题命名、线程标题、翻译、历史压缩、记忆等） | 2026-12-13 起（用户批准“都修复吧”）指向自定义 provider `chat-follow` 的模型 `chat-follow`（显示名“跟随当前模型（系统助手用）”，也会出现在聊天的模型列表里，聊天时请选具体模型）。它是 Mac mini 上的小代理（容器 `chat-follow`，代码 mini `~/docker/automation/chat-follow`，本地 git，compose `~/docker/compose/ai/chat-follow`；Studio 上不加任何东西）：每个请求先查网关 `GET /running`，按 `qwen4-35b-a3b-uncensored`、`qwen3.8-flash-next-uncensored`、`hy4-flash`、`qwen3.8-flash-next`、`qwen4-35b-a3b` 的顺序选**已经加载**的模型（`starting` 优先于 `ready`，`stopping` 不算），改写 `model` 后原样转发（含流式）；都没加载或 `/running` 读不到时用常驻的 `qwen4-35b-a3b`，不会为此加载别的模型（Flash-Next、hy4 只在已加载时用）。原因：LobeChat（v2.3.9 到 12-13 的 canary）的系统助手只能填固定的 provider/model，没有“跟随当前对话模型”的选项，留空会回落到不存在的 `lobebase/*`，也没有关掉话题自动命名的开关；原来全用 `vllm/qwen4-35b-a3b`，而两个 Qwen4 入口各占 51,000 MB、不能同驻，所以在无审查对话里，**每个新话题**（或还没有标题的话题）第一条消息后的话题命名会把常驻 Qwen4 换回来，下一条消息再把无审查版换进去，每次多等 15–20 s 以上（不是每轮回复都触发：同一话题后面的回复不再命名；历史压缩只在长对话达到阈值时触发；翻译只在点击时）。现在无审查对话里的标题等由无审查版生成，普通对话仍是 Qwen4。剩下的情况：全新无审查话题的命名请求如果先于无审查版开始加载到达，仍由 Qwen4 答，照常切换一次；无审查版 600 s TTL 内，普通对话的标题也由它生成。改动：`user_settings.system_agent` 里原来是 `vllm/qwen4-35b-a3b` 的各项（含 tiers 的 main / flash / verify）改为 `chat-follow/chat-follow`，ASR（`qwen3-asr-1.7b`）和嵌入（`embeddinggemma-2`）不变；provider 用 LobeHub CLI 建（key vault 由服务端加密：baseURL = 代理在 `ipv6` 网络上的固定地址、端口 8000 的 `/v1`，API key = 代理的入站 token `~/docker/secrets/ai/chat-follow.secret`，关闭 Responses API）；用固定地址（值在 mini 的 compose 里），因为 `lobechat.env` 设了 `SSRF_ALLOW_PRIVATE_IP_ADDRESS=0`，`SSRF_ALLOW_IP_ADDRESS_LIST` 加了这一个地址（改 env 后 `docker compose up -d lobechat` 也重建了同用该 env 的 postgres 和 rustfs）。步骤和 SQL：`clients/lobechat/chat-follow-20261213.sh`、`chat-follow-20261213.sql`（回滚 `chat-follow-20261213-rollback.sql`），备份 mini `~/docker/config/lobechat/lobechat-tables.sql.20261213-chat-follow`、`lobechat.env.20261213-chat-follow`。LobeChat 升级或在“系统助手/服务模型”设置里重新保存 tiers 可能把这些项改回去，升级后要复查 |
| LobeChat | 浏览器工具 | 在跑 `lh connect` 的设备上装 [agent-browser](https://www.npmjs.com/package/agent-browser)（`npm i -g agent-browser`，再 `agent-browser install` 装测试用 Chrome），`lh connect restart` 后设备日志显示 “Browser tool enabled”。2026-11-23 端到端：`lh agent run --tool lobe-browser` 用 `qwen3.8-flash-next` 调用 navigate／readPage／snapshot／screenshot，答案正确 |
| LobeChat | 决策 | 不支持：LobeChat 只对内置模型目录里的决策模型 ID 走 `/decisions`，自定义 ID 退化为 `/chat/completions` 模拟，而网关上的决策模型只提供 `/v1/decisions` 和 SystemOne，没有对话接口；用 MCP `decide` |
| OpenClaw | 对话采样 | `agents.defaults.models["<provider>/qwen3.8-flash-next"].params.extra_body.top_k = 20`（同 Open WebUI） |
| OpenClaw | TTS | `tts.provider = openai`，`baseUrl` 网关，`model` `qwen3-tts`，`speakerVoice` `vivian`，`responseFormat` mp3 |
| OpenClaw | 出图 | `plugins.entries.litellm.enabled = true`；`models.providers.litellm`（`baseUrl` = 网关 `/v1`，`api: openai-completions`，`request.allowPrivateNetwork: true`：只对这一个提供方放行内网地址，不是全局 SSRF 开关）；`agents.defaults.mediaModels.image` = `litellm/minimax-h3-image`，fallback 只有 `litellm/qwen-image-2.1-turbo`。写了显式的 primary/fallbacks，对话里的 `image_generate` 只试这两个，不会自动追加其他已登录的提供方。CLI `openclaw infer image generate` 一律带 `--model litellm/<模型>`（原因见“已知限制”）；`--output` 要指向真实目录（`/tmp` 是符号链接，会报 `directory component must be a directory`），或者不写 `--output`，图就存进 `~/.openclaw/media/generated/` |
| OpenClaw | 语音转文字 | `tools.media.models` 只有一项 `type: cli`：`~/.openclaw/local-asr/transcribe {{AttachmentPath}} --model qwen3-asr-1.7b --language {{Language}}`，`capabilities: [audio]`，`timeoutSeconds 600`。这个脚本（Python 标准库）运行时从 `openclaw.json` 的 `models.providers.litellm` 读网关地址和本机 key，不另存 key，key 也不出现在进程参数里；它 POST `/v1/audio/transcriptions`，只输出文本。没有用 `openai` 提供方：OpenClaw 2026.11.6 里自定义的提供方 ID 只有图片理解能力，做不了音频；借用 `openai` 又会和用户自己的 OpenAI 登录冲突。列表是显式的，所以失败也不会自动转去别的提供方 |
| OpenClaw | 视频 | 不能原生接：OpenClaw（2026.11.6）的 `video_generate` 只有内置的云厂商提供方，不能指向自定义的 OpenAI `/v1/videos` 端点；用 MCP `generate_video` |
| 任何 MCP 客户端 | 工具 | `clients/mcp/server.py`（见下） |

## Open WebUI 终端（Machines，2026-11-26）

Open WebUI 0.13.5 的 Machines（原 Terminal Server）接了两个 [Open Terminal](https://github.com/open-webui/open-terminal)（0.18.7）。
对话输入框的终端选择器里每个对话选一个；两个都只有管理员可用（连接的 `access_grants` 为空）。

| 终端 | 用途 | 位置 | 确认 |
| --- | --- | --- | --- |
| **容器终端**（id `container`） | **默认、优先用**：写代码、跑脚本、pip / git、处理文件 | Mac mini 容器 `open-terminal`（官方镜像，按 digest 固定），工作目录 = 宿主 `~/docker/data/ai/workspace`（容器内 `~/workspace`） | 不用确认，模型可连续多步调用 |
| **Mac mini 本机**（id `mac-mini`） | 只在需要改 Mac mini 本机（Homebrew、launchd、`~/docker` 配置等）时手动选 | 宿主原生进程，以登录用户身份运行（没有加 sudo 权限），只监听 `127.0.0.1:8722` | 2026-11-29 起不用确认（用户决定），和容器终端一样；11-26～11-29 每次调用都要点“批准” |

- 本地对话模型（`qwen4-35b-a3b`、`qwen4-35b-a3b-uncensored`、`qwen3.8-flash-next`、`-uncensored`、`hy4-flash`）的默认终端 `meta.machineId = container`：新对话自动选容器终端；
  选了终端的新对话里 Code Interpreter 默认关闭（Open WebUI 的设计，终端取代它），需要时在对话里再打开。
- **确认方式**：Open WebUI 只有“每个对话一个”审批模式（full / ask / auto），没有按工具或按终端的设置。
  `chat.tool_permissions.enable = true`，auto 关闭，所以界面默认是 full：两个终端和生图等其他工具都不用确认，
  需要确认时在对话里把审批模式改成 ask。
  **2026-11-29 用户决定取消本机终端的逐次批准**（“希望跟 docker 命令行一样自动批准”）：全局过滤函数 `machine_approval_guard`
  改为停用（inactive、非 global，代码和 valves 保留在 Open WebUI 里），连接名从“Mac mini 本机（每次确认）”改为“Mac mini 本机”；
  `set_terminals.py apply` 不再安装或激活它。11-26～11-29 它在请求选 `mac-mini` 时把该轮强制改成 ask（选了 full 也一样，
  批准、续跑、子代理、自动化都受它管）。
  重新启用：在 `clients/open-webui/` 目录把脚本经 ssh 从 stdin 送到 Mac mini 上执行 `docker exec -i -e OT_FILTER_SOURCE="$(cat machine_approval_guard.py)" open-webui python - guard-on < set_terminals.py`
  （激活 + global，连接名改回“（每次确认）”；函数还在时不需要 `OT_FILTER_SOURCE`），再停用用 `guard-off`。
  11-29 实测（`test_terminals.py host|container`，full 模式）：本机 5 次调用、容器 6 次调用，都没有暂停、零批准，PASS。
  11-29 改动前的备份：容器内 `/app/backend/data/{config-backup,function-backup}-20261129-noapproval.json`、`webui.db.20261129-noapproval`。
- **容器终端的隔离**：uid 1000、无任何 capability、`no-new-privileges`（镜像里 user 的免密 sudo 因此失效）、根文件系统只读、
  不挂 docker.sock、不映射宿主端口；可写的只有 `~/workspace`（唯一的宿主目录）、`/home/user`（命名卷 `open-terminal-home`，
  `pip install --user`、git 配置、缓存都在这里，重建容器不丢）和 `/tmp`（tmpfs 1 GB）；限 2 CPU、3 GB 内存、512 进程。
  网络：容器加入 `netguard` 小容器的网络命名空间；`netguard` 只在 docker 网络 `owui-terminal` 上（另一个成员是 open-webui），
  只有它有 NET_ADMIN，用 iptables 拒绝终端发起的、去往私有 / 宿主 / 局域网 / 保留网段的新连接，公网放行，IPv6 关闭。
  这样做的原因：Open WebUI 信任自己 8080 端口上的 `X-authentik-email` 请求头（认证由 SWAG + Authentik 做），
  能直连 open-webui:8080 的进程就能冒充管理员；终端和 open-webui 在同一网络，所以必须在网络层挡住。
  2026-11-26 实测：open-webui、`ipv6` 网络上的 lobechat / authentik-postgresql / swag / llm-mcp、宿主（含本机终端端口）、
  局域网全部连不上，iptables 改不了；pypi、github 可以访问。
- **本机终端**：uv 建的独立 venv（不碰系统 Python）；desktop / browser 关闭（macOS 上 desktop 默认就是控制真实桌面）；
  `claude`、`codex`、`hermes` 等编码 agent 的发现被关掉（`OPEN_TERMINAL_*_COMMAND=/usr/bin/false`），否则它们会作为模型出现，
  以宿主用户身份自主运行（11-26 关掉时的理由是它们绕过逐次确认；11-29 起终端本身也不确认了，仍保持关闭）。
  不用确认意味着模型在本机终端里的命令（Homebrew、launchd、`~/docker` 配置）会直接执行，只在确实要改宿主时选它。
  局域网其他机器连不上（只绑 loopback），容器终端也连不上（防火墙）；open-webui 经 OrbStack
  的 `host.docker.internal` 访问。launchd 下的进程没有“完全磁盘访问”，碰不到桌面、文稿、下载等受保护目录。

文件（Mac mini；本仓库外的部署副本在 `clients/open-terminal/`，不公开）：

| 项 | 位置 |
| --- | --- |
| 容器终端 compose / 防火墙 | `~/docker/compose/ai/open-terminal/{compose.yaml,netguard.sh}` |
| 容器终端 key | `~/docker/config/open-terminal/open-terminal.env`（600；Open WebUI 连接里存同一个） |
| open-webui compose | `~/docker/compose/ai/open-webui/compose.yaml`：多加网络 `owui-terminal`（镜像仍是 `:main`，watchtower 照常更新） |
| 本机终端 | `~/.local/share/open-terminal-host/{venv,run.sh}`，key `~/.config/open-terminal-host/api-key`（600） |
| 本机终端 LaunchAgent | `~/Library/LaunchAgents/com.local.open-terminal-host.plist`，日志 `~/Library/Logs/open-terminal-host/` |
| Open WebUI 设置 | `clients/open-webui/set_terminals.py`（show / backup / apply / rollback / guard-off / guard-on）、过滤函数 `machine_approval_guard.py`（11-29 起停用，`guard-on` / `guard-off` 切换）、验收 `test_terminals.py`（`container` / `host`，full 模式下都应零批准直接执行） |

启停：

```sh
# 容器终端
cd ~/docker/compose/ai/open-terminal && docker compose up -d      # 停：docker compose down（工作目录、home 卷保留）
# 本机终端
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.local.open-terminal-host.plist   # 启动
launchctl bootout  gui/$(id -u)/com.local.open-terminal-host                                  # 停止
```

只想暂时禁用某个终端：管理员设置 → Machines 里关掉该连接。改 netguard 规则后要 `docker compose up -d --force-recreate`
（两个容器一起重建：终端共享 netguard 的网络命名空间）。

回滚（全部可逆）：

1. Open WebUI：`docker exec -i open-webui python - rollback < set_terminals.py`（删两个连接、`tool_permissions.enable` 恢复原值、
   删过滤函数、模型去掉 `machineId`）；备份 `/app/backend/data/{config-backup,model-backup}-20261126-terminals.json`、
   `webui.db.20261126-terminals`。
2. 本机终端：`launchctl bootout …` 后删 plist 和 `~/.local/share/open-terminal-host`、`~/.config/open-terminal-host`。
3. 容器终端：`docker compose down -v`（`-v` 连 home 卷一起删；工作目录 `~/docker/data/ai/workspace` 不会被删）。
4. open-webui 网络：`docker network disconnect owui-terminal open-webui`，compose 换回同目录的 `compose.yaml.bak-20261126-terminals`，
   最后 `docker network rm owui-terminal`。

## Open WebUI：ChatGPT 套餐（Sign in with ChatGPT，2026-11-26）

用 OpenAI 官方的 [Sign in with ChatGPT 套餐额度](https://developers.openai.com/siwc/token-sharing-open-source)
（OAuth scope `chatgpt.tokens.use.direct`）在 Open WebUI 里用 ChatGPT 订阅里的模型。这是 OpenAI 给开源、个人自托管工具的公开流程：
首次登录时动态注册 client（`client_id=dynamic_agent_client`），不需要 API key 和审批；推理走公开的 `POST /v1/responses`。

```
Open WebUI（第 2 个 OpenAI 连接，API 类型 Responses，前缀 chatgpt）
  → http://openai-plan:8000/v1（Mac mini 容器 openai-plan，docker 网络 owui-openai）
  → https://api.openai.com/v1/responses（Bearer = 用户的 SIWC access token）
```

- **为什么中间要有代理**：Open WebUI 有 Responses 连接类型，但直连过不去：access token 一小时过期，而连接里的 key 是静态的；
  这条套餐通道要求每个请求都是 `store:false` + `stream:true`，Open WebUI 的标题／标签等后台请求却是非流式的，还会带上不支持的字段
  （`max_output_tokens`、`temperature`、`metadata`、任务参数里的 `chat_template_kwargs` 等）；`/v1/models` 返回的是 `{"models":[{slug,…}]}`
  而不是 `{"data":[{id}]}`；函数工具要放进 namespace。代理只做这几件事：换上新 token（刷新串行，轮换后的 refresh token 原子写入 600 文件），
  强制 `store:false` / `stream:true`（非流式调用方拿到 `response.completed` 里的完整响应），只保留支持的顶层字段，
  `reasoning_effort` → `reasoning.effort`，`reasoning.summary=auto`（界面显示思考摘要），请求加密的 reasoning 以便 `store:false` 下回放，
  去掉回放条目的 id、`system` → `developer`，函数工具收进一个 namespace（`SIWC_TOOL_MODE=plain` 可关掉），改写模型列表，把套餐错误码转成中文提示。
  只接受 `/v1/responses`（连接必须是 Responses 类型）。代码 `clients/openai-plan/siwc.py`（只用标准库，不公开）。
- **可见性**：不建模型记录，所以 `chatgpt.*` 模型只有管理员看得到；不改默认模型（仍是 Flash-Next）、不改任务模型、不改其他连接。
  条款要求套餐只用于本人的请求，所以不要把这些模型共享给其他用户或群组。
- **能力**：流式输出；文字、图片（data URL）、文件输入；原生函数调用（终端、MCP 等 Open WebUI 工具）；推理强度用高级参数里的 `reasoning_effort`。
  不支持：OpenAI 托管工具（生图、文件检索、Code Interpreter、托管 MCP、computer use）、音视频输入、`temperature` / `top_p` / `max_tokens`（代理会丢掉）。
- **额度**：Plus 的 5 小时额度与其他用套餐的应用共用，Pro 只受每周额度限制；可在 [ChatGPT 设置 → Usage](https://chatgpt.com/settings/usage)
  给这个应用设每周上限。超限时对话里显示“ChatGPT 套餐额度已到上限…”（`subscription_sharing_usage_limit_exceeded`，429），不会自动转成按量计费。
- **后台任务**：任务模型为空，等于用当前对话模型（见上表“任务模型”一行），所以 ChatGPT 对话的标题、标签、追问也发给同一个 ChatGPT 模型，
  会占少量套餐额度。如果不想这样，可以在管理员设置 → 界面里关掉追问；或者把外部任务模型设成某个本地模型，但这会影响所有对话
  （11-26 撤掉的就是这种设置：会把 uncensored 换出去）。
- **隔离**：容器官方 `python:slim`（不固定，watchtower 跟随最新 Python）、uid 1000、无 capability、`no-new-privileges`、只读根、不挂 docker.sock、
  不映射端口；`owui-openai` 网络里只有 open-webui 和它。容器终端连不到它（2026-11-26 实测：域名解析不到，IP 也被拒）。
  凭据在 Mac mini `~/docker/config/openai-plan/siwc/credentials.json`（600），用户账号下的进程可读，包括本机终端（`mac-mini`；2026-11-29 起不再逐次确认，模型选它时可以直接读到）。

文件（Mac mini；部署副本在 `clients/openai-plan/`，不公开）：

| 项 | 位置 |
| --- | --- |
| compose + 代码 | `~/docker/compose/ai/openai-plan/{compose.yaml,siwc.py}` |
| 代理 key | `~/docker/config/openai-plan/openai-plan.env`（600；Open WebUI 连接里存同一个） |
| SIWC 凭据 | `~/docker/config/openai-plan/siwc/`（700）：`host.json`（本机 `ext_agent_host_id`）、`credentials.json`（600）、`pending.json`（进行中的登录） |
| open-webui compose | 多加网络 `owui-openai`（备份 `compose.yaml.bak-20261126-openai-plan`） |
| Open WebUI 设置 / 验收 | `clients/open-webui/set_openai_plan.py`（show / backup / apply / rollback）、`test_openai_plan.py`（models / chat / image / tool / title） |

登录（一次；refresh token 30 天，每次刷新都会续期，代理空闲时每周刷新一次保持会话）：

```sh
# 以下都在 Mac mini 上运行（OrbStack 的 docker 在 ~/.orbstack/bin）
# 交互式（需要终端）：
docker exec -it openai-plan python /app/siwc.py login
# 两步式（不需要交互终端，可以由 agent 代跑；链接 24 小时有效）：
docker exec openai-plan python /app/siwc.py login-start          # 打印链接
#   浏览器打开链接 → 登录 ChatGPT → 同意“使用 ChatGPT 套餐” → 页面跳到 http://127.0.0.1:1455/auth/callback?…（打不开，正常）
docker exec -i openai-plan python /app/siwc.py login-finish <<< '<复制的整串地址>'
docker exec openai-plan python /app/siwc.py status               # 不打印任何 token
```

回调地址固定是 `127.0.0.1`（OpenAI 的要求），在哪台设备的浏览器上登录都一样：页面打不开，复制地址栏里的地址即可。
地址里的授权码只能用一次、几分钟内过期，而且离开 Mac mini 上保存的 PKCE verifier 就用不了。

登录后验收（open-webui 容器里，模拟界面对话）：`for p in models chat image tool title; do docker exec -i open-webui python - $p < test_openai_plan.py; done`。
如果 `tool` 报 `subscription_sharing_unsupported_capability`（tools），把 compose 里的 `SIWC_TOOL_MODE` 改成 `plain` 再 `docker compose up -d` 重测。
多轮回放：`docker exec -i -e EFFORT1=medium open-webui python - multi < test_openai_plan_multi.py`（两轮界面对话，第二轮由 Open WebUI
从数据库历史回放第一轮的 reasoning／函数调用）；`test_openai_plan_replay.py` 直接对代理发两次请求，检查同样的回放。

2026-11-26 验收结果（gpt-6.2-sol，effort low，namespace 模式，代理未改动）：

| 项 | 结果 |
| --- | --- |
| models | 10 个 `chatgpt.*`，显示名 `chatgpt.GPT-6.2-Sol` 等（前缀 + 套餐的 display_name） |
| chat | 流式 44 个事件，长度各不相同，约 4 s |
| image | 回答“红色”，约 3 s |
| tool | 容器终端 `run_command` 真实执行，namespace 模式可用，约 5 s |
| title | 非流式后台任务由代理聚合，约 2 s |
| 多轮回放 | 第一轮（medium）产生带 `encrypted_content` 的 reasoning 和函数调用；第二轮回放后上游接受并再次调用工具 |
| 可见性 | 没有模型记录，`BYPASS_MODEL_ACCESS_CONTROL` 未开，所以只有管理员能看到 |

流式说明：Responses 类型的连接在 socket.io 上逐条转发原生 `response:completion` 事件（`response.output_text.delta`），
`chat:completion` 只带开始和结束两次快照，所以检查流式要数前者（`test_openai_plan.py` 已改）。
effort low 时简单问题的 reasoning tokens 是 0，不产生 reasoning 条目。

登出：`docker exec openai-plan python /app/siwc.py logout`（吊销 refresh token，保留 client_id 和 host id）；也可以在 ChatGPT 设置里断开这个应用。

回滚：

1. Open WebUI：`docker exec -i open-webui python - rollback < set_openai_plan.py`（删掉第 2 个连接；全量配置备份
   `/app/backend/data/config-backup-20261126-openai-plan.json`）。
2. 先登出，再 `cd ~/docker/compose/ai/openai-plan && docker compose down`，删除 `~/docker/config/openai-plan`。
3. 网络：`docker network disconnect owui-openai open-webui`，open-webui compose 换回 `compose.yaml.bak-20261126-openai-plan`，
   最后 `docker network rm owui-openai`。

## Claude（Anthropic API，2026-11-30）

Key：Mac mini `~/docker/secrets/anthropic.secret`（按量计费的 API key）。

- **LobeChat**：内置的 Anthropic provider。`~/docker/config/lobechat/lobechat.env` 末尾加了 `ANTHROPIC_API_KEY`
  （备份 `lobechat.env.bak-20261130-anthropic`），然后只重建 `lobechat` 容器。模型列表用镜像自带的。
  这是服务端 key，所有 LobeChat 用户都能用。回滚：删掉那两行，再 `docker compose up -d --no-deps lobechat`。
- **Open WebUI**：Open WebUI 只支持 OpenAI / Ollama 两种协议，所以走 Anthropic 的 OpenAI 兼容层：第 3 个 OpenAI 连接
  `https://api.anthropic.com/v1`（Chat Completions，无前缀，标签 Claude），模型固定为 `claude-opus-5-5`、`claude-sonnet-5-5`、
  `claude-haiku-5-5` 和 `claude-fable-5-2`。没有建模型记录，所以只有管理员能看到。兼容层不支持 prompt caching
  等原生功能。脚本 `clients/open-webui/set_anthropic.py`（容器内运行，key 经 `docker exec -e ANTHROPIC_KEY` 传入，不打印），
  有 `show|apply|test|rollback` 几种模式，全量配置备份在 `/app/backend/data/config-backup-20261130-anthropic.json`。
  Opus 5.5 会先思考，`max_tokens` 太小时 content 为空。

## Qwen-Image ControlNet（2026-11-24）

三个 qwen-image 入口（`qwen-image-2.1-turbo`、`-turbo-pe`、`qwen-image-2.1`）接受两个可选字段，不带时输出与以前逐字节相同，客户端的默认设置都不变：

| 字段 | 说明 |
| --- | --- |
| `control_image` | **预处理好的**控制图（服务端不做预处理）：canny / depth / pose / HED / lineart / MLSD / scribble / grayscale。`/v1/images/generations` 里给 base64 或 data URL；`/v1/images/edits` 里是 multipart 文件，这时对 `image` 在 `mask` 透明处按控制图局部重绘（恰好 1 张图 + mask） |
| `control_strength` | 0–2，默认 1.0 |

不给 `size` 时画布按控制图比例，所以控制图最好就按想要的输出比例给（最大 2400×1792 面积）。不能和 `auto_mask` 同用。
Turbo 1 MP 约 10 s（无控制约 7 s），2048² 约 55 s。细节和数字：`reports/qwen-image.md` 8d 节。

**预处理在客户端做**（例子用 Python；mflux 在部署环境 `.venv` 里，客户端机器上要另装 `pip install mflux opencv-python`）：

| 控制类型 | 做法 |
| --- | --- |
| canny | `cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 100, 200)`（OpenCV） |
| depth | `mflux-save-depth --image-path photo.jpg`（Apple DepthPro，写出 `photo_depth.png`；第一次运行下载权重） |
| HED（软边缘） | `from mflux.models.hed.hed import HED; HED().edge_map(pil_image)`（MLX 推理，但加载 `lllyasviel/Annotators` 的 `.pth` 需要 **torch**） |
| OpenPose（人体姿态） | `from mflux.models.openpose.openpose import OpenPoseBody; OpenPoseBody().pose_map(pil_image)`（同上，需要 torch） |
| grayscale / scribble / lineart | 灰度图、手绘线稿直接当控制图 |

```sh
img=$(base64 -i edges.png)
curl -s http://127.0.0.1:8080/v1/images/generations -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d "{\"model\":\"qwen-image-2.1-turbo\",\"prompt\":\"a red brick house, photo\",\"control_image\":\"data:image/png;base64,$img\",\"control_strength\":1.0}"
curl -s http://127.0.0.1:8080/v1/images/edits -H "Authorization: Bearer $KEY" -F model=qwen-image-2.1-turbo \
  -F prompt='a person waving' -F image=@photo.png -F mask=@mask.png -F control_image=@pose.png
```

**哪些客户端能用**：Open WebUI、LobeChat、OpenClaw 的出图界面都只发 prompt / size（编辑时发图），**传不了 `control_image`**，在它们里面照常出图，不受影响。
要用 ControlNet，用上面的脚本 / curl 或自己的 OpenAI SDK 调用（`extra_body={"control_image": ...}`）。MCP `generate_image` / `edit_image` 目前也不转发这个字段（要用需在 `clients/mcp/server.py` 加参数，未做）。

## Fish Audio Drama 3：多段参考音频（2026-11-29）

`fish-drama-3`（独占入口，加载时卸下聊天模型）的 `POST /v1/audio/speech` 除了单段 `ref_audio` + `ref_text`，还接受**数组**：
每段参考一个文字稿，数量必须相同。文字稿以 `<|speaker:k|>` 开头就把这段声音给说话人 k（0–15），正文里用同样的标签切换；
不带标签的参考都算说话人 0（同一个人给几段素材也可以）。这就是官方 Drama 3 的用法（fish-speech 客户端 `--reference_speaker`：
由标签决定角色，参考的顺序无关）。单段参考、内置音色、不给参考的请求与以前逐字节相同。

| 字段 | 说明 |
| --- | --- |
| `ref_audio` | base64 / data URL（ffmpeg 能读的格式都行），或它们的数组 |
| `ref_text` | 对应的准确文字稿；数组时与 `ref_audio` 等长，可带 `<|speaker:k|>` 前缀 |
| `ref_speaker` | 可选：整数或整数数组（0–15），等于给文字稿加 `<|speaker:k|>` 前缀（文字稿已有不同标签则 400） |
| `voice` | 也可以是内置音色数组，如 `["en", "zh"]`：第 i 个是说话人 i |

限制（只留真实约束，依据见 `services/tts/server.py` 的 `DRAMA_REF_*` 注释和 `reports/tts.md` Drama 3 节）：每段 **≥ 1 s**，合计 **≤ 60 min**
（首段时间：60 min 约 140 s，再长会超过 SWAG 的 240 s 读超时）；单段长度和段数不另设上限（2026-11-29 起长参考分块编码，单段 60 min 也可以）。
超出、数量不一致、坏 base64 / 不能解码、标签越界都返回 400。**效果建议**：每个声音 10–30 s 干净录音就够
（fish-speech 的说法），44.1 kHz 以上更好（输出带宽跟随参考）；参考越长首次越慢（合计 10 min 首段约 16 s，60 min 约 133 s），
同一组参考再次请求走模型缓存（最近 4 组），首段 0.2–0.8 s。实测 3 段参考（两男一女）时，按标签单人生成 12 次里 11 次音色归属正确，
1 次把两个男声弄混（模型本身的随机性，换 seed 即可）；声音差别越大越稳。

```sh
a=$(base64 -i anna.wav); b=$(base64 -i ben.wav)
curl -s http://127.0.0.1:8080/v1/audio/speech -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -o scene.mp3 -d "{
  \"model\": \"fish-drama-3\",
  \"input\": \"<|speaker:0|> Are you coming? <|speaker:1|> [sighs] Give me a minute.\",
  \"ref_audio\": [\"$a\", \"$b\"],
  \"ref_text\": [\"<|speaker:0|> Transcript of Anna's clip.\", \"<|speaker:1|> Transcript of Ben's clip.\"]}"
```

MCP `speak` 也接受 `reference_audio` / `reference_text` 列表（每项 `att:N`、URL 或 data URL），原样转发。

## 人声分离（`POST /v1/audio/separations`，2026-11-29）

`bs-roformer-leap-xe`（BS-Roformer Leap Xe，MVSEP 公开可下载单模型第一）把歌曲分成人声和伴奏（伴奏 = 混音 − 人声）。
llama-swap 没有这个路由，由网关改写到该入口；按需加载（0.02 s），与 Flash-Next 同驻。一首 4 分钟的歌约 12 s（15–22 倍实时）。
**不限时长、不限上传大小**（2026-11-29 起；内存与长度无关，只在临时盘剩余不足 20 GB 时返回 507）。
详细数字见 `reports/bs-roformer.md`（私有）与 `docs/models.md`。

multipart/form-data 字段（`Content-Length` 或 chunked 上传均可）：

| 字段 | 说明 |
| --- | --- |
| `file` | 必填：ffmpeg 能读的任何音频或视频（取音轨），任意长度 |
| `stems` | `both`（默认）、`vocals`、`instrumental`（模型只预测人声，伴奏 = 混音 − 人声） |
| `output_format` | `wav`（默认）、`flac`、`mp3`、`aac`（别名 `m4a`）；字段别名 `format` |
| `bitrate` | 仅 mp3 / aac：kbit/s，默认 320（各编码器在 44.1 kHz 的最高值；aac 单声道最高 256）；任意正数，编码器取最近的合法码率（lame 32–320，AAC 立体声 64–320） |
| `response_format` | `json`：单轨也返回 JSON |
| `model` | 可省略；给了必须是 `bs-roformer-leap-xe` |

输出就是模型本身的输出：**44.1 kHz**（模型采样率；其他采样率的输入先由 ffmpeg 重采样到 44.1 kHz，不提供输出采样率参数），
声道数同输入（单声道输入输出单声道 = 模型两声道的平均；> 2 声道先下混为立体声，模型只分离立体声）。各格式取它能存的最多信息：

| `output_format` | 内容 | Content-Type |
| --- | --- | --- |
| `wav`（默认） | 32 位浮点 PCM，**不截断**（伴奏可能略超 ±1.0），> 4 GiB 时为 RF64 | audio/wav |
| `flac` | 24 位整数（FLAC 不能存浮点：浮点 → 整数量化并截断到 ±1.0；32 位 FLAC 需 ffmpeg 实验编码器、libsndfile 读不了） | audio/flac |
| `mp3` | libmp3lame CBR 320 kbit/s，浮点输入 | audio/mpeg |
| `aac` | AudioToolbox AAC-LC（`aac_at`）CBR 320 kbit/s，MP4 容器（.m4a） | audio/mp4 |

**默认值变更（2026-11-29）**：原来默认 `flac` 16 位、`wav` 也是 16 位、mp3 默认 320（MCP 用 192）；现在默认 `wav` 32 位浮点，
不再提供 16 位输出（要小文件用 `flac` 24 位或 mp3 / aac）。60 分钟、512 MB、mp3 码率 64–320 的限制已去掉。

单轨直接返回音频文件；`both` 返回 JSON：
`{"object": "audio.separation", "model", "sample_rate", "channels", "duration", "processing_seconds", "stems": {"vocals": {"format", "content_type", "data"}, "instrumental": {...}}}`，
`data` 为 base64。响应头 `X-Audio-Duration`、`X-Processing-Seconds`。JSON 形式处理超过 30 s 时立刻回 200 并每 15 s 发一个空格
（JSON 前导空白合法，chunked 传输），防止 SWAG 的 240 s 读超时；此后的失败以 `{"error": ...}` 作为正文返回。单轨音频无法这样保活：
经公网域名（SWAG）时单轨请求的处理须在 240 s 内完成（约 80 分钟音频），更长的用 JSON 形式或内网 `:8080`（无超时）。

```sh
# 只要伴奏（卡拉 OK），32 位浮点 WAV（默认）
curl -s http://127.0.0.1:8080/v1/audio/separations -H "Authorization: Bearer $KEY" \
  -F file=@song.mp3 -F stems=instrumental -o instrumental.wav
# 两轨 flac 24 位（JSON），解出文件
curl -s http://127.0.0.1:8080/v1/audio/separations -H "Authorization: Bearer $KEY" \
  -F file=@song.m4a -F output_format=flac \
  | python3 -c 'import json,sys,base64; d=json.load(sys.stdin); [open(k+".flac","wb").write(base64.b64decode(v["data"])) for k,v in d["stems"].items()]'
```

MCP 工具 `separate_vocals(audio="", stems="both", output_format="wav")`：`audio` 留空 = 对话里最新的音频（没有则最新视频）附件，
或 `att:N`、URL、data URL；默认返回 32 位浮点 WAV（立体声每轨约 21 MB/分钟），可选 flac / mp3 / aac。在 Open WebUI 里存进对话文件库
并用 `display_file` 显示为播放卡片，其他客户端内联音频。

## 语音转写：第二批模型（2026-11-29）

和 `qwen3-asr-1.7b`／`whisper-large-v3` 同一个接口 `POST /v1/audio/transcriptions`（multipart：`file`、`model`、`response_format`
json | text | srt | vtt | verbose_json），按需加载，空闲 600 s 卸载。处理超过 30 s 的 JSON 请求立即回 200 并每 15 s 发一个空格保活。

| `model` | 适合 | 默认输出 | 与 Flash-Next 同驻 |
| --- | --- | --- | --- |
| `fireredasr2-aed` | 普通话、英语、中英混说、方言；长音频 | `verbose_json`：带标点的句子、词级时间戳与置信度 | 是（10,000） |
| `fireredasr2-aed-lid` | 同上，另给每段语种／方言 | 同上 + `language` | **否**（14,000，加载时卸下 Flash-Next） |
| `parakeet-ultra` | 英语及 24 种欧洲语言（**不支持中文**），带标点、大小写 | `json`；`verbose_json` 有 words / tokens | 是（6,000） |
| `thewhisper-large-v3-turbo` | 多语种（Whisper turbo 微调），建议给 `language` | `json`；`timestamp_granularities[]=word` 给词级时间戳 | 是（4,000） |

**FireRedASR2-AED**（官方 FireRedASR2S 管线：FireRedVAD → AED 束搜索 → CTC 词时间戳 → FireRedPunc → FireRedLID）。`verbose_json` 字段：
`text`、`language`、`segments`（带标点的句子：`start`、`end`、`text`、`confidence`、`language`、`utterance`）、`words`（`word`、`start`、`end`、
`confidence`）、`utterances`（送进模型的每一段：`text`、`confidence`、`token_confidences`、`language`、`language_confidence`）、`vad_segments`、
`timings`。可选字段（全部有默认值）：

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `vad` | true | false = 整段送模型（模型训练长度 ≤ 60 s，位置表到 200 s 为止，更长请保持 VAD） |
| `segments` | — | JSON `[[start, end], ...]`（秒）：只转写这些区间，不跑 VAD |
| `merge_seconds` | 15 | 相邻 VAD 段连同中间停顿合成不超过这么长的一段再送模型；0 = 官方逐段（VAD 在句内 200 ms 停顿处也会切，上下文丢失：zh100 CER 2.93% vs 2.06%） |
| `merge_gap` | 不限 | 停顿超过这么多秒就不合并 |
| VAD 参数 | 官方 | 同 `/v1/audio/vad`：`speech_threshold` 0.4、`min_silence_frame` 20、`max_speech_frame` 2000 等 |
| `punctuation`、`lid` | true | 关掉标点／语种（`fireredasr2-aed` 本来就不加载 LID，`language` 为 null） |
| `beam_size`、`nbest`、`softmax_smoothing`、`length_penalty`、`eos_penalty`、`decode_max_len` | 3、1、1.25、0.6、1.0、0 | 官方解码参数 |
| `batch_size` | 16 | 每批最多几段；只影响速度与内存（另按长度平方限制，超出 GPU 上限时自动对半拆批） |

`language`／`prompt`／`temperature` 接受但不使用（模型自己识别语言，束搜索解码）。

**Parakeet-Ultra**：`chunk_seconds`（默认 60）、`overlap_seconds`（默认 5）：长音频按块解码再合并（3 小时 32 s）。`verbose_json` 的
`segments` 是句子，`words`／`tokens` 带时间戳，没有置信度。

**TheWhisper turbo**：解码时不用时间戳 token（这个检查点在时间戳模式会丢掉第一个词）；超过 30 s 的音频在 FireRedVAD 语音段处切成 ≤ 30 s 的片段。
长英文访谈里会把附和声（“yeah”“okay”）也转写出来。

```sh
curl -s http://127.0.0.1:8080/v1/audio/transcriptions -H "Authorization: Bearer $KEY" -F model=fireredasr2-aed -F file=@talk.m4a
curl -s http://127.0.0.1:8080/v1/audio/transcriptions -H "Authorization: Bearer $KEY" -F model=parakeet-ultra \
  -F response_format=verbose_json -F file=@podcast.mp3
```

## 音频分析（`audio-analysis`，2026-11-29）

一个 llama-swap 入口 `audio-analysis` 承载下列 14 个小模型（同一进程，启动时全部加载，第一次请求约 10–12 s；容量 11,000，与 Flash-Next 同驻；
空闲 600 s 后卸载）。llama-swap 没有这些路由，由网关改写到 `/upstream/audio-analysis/...`；请求里的 `model` 字段在入口内选模型（不给则用
每个接口的默认模型）。**GPU 计算一次一个请求**（所有模型共用一把锁，内存峰值 = 最大的单个请求；上传、解码并行），并发请求排队即可
（`concurrencyLimit` 64），同一请求里的多段 / 多窗口成批计算。数字与正确性对照见 `docs/performance.md`“音频分析”。
适合数据集流水线：一次请求传一个长文件 + `segments`，或多个 `file`，比逐条小请求快得多。

| 接口 | `model`（默认在前） | 输出 |
| --- | --- | --- |
| `POST /v1/audio/alignments` | `qwen3-forcedaligner-0.6b`、`qwen3-forcedaligner-ultra` | 每个字（中日韩）/ 词的起止时间，80 ms 一档；Ultra 再细化到 10 ms 级 |
| `POST /v1/audio/vad` | `firered-vad`、`silero-vad` | 每 10 ms（Silero 32 ms）一帧的说话概率 + 说话区间 |
| `POST /v1/audio/events` | `firered-aed` | 每 10 ms 一帧的 speech / singing / music 概率 + 各自区间 |
| `POST /v1/audio/speaker-embeddings` | `redimnet2-plus`、`redimnet2-b6-cnc` | 每段 / 每窗一个 192 维说话人嵌入（L2 归一化）+ 原始范数 |
| `POST /v1/audio/tags` | `ced-base` | 每段 / 每窗 AudioSet 527 类的概率 |
| `POST /v1/audio/diarizations` | `nemotron-3-diarization` | 最多 8 个说话人每 10 ms 的概率（可重叠）+ 区间 |
| `POST /v1/audio/quality` | `audiobox-aesthetics`、`utmosv2`、`squim`、`tts-suitability`、`brouhaha` | CE/CU/PC/PQ（1–10，含每 10 s 窗口）；MOS（1–5）；SQUIM MOS + STOI／PESQ／SI-SDR；是否适合作 TTS 训练数据；每 16.875 ms 的说话概率、SNR、C50 清晰度（混响） |

**通用请求格式**：`multipart/form-data`（`file=@a.wav`，可重复传多个 `file`；其他字段为文本，JSON 值写成字符串）或 `application/json`
（`{"audio": "<base64 或 data: URL>" 或它们的数组, 其他字段}`；JSON 里的字符串绝不会被当作本地路径或 URL 打开）。
音频：ffmpeg 能读的任何格式、任何长度（视频取第一条音轨）。所有模型都是 16 kHz 单声道：其他采样率由 ffmpeg 在内存里重采样到
16 kHz，多声道取各声道平均（不落盘、不返回音频）。

| 通用字段 | 说明 |
| --- | --- |
| `model` | 见上表；给了别的接口的模型返回 400 |
| `segments` | JSON 列表：`[start, end]` 或 `{"start", "end", "file", ...}`（秒；`file` = 第几个上传文件，默认 0）。只处理这些区间；对象里的其他键原样带回（对齐接口用 `text` / `language`） |
| `window`、`hop` | 秒。把每个区间（或整个文件）切成长 `window`、每 `hop` 一个的窗口（嵌入、标签、质量分）；窗口完整落在区间内，短于一个窗口的区间整段算一个 |
| `encoding` | `float`（默认，JSON 数字，9 位有效数字 = float32 精确值）或 `base64`（小端 float32 的 base64，大数组更小更快） |
| `batch_size` | 批大小（嵌入默认 16、标签 32、质量 16）；只影响速度和内存。上限按内存：嵌入一批 ≤ 16 × 1.5 s 样本、标签 ≤ 32 × 10.1 s 样本、质量 ≤ 16 个 10 s 窗口，更大的值按上限处理 |

返回 JSON 都带 `model`、`durations`（每个文件秒数）、`sample_rate`（16000）、`encoding`、`timings`（解码 / 模型秒数）。处理超过 30 s 的请求
立即回 200 并每 15 s 发一个空格保活（JSON 前导空白合法，经 SWAG 的 240 s 读超时也不断），之后的失败以 `{"error": ...}` 作为正文。
错误：参数不对 400，模型名不存在 404，单个请求需要的 GPU 内存超过服务上限 507（最坏的 16 段 × 60 s 嵌入单独发在上限内，+10.4 GiB；和其他大请求同时排队时可能 507，重试或用 ≤ 30 s 的段）。

### 强制对齐 `/v1/audio/alignments`
字段：`text`（每个文件一条，顺序对应；或在 `segments` 的每个对象里给 `text`）、`language`（可选：ISO 代码或模型的语言名，11 种：
Chinese、Cantonese、English、German、Spanish、French、Italian、Portuguese、Russian、Korean、Japanese；不给按中文规则处理，中英混合同样适用：
汉字逐字、其他按空格分词；日语 / 韩语必须给，分词规则不同）。标点不参与对齐。
返回 `items[]`：`{file, start, end, language, text, units: [{text, start, end}], raw_boundaries, confidence}`。时间为文件内绝对秒；`units` 是官方结果
（模型逐边界 argmax 后做单调修正）；`raw_boundaries` 是修正前的边界（每个单元两个：起、止），`confidence` 是每个边界所选 80 ms 档的 softmax
概率，可用来找对不准的字。**单段不超过 400 s**（模型时间戳只有 5000 档 × 80 ms；训练与官方说明为 5 分钟以内），更长的音频按句或按 ASR 分段传
`segments`。

`qwen3-forcedaligner-ultra`（17slever17，官方对齐器微调 + Local Head）：同样的字段，另有 `refine`（默认 true：Local Head 把每个边界在 80 ms
档内细化；false = 只用微调后的对齐器）；返回多 `coarse_units`（细化前）和 `refinement_ms`（每个边界的修正量）。与官方运行时 FP32 对照：
8498 个边界 99.81% 差 ≤ 1 ms。100 句 4.5 s（不细化 1.8 s）。

### VAD `/v1/audio/vad` 与音频事件 `/v1/audio/events`
默认就是官方参数，全部可改：`smooth_window_size` 5、`speech_threshold` 0.4（事件另有 `singing_threshold` 0.5、`music_threshold` 0.5）、
`min_speech_frame` / `min_event_frame` 20、`max_speech_frame` / `max_event_frame` 2000、`min_silence_frame` 20、`merge_silence_frame` 0、
`extend_speech_frame` 0、`chunk_max_frame` 30000（单位都是 10 ms 帧）；`probabilities=none` 不返回帧概率。
返回 `files[]`：VAD `{duration, frames, segments: [[start, end]...], ratio, probabilities}`；事件
`{duration, frames, events: {speech|singing|music: {segments, ratio, probabilities}}}`。`ratio` = 超过阈值的帧占比。
官方推理把长音频每 300 s（30000 帧）切开分别算，切点前后几帧的概率与整段计算略有不同，与官方一致保留。

`silero-vad`（Silero VAD v6，CPU）：官方 `get_speech_timestamps` 的参数全部可改：`threshold` 0.5、`neg_threshold`（默认 threshold − 0.15）、
`min_speech_duration_ms` 250、`max_speech_duration_s` 不限、`min_silence_duration_ms` 100、`speech_pad_ms` 30、`min_silence_at_max_speech` 98、
`use_max_poss_sil_at_max_speech` true；帧 32 ms，区间按样点精度，与官方逐个区间相同。60 分钟 7.4 s（FireRedVAD 2.3 s）。

### 说话人嵌入 `/v1/audio/speaker-embeddings`
默认 `redimnet2-plus`（ReDimNet2+，对信道 / 编码失配更稳）；`redimnet2-b6-cnc` = ReDimNet2-B6 官方发布的 VoxBlink2 + VoxCeleb2 + CN-Celeb2
混训版（中文说话人更多；VoxCeleb1-O EER 0.26 %，CN-Celeb EER 3.59 %）。默认模型待试点比较后再定。不给 `segments` / `window` 时整个文件一个嵌入。
返回 `items[]`（每段 / 每窗的 `file, start, end` 及 `segments` 对象里的其他键）、`embeddings`（n × 192，已 L2 归一化，余弦 = 点积）、`norms`
（归一化前的范数）。**单段不超过 60 s**（模型说明的上限；内存随长度增长：16 段 60 s 峰值约 9.9 GiB），更长的用 `window` / `hop`。
例：`-F window=1.5 -F hop=0.5 -F encoding=base64`。速度：等长窗口成批最快（1.5 s 窗约 83 窗/s，16 段 30 s 约 290 倍实时）；长度各不相同的整句
每种长度单独算一次（不能补零合批，会改变统计池化），100 句约 13–20 s（约 35 倍实时）。

### 音频标签 `/v1/audio/tags`
返回 `labels`（527 个 AudioSet 类名）、`items[]`、`probabilities`（n × 527，sigmoid 概率）；`top_k=5` 另在每项加 `top`。任意长度：超过 10.1 s 的段
按模型自己的方式切成 10.1 s 块、对全部块的特征取平均（模型训练长度 10 s；要时间分辨率就用 `window`）。

### 分说话人 `/v1/audio/diarizations`
`threshold`（默认 0.5）。返回 `files[]`：`{segments: [{speaker, start, end}], speakers, frames, probabilities}`；`probabilities` 为 frames × 8，
说话人编号按首次出现排序；同一时刻多个说话人超过阈值即重叠说话。任意长度（模型按 30.4 s 块流式处理，带说话人缓存）。
说话人编号只在一个请求内有意义；跨文件比对用说话人嵌入。在 MPS 上计算，与 NeMo 原版 FP32 的帧判决差 ≤ 0.1 %（60 分钟 3.2 s）。

### 质量分 `/v1/audio/quality`
`audiobox-aesthetics`（默认）：每段 `scores {CE, CU, PC, PQ}`（内容喜爱度、内容有用度、制作复杂度、制作质量，1–10）及 `windows`（每 10 s 窗口
各轴的分数；段分 = 窗口按实际长度加权平均）。`utmosv2`：每段 `scores {MOS}`（自然度 1–5）；可选 `num_repetitions`（默认 1，官方默认：
随机取一段计算）、`seed`（默认 0，同请求同结果）、`domain`（默认 `sarulab`）、`remove_silent_section`（默认 true）。UTMOSv2 单次取样
波动较大（实测同一句换种子差 0.3–0.6），排序用建议 `num_repetitions` ≥ 5。两者都只适合排序，不宜作硬门槛。
UTMOSv2 逐段计算（约 0.35 s／段，`num_repetitions` 成倍增加），大批量时比 Audiobox（60 分钟 4.4 s）慢得多。

`squim`（TorchAudio-Squim，CPU）：每段 `scores {MOS, STOI, PESQ, SI_SDR}`；MOS 需要一条不配对的干净参考（NMR），默认 torchaudio 教程那条
LibriSpeech，`reference_file=N` 改用第 N 个上传文件（它自己不打分）。模型对整段做注意力（内存随长度平方增长），超过 `chunk_seconds`
（默认 30，0 = 整段）的段切成等长块分别算，段分 = 按长度加权平均，另返回 `chunks`。CPU 上约 0.3 s／句、30 s 块 1.9 s（100 句 35 s）。
`tts-suitability`（lab260 TTS-Suitability-Classifier）：每段 `label`（`tts`／`not_tts`）、`scores {p_tts, p_not_tts}`、`logits`、`chunks`（官方按 10 s
块取平均；短于 10 s 的段 logits 偏小，照官方实现）。公开评测很少，只宜粗筛。60 分钟 9 s。

`brouhaha`（Brouhaha，Lavechin et al. 2023，MIT；2026-11-30）：盲估计，每 16.875 ms 一帧给出说话概率 `vad`、语音对噪声比 `snr`（dB，
−15…80）和 C50 清晰度 `c50`（dB，−10…60：冲激响应前 50 ms 与其后能量之比，**越低越混响**；近讲干声通常 > 40，开了混响效果器的人声
约 15–25）。用来找混响（房间或效果器）与底噪。每段（不给 `segments` 时每个文件）当作一个输入，按官方方式 6 s 窗、`step`（默认 0.6 s）
滑动、Hamming 加权平均；任意长度（4 小时整轨一次请求即可）。
返回 `items[]`：`scores {C50, C50_p10, C50_mean, SNR, SNR_mean, speech_ratio, speech_frames}`（C50／SNR 取 `vad` ≥ `onset` 的语音帧，
`onset` 默认 0.78 = 官方阈值；语音帧少于 10 帧时取全部帧）、`frames {vad, snr, c50}`（`frames=none` 不返回）、可选 `grid`
（`grid=1` → 每 1 s 一格的 `speech_ratio`、语音帧 C50／SNR 中位数；语音帧少于 5 帧的格取全部帧，用 `speech_ratio` 屏蔽）。
帧 i 覆盖样点 [270 i, 270 i + 991)。与官方 brouhaha-vad（pyannote.audio 3.3，CPU FP32）对照：221 段 + 60 分钟整段帧数全部一致，
C50 最大差 0.007 dB（MPS）。`batch_size`（6 s 窗，默认 32，上限 64）。60 分钟 7.0 s（约 510 倍实时），100 段 15 s 共 2.0 s；4 小时整轨约 30 s（按 60 分钟外推）。

```sh
# 对齐：一条长录音 + 已知分段文字
curl -s http://127.0.0.1:8080/v1/audio/alignments -H "Authorization: Bearer $KEY" -F file=@talk.flac \
  -F 'segments=[{"start": 12.3, "end": 18.9, "text": "今天我们聊一聊"}, {"start": 19.0, "end": 27.5, "text": "next topic"}]'
# 帧级 speech / singing / music，概率用 base64
curl -s http://127.0.0.1:8080/v1/audio/events -H "Authorization: Bearer $KEY" -F file=@stream.m4a -F encoding=base64
# 1.5 s 窗 0.5 s 步的说话人嵌入
curl -s http://127.0.0.1:8080/v1/audio/speaker-embeddings -H "Authorization: Bearer $KEY" -F file=@vocals.wav \
  -F window=1.5 -F hop=0.5 -F encoding=base64
# 整轨混响时间线：每 1 s 一格的 C50 / SNR / 说话占比，不要逐帧数组
curl -s http://127.0.0.1:8080/v1/audio/quality -H "Authorization: Bearer $KEY" -F file=@vocals.wav -F model=brouhaha \
  -F grid=1 -F frames=none -F encoding=base64
```

Mac mini 流水线接入要点：网关地址 `http://<Mac Studio>:8080`（或经 SWAG 的公网域名），`Authorization: Bearer <key>`；长文件直接上传
（multipart，任意长度，3 小时的 VAD / 分说话人 / 标签都在 10 s 内），大数组用 `encoding=base64`；同一 GPU 一次一个请求，客户端并发 2–4 个
即可让解码与计算重叠，更多只会排队。


## MCP 服务（`clients/mcp/server.py`）

把本机模型包装成 MCP 工具（streamable HTTP，`/mcp`，Bearer 令牌）。工具：`list_models`、`chat`、`web_search`、`fetch_url`、
`generate_image`／`edit_image`、`generate_video`／`extend_video`／`get_video`、`transcribe`、`analyze_audio`、`separate_vocals`、`speak`、
`generate_music`／`get_music`、`embed`、`rerank`、`decide`、`list_attachments`、`inspect_file`、`server_status`。

| 工具 | 后端 | 默认 |
| --- | --- | --- |
| `chat` | `/v1/chat/completions` | `qwen4-35b-a3b`（常驻模型；2026-12-13 起，之前是 `qwen3.8-flash-next`）；`model` 留空时按偏好表取第一个在列的（`qwen4-35b-a3b`，再 `qwen4-35b-a3b-uncensored`），都不在就报错列出可选 ID，**不再退回列表里第一个模型**（那会是已归档的 `hy4-flash`／Flash-Next，一次请求就从 mini 恢复几十 GiB 权重并换下常驻模型）。归档的 `qwen3.8-flash-next*`、`hy4-flash` 只在明确指定时使用。`qwen4-35b-a3b*`、`qwen3.8-flash-next*` 按思考状态带模型卡采样（服务端 12-13 的版本也会自己补齐，这里只为让调用方的 `temperature` 覆盖在各入口一致） |
| `list_models` | `/v1/models`（每分钟刷新） | 按模态分组；没有对应工具接口的入口不列出、各工具也不接受（2026-12-13）：`audio-analysis`（`/v1/audio/{alignments,vad,…}`，不是转写；由 `analyze_audio` 使用）、`*-expander`（生图管道里的提示词扩写模型）。`ace-music-v1-flash` 单独成类 `music`（`generate_music`）。测试 `clients/mcp-tests/test_model_kinds.py`、`test_chat_sampling.py`、`test_music.py`、`test_analyze_audio.py`（本机，不公开；冻结的模型列表 `models-20261213.json`） |
| `generate_music`／`get_music` | 原生 ACE Music 接口 `/upstream/<id>/api/sessions`（2026-12-13） | `ace-music-v1-flash`（16000 MB，能和常驻 Qwen4 同驻）。`caption`（风格、乐器、情绪、人声、速度）、`lyrics`（带 `[Verse]`／`[Chorus]` 标签，空 = 纯音乐；两者合计 ≤ 4096 字符，本地先查）、`duration`（0 = 模型决定，最长 600 s）、`seed`、`count` 1–4（`batch` + `concurrency`）、`bpm`、`keyscale`。发 `POST …?wait=1`（包装层最多等 900 s），等待中每 10 s 发进度通知保活；回 202 或歌曲 `paused`（被换出）时改为每 3 s 查一次状态、`paused` 就 `resume`，仍没完成就告诉模型稍后调 `get_music(song_id)`；`failed` 给出最后一条 error 事件。`output_format` 默认 `wav`：按 `/pcm` 每 32 s 一块取原始 f32（`mix=track`，即最终响度）拼成 32 位浮点 WAV（48 kHz 立体声，约 23 MB／分钟，带 fact 块）；`flac`、`mp3` 取服务自己的文件（三种都归一到 −16 LUFS）。展示方式同 `speak`（存进 Open WebUI 对话文件库 + `display_file`；其他客户端内嵌音频）。摘要：标题、实际时长、seed、计划的 bpm／调性／语言、扩写后的 caption、耗时、song id。`get_music` 重取文件（可换格式）或等没完成的歌；对 `/upstream/ace-music-v1-flash/…` 的任何请求都会把模型加载起来。`retake` 暂未接 |
| `analyze_audio` | 网关 `/v1/audio/{events,tags,diarizations,quality,vad}` → `audio-analysis`（2026-12-13） | `aspects`：`overview`（= events + sounds + quality，默认）、`events`（说话／唱歌／音乐占比和区间）、`sounds`（AudioSet 标签前 5；`detail=true` 时每 10 s 窗前 3）、`speakers`（分说话人：人数、发言时长、谁在何时说）、`quality`（Audiobox Aesthetics PQ／PC／CE／CU + Brouhaha SNR／C50 混响，按 C50 分档说明）、`voice`（VAD）。音频解析同 `transcribe`（附件／`att:N`／URL／data URL，视频取音轨），multipart 上传，各请求都带 `encoding=base64`、`probabilities=none`／`frames=none`，只把几行文字交给模型；一个方面失败（包括先回 200、错误写在正文里的长请求）只在那一行报错，其他照常。没有情感识别 |
| `speak` | `/v1/audio/speech` | `qwen3-tts`、`vivian`；`-design` 用 `instructions` 描述音色（粤语用它）；`-clone` 用参考音频 + 文字稿；`fish-drama-3` 可给参考音频 / 文字稿列表（多说话人，见上节）；`output_format` 默认 `wav`（模型原样的 32 位浮点，24 kHz 约 5.8 MB／分钟），可选 `flac`（24 位）、`mp3`／`aac`／`opus`（最高码率）；2026-11-29 以前固定 MP3 128k |
| `separate_vocals` | `/v1/audio/separations` | `bs-roformer-leap-xe`；`stems` = both／vocals／instrumental，`output_format` 默认 wav（32 位浮点，见上节） |
| `rerank` | `/v1/rerank` | `qwen3-reranker-4b`，返回按分数排序的 `[{index, score, text}]` |
| `decide` | `/v1/decisions`（或 SystemOne） | `elephant-1`（能与聊天模型共存）；`joey-1`（2B，最快，也能共存，16K token 约 0.95 s）；`mammoth-1` 会卸下聊天模型 |
| `generate_image`／`edit_image` | `/v1/images/*` | 默认只取权重在本机的模型（2026-12-13）：`generate_image` 留空 = `minimax-h3-image`（12-13 起，偏好表 `("minimax-h3-image", "z-image-turbo")`：H3 1024² 热态 3.2 s，`z-image-turbo` 5.5 s，见 docs/models.md 图片表；10000 MB，能和常驻 Qwen4 同驻；H3 不在模型列表时退回 `z-image-turbo`。12-13 上午 H3 归档期间曾是 `z-image-turbo`。12-13 线上冒烟：mini 容器内 MCP 客户端调用 `generate_image` 不指定模型，1024² 茶壶静物 9.4 s（含 H3 冷加载，共享份额，不作速度数据），`/running` 之前 embeddinggemma-2 + qwen4-35b-a3b，之后多了 `minimax-h3-image`（测完卸下），Qwen4 一直在）。Open WebUI／LobeChat 自己的出图默认不受此影响（它们直接调网关）。`edit_image` 只接受输入含图片的模型（`z-image-turbo` 只能文生图，指定它会报错）；留空 = `minimax-h3-image`（12-13 13:00 起权重回到本机；最多 16 张参考图，1024² 编辑 1 张约 9 s、4 张约 33 s，10000 MB，能和常驻 Qwen4 同驻；12-13 线上冒烟：mini 容器内 MCP 客户端经网关调用 `edit_image` 不指定模型，512² 图把红方块换成绿圆、蓝底保持，5.7 s（H3 刚卸载后重新加载），`/running` 之前 embeddinggemma-2 + qwen4-35b-a3b，之后只多了 `minimax-h3-image`（测完卸下），Qwen4 一直在）。不选 `minimax-h3-image-pe`：它的扩写模型（30000 MB）会换下常驻 Qwen4。`qwen-image-2.1*`、`flux-3-image-klein` 仍归档，只在明确指定时用（首个请求从 mini 恢复权重）；偏好表里没有本机模型时留空报错并列出可选 ID，让模型先问用户，不自动恢复。`list_models` 的 image 行同时写出 `edit_image` 的默认。偏好表 `DEFAULT_MODEL["image"]`／`["image-edit"]`（只放本机模型），`qwen-image-2.1-turbo` 恢复后可加在 H3 之后。`prompt_enhance`、`background=transparent` 只对 `qwen-image-*` 生效（transparent 返回 RGBA，默认 `auto` 为 RGB），返回 `revised_prompt` |
| `extend_video` | `/v1/videos`（`extend_from` 或上传 `video`） | `context_seconds` 默认 3，夹到 2.34–8（服务端下限 56 帧 = 2.33 s，由 24 fps 与 h3 的 5+17k 帧规则推出；以前夹到 2 s，必然失败）；`seconds` 1–13，再按 362 帧上限减去上下文帧数夹住 |

**在 Open WebUI 里显示媒体**（0.13.5 实测/核对源码，2026-11-27；工具返回文案和 MCP `instructions` 都按此写）：
`HTMLToken.svelte` 只把**标签之间的文字**当作地址（`src=` 属性被忽略），而且只有整段 HTML 作为一个块传给它时才出播放器；
`audio`／`video` 不在 CommonMark 的块级 HTML 列表里，单独一行的 `<video>URL</video>` 会被拆成三段、原样显示（上游
issue open-webui#34074）。所以：

- 图片：markdown `![image](URL)`。
- `speak` 的语音（`generate_music`、`separate_vocals` 同样）：默认 32 位浮点 WAV（长度字段补成真实值后）存进对话文件库（`/api/v1/files/<id>/content`；浏览器能直接播放），
  模型调用 Open WebUI 内置工具 `display_file` 显示可播放的文件卡片（模型开着内置工具时才有这个工具）；没有时写一行
  `<div><audio>URL</audio></div>`。有对话文件库时工具结果里不再内嵌音频（MCP 返回里的音频内容 Open WebUI 只接受 WAV，不出播放器）；
  其他 MCP 客户端收到内嵌音频。
- 视频（`/media/<id>.mp4`，不在对话文件库里，`display_file` 打不开）：写一行 `<div><video>URL</video></div>`。播放用的是 MP4 预览
  （H.264 + AAC）；2026-11-29 起工具结果另给无损原件 `/media/<id>.mkv`（FFV1 + 32 位浮点音频，浏览器不能播放，只作下载链接）。
- 这类行要单独成段（前后空一行，不放在列表里）；两行紧挨着时只有第一行生效。不要写 `<audio controls src=…>`。
- 视频管道 `minimax_h3_video`（直接选“MiniMax H3 视频”模型，不经聊天模型）v1.2.2 起也输出这种行（地址是对话文件库的
  `/api/v1/files/<id>/content`）。v1.2.3（2026-11-29）显式取 `/content?format=mp4` 存进文件库（API 默认已改为无损 MKV），
  并附无损原件下载链接。聊天模型里的视频工具只有 MCP 的 `generate_video`／`extend_video`／`get_video`：早期的
  Open WebUI 原生工具 `minimax_h3_video_tool` 是 MCP 上线前的过渡品，2026-11-27 已删除。

环境变量：`LLAMA_SWAP_URL`（网关，默认 `http://127.0.0.1:8080`）、`LLAMA_SWAP_KEY`、`MCP_TOKENS`（逗号分隔，每个客户端一个）、
`PUBLIC_BASE`（媒体链接前缀）、`ALLOWED_HOSTS`、`INPUT_HOSTS`（允许下载输入文件的内网主机）、`API_BASES`（`list_models`
里给出的 HTTP API 地址）、`SEARXNG_URL`；与 Open WebUI 的附件联动另需 `OWUI_URL`、`OWUI_API_KEY`、`CONTEXT_TOKENS`。
代码里的默认值都是本机 127.0.0.1；服务不和网关在同一台机器上时，env 文件至少要设下面 5 项（示例值，换成自己的）：

```sh
LLAMA_SWAP_URL=http://<gateway-lan-ip>:8080
PUBLIC_BASE=https://<public-domain>
INPUT_HOSTS=<chat-ui-s3-host>
API_BASES=LAN http://<gateway-lan-ip>:8080/v1, public https://<public-domain>/v1
ALLOWED_HOSTS=<public-domain>,llm-mcp:8000,localhost:8000,127.0.0.1:8000
```

```sh
docker build -t llm-mcp clients/mcp && docker run --env-file <your env file> -p 8000:8000 llm-mcp
python clients/mcp-tests/mcp_call.py http://127.0.0.1:8000/mcp <token> '[["list_models", {}]]'     # 冒烟测试
```

MCP 服务在容器里运行（Python 3.12，`clients/mcp/requirements.txt`），不用部署环境 `.venv`。

没有 Open WebUI 对话上下文的客户端收到内嵌音频（`speak`、`separate_vocals`、`generate_music`、`get_music`）。默认的 32 位浮点 WAV 很大
（20 s 立体声歌曲 7.7 MB，base64 后约 10 MB）：Python MCP SDK 的客户端默认每个 SSE 事件最多 1 MiB，超过会报
“Server-sent event exceeded the 1048576 byte limit”，需要 `streamable_http_client(..., max_sse_event_size=None)`。
2026-12-13 实测（容器内客户端，经网关）：20 s 纯音乐 `generate_music` 端到端 19.9 s（含 ACE 冷启动；生成本身 7 s），WAV 头
为 IEEE float／2 声道／48 kHz／32 位；`get_music` 取 FLAC 0.4 s；`analyze_audio` 三类（overview + speakers + voice）11.3 s（含
audio-analysis 冷启动）；全程 `qwen4-35b-a3b` 保持加载。

## 已知限制（2026-11-23）

- **OpenClaw 出图的自动回退（2026-11-23 已修）**：OpenClaw 2026.11.6 的出图在候选都失败后，默认会自动追加所有已登录的出图提供方（代码里 `autoProviderFallback` 默认为 true；文档说显式配置就不追加，与代码不符）。对话里的 `image_generate` 只要 `mediaModels.image` 写了 primary/fallbacks，就会关掉追加；但 CLI `openclaw infer image generate` 不带 `--model` 时一直会追加，也没有配置项能关掉（除非停用 `openai` 插件或删掉它的登录）。所以 CLI 一律带 `--model`：按次指定的模型只试这一个。另外，对话模型如果是用户自己的 OpenAI（Codex 运行时），这个模型可以自己调用 Codex 内置的出图。那是用户选定的模型在用它自己的工具，不属于回退，不在这里管。
- **OpenClaw 访问内网**：OpenClaw 默认拦截内网地址（`Blocked hostname or private/internal/special-use IP address`）。出图走 `litellm` 提供方，需要它的 `request.allowPrivateNetwork: true`；对话（`vllm` 提供方）和记忆检索会自动信任自己配置的 `baseUrl`，不用另设。
- **llama-swap playground 的出图尺寸**：尺寸下拉框的选择存在浏览器 localStorage（`playground-image-size`），每次请求都带上；“总是 1792x1024” 是这个浏览器记住了上次的选择，在下拉框里改选即可。没有“跟随模型默认”的选项或配置项，不改。

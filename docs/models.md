# 模型、内存与速度一览

每个 llama-swap 入口的用途、精度、内存预约、加载方式、能否同驻，以及大致速度。数字来自已有实测，出处见每节；完整数据与测量条件见[性能与资源报告](performance.md)。

**测量条件**：Apple M5 Ultra、96 GiB 统一内存、macOS 27；速度测量独占 GPU（没有其他模型同时计算），单路（并发 1）除非注明；
内存是 `vm_stat` 的 wired 增量峰值（相对空载基线）。多数是单次或两次测量，“约”表示取整或跨版本的近似值。状态截至 2026-11-24。

## 1. 内存池与调度规则

| 项 | 值 | 说明 |
| --- | ---: | --- |
| GPU wired 上限 `iogpu.wired_limit_mb` | 88,064 MiB | 开机时由 LaunchDaemon 设置 |
| 系统预留 | 2,872 MiB | 空载时 macOS 自己 wired 的部分 |
| 常驻嵌入 `embeddinggemma-2` | 3,160 MiB | 永远加载，不参与调度，直接从池里扣掉 |
| **调度池**（`bin/gpu-pool`） | **82,032 MiB** | 88,064 − 2,872 − 3,160 |
| 聊天模型 `qwen4-35b-a3b` 预约 | 51,000 MiB | 默认模型（2026-12-04 起），开机预加载，空闲不卸载 |
| **Qwen4 旁边剩余** | **31,032 MiB** | 其他入口的预约之和不超过这个数才能与它同驻 |
| 聊天模型 `qwen3.8-flash-next` 预约 | 69,500 MiB | 12-04 前的默认模型，现在按需（ttl 600）；旁边只剩 12,532 MiB，与 Qwen4 互斥 |

规则（llama-swap 容量路由，`platform/llama-swap/config.yaml`）：

- 每个入口声明 `capacities.gpu`（实测 wired 峰值 + 余量）。新请求的模型放不下时，llama-swap 卸下“损失最小”的一组模型
  （`evict_cost` 之和最小）再加载；卸载前等在途请求结束。
- `evict_cost`：`qwen4-35b-a3b` 100、Flash-Next 与 Flash-Next Uncensored 50（12-04 前 Flash-Next 为 100）、`hy4-flash`／ASR／TTS／人声分离／`fish-drama-3`／PE 扩写器 10、
  会调用聊天模型的出图入口（Qwen-Image 三个、`minimax-h3-image`）39、其余 0（图片 `minimax-h3-image-pe` 为 101：高于 Qwen4，扩写器要地方时卸的是聊天模型，不是等扩写结果的出图入口；12-13 前为 1）。
  所以位置不够时先卸嵌入、重排、决策和其余图片，再卸 ASR／TTS 等，然后是会调用聊天模型的出图入口，聊天模型最后才卸。
- **出图入口等聊天模型时不会被卸（2026-12-13）**：`prompt_enhance=llm`（`qwen-image-2.1-turbo-pe` 默认如此）的请求在途时要调用
  `qwen4-35b-a3b`。Qwen4 不在、出图入口旁边又有扩写器、moss、ace-music + audio-analysis 之类时，cost 0 的出图入口自己就是最便宜的卸载集合，
  于是出图请求等 Qwen4、Qwen4 等出图请求结束，直到改写的 600 s 超时。39 的取法：大于 30（cost 10 的入口每个至少 4000 MB，腾出 11000 最多卸 3 个）
  所以总有不含它的更便宜的集合；小于 50，所以单个空闲的出图入口仍先于聊天模型被卸；2 × 39 + 2 × 10 = 98 < 100（Qwen4 旁边放两个出图入口后最多再放
  两个 cost 10 的入口），所以它们一起仍先于 Qwen4 被卸；不是 10 的倍数，不会和只含 cost 10 入口的集合打平。路由模型（逐行移植 llama-swap v273
  `capacity.go`）和穷举检查见 `tests/test_lsw_eviction.py`（`LSW_EXHAUSTIVE=1` 穷举所有能放下的组合）。仍未解决（evict_cost 分不出在等的和空闲的同价入口）：
  同时加载两个以上这类出图入口、Qwen4 旁边只能留一个时可能卸到正在等的那个；gpu-lock 占位模型（1000000）挡路时也一样。代价：两个空闲出图入口（78）
  贵过 Flash-Next／Qwen4 Uncensored（50），这时先卸后者；`hy4-flash`（10）也先于单个空闲出图入口被卸。
- **独占入口**（`minimax-h3-video`、`fish-drama-3`）预约等于整个池：加载时卸下所有其他入口（常驻嵌入除外）。
- `ttl`：空闲多久后自动卸下。`qwen4-35b-a3b` 与常驻嵌入不卸；Flash-Next 600 s；嵌入／重排／决策 1800 s；多数其他入口 600 s；PE 扩写器 300 s；视频 120 s。
  会挤掉常驻模型的入口（Flash-Next 两个、`hy4-flash`、`mammoth-1`、`fish-drama-3`、`minimax-h3-image-pe`）都用 600 s 或更短，空出来后常驻模型在下一次请求时重载。
- 预约只是调度用的账，不等于整机内存：零拷贝映射的权重还占页缓存。实测同驻时出现过压缩内存（几 GB），没有失败，见第 3 节。

## 2. 模型总表

加载方式：**常驻** = 永不卸载；**按需** = 第一次请求时加载、空闲 ttl 后卸下；**独占** = 加载时卸下其他所有入口；
**归档** = 权重在另一台机器的归档盘上，第一次请求时由 `bin/archive-restore` 拷回并校验 SHA-256 后再启动。
“同驻 FN” = 能否与已加载的 Flash-Next 同时驻留（只看预约，≤ 12,532 MiB 即可）。2026-12-04 起常驻的是 `qwen4-35b-a3b`（51,000），与它同驻只要 ≤ 31,032 MiB。

| 模型 ID | 用途 | 引擎 | 权重精度 | 预约 MiB | 实测 wired 峰值 | 加载方式 | 同驻 FN |
| --- | --- | --- | --- | ---: | --- | --- | :---: |
| `qwen3.8-flash-next`（12-04 前默认，现按需） | 聊天、视觉、工具，262K × 2 路 | Strata Metal | AD-4.27 混合（专家 IQ4_NL／IQ3_S／IQ2_S，dense Q8_0，主体约 3.57 bpw），MTP Q2_0，KV INT8 | 69,500 | +68,468–68,489 MiB（11-24） | 按需（ttl 600，12-04 起；之前常驻） | — |
| `qwen3.8-flash-next-uncensored` | 同上，去审查权重 | 同上 | 同上 | 69,500 | +65,684 MiB（11-22，chunk 2048 之前） | 按需，**本机常驻权重**（用户 11-28：永不归档） | 否（互斥） |
| `hy4-flash` | 按需聊天、视觉，128K，一次一个请求 | Strata Hy4 Metal | SQ-64（路由专家约 3.0 bpw）+ Engram Q8（页缓存，不 wired），KV fp16 MLA | 71,000 | +68,037 MiB（服务峰值，11-23） | 按需，**归档**（122 GB，11-30） | **否**（分时切换） |
| `qwen4-35b-a3b` | 按需聊天、视觉、工具、思考档位 off/low/high/xhigh，原生 1M（1,048,576）× 1 路 | Strata Metal（与 Flash-Next 共用 05fb7b912 源码，独立 q4_lite 构建，GPU 驱动解码轮开） | unsloth UD-Q6_K_XL：路由专家 Q6_K（6.56 bpw），dense Q8_0；n-gram 表 Q8_0（页缓存，不 wired）；MTP 草稿头 q8_0；KV INT8 | 51,000 | +48,325 MiB（917K token 请求，12-04）；+48,904（195K 测试会话） | **常驻（预加载，默认，12-04 起）**；本机权重约 51 GiB，主干另有归档副本 | **否**（分时切换） |
| `qwen4-35b-a3b-uncensored` | 去审查聊天、视觉与工具，1M × 1 路（2026-12-13 起 SC117 abliterated，取代 AtomicChat） | 同上 | SC117 abliterated UD-Q6_K_XL（张量类型、大小与标准入口完全相同：路由专家 Q6_K，dense Q8_0），Q8_0 PLE，12 月 7 日 Q8_0 MTP，INT8 KV | 51,000 | 与标准入口同布局（trunk40、pack 字节数相同）；加载后 wired 约同标准入口（12-13 部署时 49,369 vs 47,568 MiB 绝对值，后者 embedding 尚在启动） | 本机按需（ttl 600） | 否 |
| `embeddinggemma-2` | 文本嵌入（RAG） | MLX | BF16 权重，FP32 激活 | 不占池（预留 3,160） | +2,680 MiB | **常驻** | 是 |
| `embeddinggemma-2-multimodal` | 图片／音频／视频嵌入 | llama.cpp | BF16 | 3,500 | +2,996 MiB | 按需 | 是 |
| `qwen3-embedding-0.6b`／`4b`／`8b` | 文本嵌入，32K 输入 | MLX | FP16／FP16／按层类 W8A8 | 3,500／12,000／10,500 | +2,729／+11,218／9,983 MiB（32K 输入） | 按需，**归档**（16 GB，11-28） | 是 |
| `voyage-4-nano` | 文本嵌入 | MLX | BF16 | 3,000 | +2,263 MiB | 按需 | 是 |
| `qwen3-reranker-0.6b`／`4b`／`8b` | 重排 | MLX | 按层类 W8A8（0.6b／4b 的 down_proj 用 BF16／FP16） | 3,000／8,000／9,500 | 2,388／7,309／8,775 MiB（32K 文档） | 按需，**归档**（13 GB，11-28） | 是 |
| `pplx-decider-flash` | 决策（文本＋图片） | MLX 移植 | 按层类 W8A8，down_proj／视觉塔 FP16 | 10,000 | +8,783 MiB | 按需 | 是 |
| `elephant-1` | 决策，9B | MLX 移植 | 按层类 W8A8 | 10,000 | +8,730 MiB | 按需 | 是 |
| `joey-1` | 决策，2B | MLX 移植 | 按层类 W8A8 | 4,500 | +3,101 MiB | 按需 | 是 |
| `mammoth-1` | 决策，27B | MLX 移植 | 按层类 W8A8 | 28,500 | +27,458 MiB | 按需 | **否** |
| `drex-v1.5` | 决策，9B | llama.cpp（nace-ai 分支） | Q8_0，KV F16 | 12,000 | +11,028 MiB | 按需 | 是 |
| `qwen3-asr-1.7b` **（默认 ASR）** | 语音转写，词级时间戳 | mlx-audio fork | W8A16（8 位权重） | 6,500 | +4,599 MiB（含对齐器） | 按需 | 是 |
| `whisper-large-v3` | 多语种转写 | mlx-whisper fork | 解码器 W8A16，编码器 FP16 | 4,500 | +3,198 MiB | 按需 | 是 |
| `fireredasr2-aed` | 普通话／英语／方言转写：VAD + 标点 + 词级时间戳与置信度 | 官方 FireRedASR2S（ain-soph fork），PyTorch MPS | FP32（官方精度） | 10,000 | +8,937 MiB（60 分钟） | 按需 | 是 |
| `fireredasr2-aed-lid` | 同上 + 每段语种／方言（FireRedLID） | 同上 | FP32 | 14,000 | +13,092 MiB（60 分钟） | 按需 | **否** |
| `parakeet-ultra` | 英语及 24 种欧洲语言转写（不支持中文），词／token 时间戳 | mlx-audio fork | 发布的 16 位权重，FP32 计算 | 6,000 | +5,162 MiB（3 小时） | 按需 | 是 |
| `thewhisper-large-v3-turbo` | 多语种转写（Whisper turbo 微调），词级时间戳 | mlx-whisper fork | 解码器 W8A16，编码器 FP16 | 4,000 | +3,013 MiB（60 分钟） | 按需 | 是 |
| `haas-ja-v1.0` | 日语转写（只日语），token 级时间戳（80 ms） | haas-ja-local fork（MLX） | BF16；预测／联合网络 FP32（TF32 关）；无 KV | 4,000 | +3,208 MiB | 按需 | 是 |
| `bs-roformer-leap-xe` | 人声分离（人声／伴奏），`/v1/audio/separations` | MLX 移植 | 权重 FP32 存储；transformer FP16 计算，其余 FP32（TF32 关） | 6,000 | +4,770 MiB（1–30 分钟）；2 小时双轨 +5,122 MiB（流式服务，内存与长度无关） | 按需 | 是 |
| `audio-analysis` | 音频分析（数据集流水线）：强制对齐、VAD、音频事件、说话人嵌入、AudioSet 标签、分说话人、质量分，`/v1/audio/{alignments,vad,events,speaker-embeddings,tags,diarizations,quality}`，13 个模型（`model` 字段选；2026-11-29 第二批加 Ultra 对齐器、Silero VAD、SQUIM、TTS-Suitability） | MLX（两个对齐器）＋ PyTorch MPS（Silero、SQUIM 在 CPU） | 对齐器 W8A16；其余 FP32 权重与激活 | 11,000 | 空闲 +2,307 MiB；峰值 +10,358 MiB（16 段 × 60 s 说话人嵌入）；3 h 分说话人／VAD／标签 +2.1–4.6 GiB | 按需 | 是 |
| `moss-audio-8b-instruct`／`-thinking`、`moss-music-8b-instruct`／`-thinking` | 音频与音乐理解，40,960 上下文，并发连续批处理（最多 64 路） | mlx-audio fork | BF16，KV BF16 | 各 29,000 | +22,957 MiB（2,850 秒音频，40,791 token）；批处理 MLX 峰值 26,293 MiB | 按需 | **否** |
| `qwen3-tts`／`-clone`／`-design` | 语音合成 | mlx-audio fork | W8A16（group 32），BF16 激活；解码器 FP32（TF32 关） | 6,500／7,000／6,500 | +3,554／+4,876／+3,853 MiB（8 位，16 句） | 按需 | 是 |
| `fish-drama-3` | 语音合成（多说话人、语气） | mlx-audio | 路由专家 8 位，其余 BF16；DAC 参考编码 FP32（TF32 关，20 s 分块） | 整个池 | +41,340 MiB | **独占** | **否** |
| `minimax-h3-image` | 图片生成／编辑，单边 ≤ 4096 | h3-image-mlx fork | DiT 与文本编码器 INT8 ConvRot（W8A8），VAE FP16 | 10,000 | 约 2–6 GB（1024²–4096²），超长序列切片后 ≤ 8.3 GB | 按需 | 是 |
| `minimax-h3-image-pe` | 同上 + 官方提示词扩写（`evict_cost` 101） | 同上 | 同上 | 10,000 | 同上 | 按需 | 出图时是；扩写时**否**（卸下聊天模型） |
| `minimax-h3-image-pe-expander` | 上一项内部用的扩写模型 | mlx-vlm | NVFP4（约 4.5 bit），BF16 KV | 30,000 | +23.2 GB（单路）／+28.5 GB（8 路） | 按需 | **否** |
| `qwen-image-2.1-turbo`／`-turbo-pe`／`qwen-image-2.1` | 图片生成／编辑，LoRA、ControlNet | mflux fork | DiT W8A8，文本编码器 W8A16，VAE FP32；ControlNet 分支 W8A8 | 11,000 | 6.7–9.0 GB；带 `control_image` 最高 +9,617 MiB | 按需 | 是 |
| `z-image-turbo` | 文生图 | mflux fork | DiT W8A8（注意力＋前馈），文本编码器／VAE BF16 | 11,000 | 8.0–8.8 GiB | 按需 | 是 |
| `moss-image-sft` | 文生图 | mflux fork | 全 8-bit 页对齐零拷贝逐层流式 + 低内存 VAE | 10,000 | 8.2 GiB（`1024²`） | 按需 | 是 |
| `moss-image-base` | 文生图 | mflux fork | 全 8-bit 页对齐零拷贝逐层流式 + 低内存 VAE（共享 TE/VAE） | 10,000 | ~8.2 GiB（`1024²` 预估） | 按需 | 是 |
| `flux-3-image-klein` | 文生图＋多图编辑（≤10 张） | mflux fork | 全 8-bit 页对齐零拷贝逐层流式 | 10,000 | 8.5 GiB（`1024²`） | 按需 | 是 |
| `minimax-h3-video` | 视频＋立体声 | h3.c fork | DiT INT8（Hadamard 旋转 W8A8），文本编码器 W8A16，VAE BF16 计算 | 整个池 | 768p standard +14.3 GB；fast DiT 分配峰值 22.2 GiB（5 s）／33.0 GiB（15 s） | **独占** | **否** |

- 服务权重只在另一台机器（Mac mini SSD 归档）的入口：`qwen3-embedding-*`（16 GB）、`qwen3-reranker-*`（13 GB），2026-11-28 归档；`hy4-flash`（122 GB），2026-11-30 归档。
  按归档报告的实测拷回速度（约 157–201 MiB/s），拷回需要 1–2 分钟（`hy4-flash` 121.6 GiB 约 10–14 分钟）；`archive-restore` 要求拷完后本机仍剩 > 100 GiB，空间不够时返回 503 并给出手动恢复命令。
  `qwen3.8-flash-next-uncensored` 的权重始终留在本机（用户 11-28：永不归档），mini 上的旧归档只作备份。其余入口的 `archive-restore` 只是在本机副本完整时直接启动。
  决策模型的归档另有一份，但本机副本仍在；Qwen-Image Turbo／ControlNet、Qwen3-TTS／ASR、Whisper 归档的是原版（BF16／FP16），线上用本机的 8 位副本。
- 已下线（入口移除、权重归档到 Mac mini SSD 后删本机）：`indextts-2.5`（2026-11-30，音质差 + 长段嗡鸣，15 GB 归档；代码与条目在 `standby/tts/indextts/`，恢复见 [tts.md](tts.md#indextts-252026-11-30-下线)）。
- `:worker` 后缀（`qwen3.8-flash-next:worker`）是同一个已加载模型的别名，不另占内存，不在 `/v1/models` 里。

## Qwen4 与 Flash-Next 共用 Strata

Flash-Next 和两套 Qwen4 使用同一个 Strata 源码版本和 Python 服务入口。
Metal 按模型几何构建两个可执行文件。两套 Qwen4 使用 `q4_lite`，Flash-Next 使用 `flash_next`。

- Qwen4 继续使用 1,048,576 token 单槽。两套 Qwen4 的模型配置都指向 Qwen 12 月 7 日更新的 MTP。
- 2026-12-13 起源码为 `05fb7b912`（fork `serving-unify`，release `chain-slim-05fb7b912-20261213`）。两套 Qwen4 开 `STRATA_METAL_CHAIN=1`（GPU 驱动的解码轮，短提示 decode 约 +10%，输出与关链相同）；Flash-Next 不开。
- Flash-Next 继续使用每槽 262,144 token、双槽的紧凑批处理。
- 去审查入口 `qwen4-35b-a3b-uncensored`（2026-12-13 起，用户决定，不做评测）使用 [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF @4506910f](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/tree/4506910f25535c114bb2139213518677e6c1335e) 的 UD-Q6_K_XL，目录 `~/models/qwen4-35b-a3b-sc117-abliterated`。只下载第一个分片（sha256 `220d5281bcbc33e5efdd568163f38e7e36bae3bbd2cc59803ddc5b35bdef3f66` = HF LFS oid），用共享 Strata 的 `terminal/tools/qwen4_split_gguf.py --gguf <分片1> --out trunk40.gguf` 和 `terminal/tools/iq_pack.py --gguf trunk40.gguf --out pack --compat-bf16` 生成主干和 `pack/`；之后分片 1 归档到 mini（`qwen4-35b-a3b-sc117-shard1`）。第二个分片（PLE，`537fac73…`）和 `mmproj-BF16.gguf`（`db3ccef7…`）与 unsloth 文件 SHA 相同，是 `qwen4-35b-a3b/unsloth/` 的硬链接。trunk40 与标准入口的 trunk40 只差 78 个张量（L8–L33 的 `ffn_down_exps`、`ffn_down_shexp`、`ssm_out`、`attn_output`），类型、偏移相同；`pack/` 除来源路径外与标准入口逐字节相同；router 未动，expert profile 照用。
- 此前（2026-12-10 至 12-13）该入口是 AtomicChat AD-Q6_K（[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF @220263cd](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/220263cd4e7087d6f95292b1facd6445b2326a07)，同样 split + iq_pack 准备），已被替换，准备好的目录归档在 mini SSD `model-archive/qwen4-35b-a3b-atomicchat-uncensored`。
- MTP 从 [Qwen 的 1207 权重修订](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) 提取。用共享 Strata 的 `terminal/tools/mtp_fetch.py fetch --repo` 指向该修订，再用 `mtp_pack.py --experts q8_0` 和 `mtp_rt.py` 生成 GGUF 和运行目录。

## 3. 能否并存

**2026-12-04 起常驻的是 `qwen4-35b-a3b`（51,000，剩余 31,032 MiB）**：下表能与 Flash-Next 同驻的组合都能与它同驻；按预约，`moss-audio-8b-*`／`moss-music-8b-*`（29,000）、`mammoth-1`（28,500）、`fireredasr2-aed-lid`（14,000）也放得下（未实测同驻）。改写类图片流程仍会卸下 Qwen4：`qwen-image-2.1-turbo-pe` 用 Flash-Next 改写，`minimax-h3-image-pe` 需扩写器 30,000 + 图片 10,000。Flash-Next、`hy4-flash`、视频、`fish-drama-3` 与它互斥。

**与 Flash-Next 同驻**（剩余 12,532 MiB）：

| 组合（加上已加载的 Flash-Next） | 预约合计 MiB | 结果 |
| --- | ---: | --- |
| + `minimax-h3-image`（任意尺寸） | 79,500 | 可以（实测 4096²、2160p 与聊天交替使用，不重载） |
| + `qwen-image-2.1-turbo`（含 ControlNet） | 80,500 | 可以（`-turbo-pe` 改写时回调的就是这个 Flash-Next） |
| + `z-image-turbo` | 80,500 | 可以（实测；对话缓存装满时第二张图最多慢 21%） |
| + `moss-image-sft` / `-base` | 79,500 | 可以（实测 wired +8.2 GiB，低内存 VAE + 512 MiB 缓存） |
| + `flux-3-image-klein` | 79,500 | 可以（实测与 Flash-Next 同驻并完成 1024² HTTP 编辑） |
| + `qwen3-asr-1.7b` 或 `whisper-large-v3` | 76,000／74,000 | 可以 |
| + `fireredasr2-aed`／`parakeet-ultra`／`thewhisper-large-v3-turbo` | 79,500／75,500／73,500 | 可以（`fireredasr2-aed` 旁边只剩 2,532） |
| + `fireredasr2-aed-lid` | 83,500 | **不行**：卸下 Flash-Next（要语种标签时才用；纯转写用 `fireredasr2-aed`） |
| + `qwen3-tts` | 76,000 | 可以（实测 1449 字合成 + 11.6 万 token 提示同时计算） |
| + `bs-roformer-leap-xe` | 75,000 | 可以（还能再加一个 ≤ 7,000 的 ASR／TTS） |
| + `audio-analysis` | 80,500 | 可以（旁边只剩 1,532：再加任何按需入口都会卸下其中一个） |
| + `qwen3-asr-1.7b` + `whisper-large-v3` | 80,500 | 可以 |
| + `whisper-large-v3` + `qwen3-tts` | 80,500 | 可以 |
| + `qwen3-asr-1.7b` + `qwen3-tts` | 82,500 | **不行**（超 468），后加载的会卸下前一个 |
| + `qwen3-reranker-4b` + `qwen3-embedding-0.6b` | 81,000 | 可以 |
| + `qwen3-embedding-4b` 或 `drex-v1.5` | 81,500 | 可以（单独） |
| + 任一图片入口 + ASR／TTS／重排／嵌入／决策 | > 82,032 | **不行**：图片入口（10,000–11,000）旁边只剩 1,500–2,500，放不下其他按需入口 |
| + 两个图片入口 | > 82,032 | **不行**，后一个会卸下前一个 |
| + `mammoth-1` | 98,000 | **不行**：卸下 Flash-Next |
| + `minimax-h3-image-pe` 扩写 | 99,500 | **不行**：扩写时卸下 Flash-Next（之后出图入口留在内存），下一次聊天重载 Flash-Next |
| + `hy4-flash` 或 `-uncensored` | ≥ 108,500 | **不行**：文本主模型与聊天模型分时切换 |
| + `fish-drama-3` 或 `minimax-h3-video` | 整个池 | **不行**：独占，卸下所有入口 |

**Flash-Next 不在时**（池 82,032 MiB 全空）：

- `hy4-flash`（71,000）旁边剩 11,032：可以带一个图片入口（H3／MOSS-Image／FLUX 3 Klein 10,000，Qwen-Image／Z-Image 11,000）、ASR、TTS、≤ 10,000 的决策和重排；
  `qwen3-embedding-4b`、`drex-v1.5`（12,000）放不下。
- `mammoth-1`（28,500）与其他按需入口基本都能同驻（除了两个聊天模型、PE 扩写器和独占入口）。
- 所有非独占、非聊天的按需入口之和超过池子，同时最多驻留其中一部分，按需换出。

**已实测的同驻**（其余组合按预约推算，没有逐一实测）：Flash-Next + H3 图片 4096²／2160p、+ Qwen-Image（含 2752×1536 与 11.6 万 token 提示同时计算：出图 90 s、首 token 74.4 s、压缩 10.9 GB、swap +1.05 GB）、
+ Z-Image、+ Qwen3-ASR、+ Qwen3-TTS（同时计算时 TTS 实时率 0.30、Flash-Next prefill 1,968 tok/s，压缩 6.7 GB，无 swap）。
日常交替使用（不同时计算）时这些组合没有明显减速；同时满载计算会互相拖慢。

**切换代价**（把 Flash-Next 换出再换回）：

| 切换 | 时间 | 出处 |
| --- | ---: | --- |
| Flash-Next → `hy4-flash`（首请求多出的时间） | 13.2–14.2 s | 2026-11-23 上线验证，经 :8080 |
| `hy4-flash` → Flash-Next | 10.0–10.1 s | 同上 |
| Flash-Next 冷加载（页缓存里没有）经 :8080 首 token | 9.6 s | 2026-11-23，`reports/strata.md` 预读一节 |
| Flash-Next 预读后加载 | 4.6 s | 同上（`flashnext-prefetch` 在空闲时把 55 GiB 读回页缓存） |
| 视频／Drama 3／mammoth-1 用完后回到聊天 | 约 4.6–9.6 s + 等 ttl 或卸载 | 按上两行 |

## 4. 速度

### 文本

| 模型 | 设置 | prefill tok/s | decode tok/s | 出处 |
| --- | --- | --- | --- | --- |
| `qwen4-35b-a3b` | 单路，1M ctx，MTP q8_0 | 4K 5,044；26K 4,806；116K 4,650；195K 4,486；917K 3,188 | 165–172（短提示）；156（116K）；108（917K）；无 MTP 136–142 | 12-04 上线会话 |
| `qwen3.8-flash-next` | 单路 | 2K 约 2,150；8K 约 2,850；26–32K 约 3,105；104–128K 约 3,050 | 154.0–154.4 | 11-24 `a21ef5378`；11-23 chunk 2048 |
| 同上 | 2 路同时 | 两路各约 258K 合计 2,891 | 合计 172.6–180.5 | 11-24 |
| 同上 | 4 路（2 路运行、2 路排队） | — | 合计 175.6–180.3 | 11-24 |
| 同上 | 短提示首 token | 0.144 s | — | 11-23 |
| 同上 | 108K 会话被挤出后续问（SSD 读回） | 首 token 0.72–0.85 s | — | 11-23 |
| `qwen3.8-flash-next-uncensored` | 单路／2 路 | 26K 2,762；116K 2,701 | 148.9／合计 154.3 | 11-22（旧版，未在现行版本复测） |
| `hy4-flash` | 单路，DFly2 投机解码 | 4K 1,474；32K 2,010；128K 1,951 | 短提示 102–133；32K 81；128K 68（不开投机 46–59） | 11-23 |
| `minimax-h3-image-pe-expander` | 单路 | 前缀缓存命中 0.13–0.19 s | 41.8–46.8 | 11-18、11-23 |

### 图片（单张、热态、独占，除非注明）

| 模型 | 1024² | 2048² | 其他 | 出处 |
| --- | ---: | ---: | --- | --- |
| `minimax-h3-image`（6 步） | 3.2 s（同提示词缓存命中 2.6 s） | 约 10 s | 4096² 约 60 s；编辑 1 张图 8.8 s（命中 6.3 s）、4 张 33 s（命中 24 s）；冷启动首张 11 s | 11-23 |
| `minimax-h3-image-pe` | 25.6 s（扩写 22.2 + 出图 3.3） | — | `size=auto` 17.2 s；编辑 1 张图 41.7 s；加卸下／重载 Flash-Next | 11-23 |
| `qwen-image-2.1-turbo`（8 步） | 7.8–9 s | 约 43 s | 透明 8.2 s；编辑 10.5 s；遮罩 12.3 s；冷启动首张 14 s | 11-17～11-23 |
| 同上 + `control_image` | 9.4–10.0 s | 55.4 s | 2752×1536 60.1 s；2400×1792 61.1 s | 11-24 |
| `qwen-image-2.1-turbo-pe` | 文生图 36.3 s、编辑 27.6 s（中位） | — | 含 Flash-Next 改写 18–31 s | 11-17（旧 Flash-Next 版本） |
| `qwen-image-2.1`（40 步） | 约 28 s | — | 带 ControlNet + CFG 69.8 s | 11-17、11-24 |
| `z-image-turbo`（9 步） | 5.6 s | 36.1 s | 冷启动首张 7.5 s | 11-22 |
| `moss-image-sft`（50 步） | ~63.2 s（512² 16.8–20.6 s） | — | 8-bit 流式 + 低内存 VAE + 512 MiB 缓存 | 11-28 |
| `moss-image-base`（50 步） | ~62.5 s（512² 17.2–19.5 s） | — | 共享 SFT TE/VAE，8-bit 流式 | 11-28 |
| `flux-3-image-klein`（16 步） | 10.1 s（512² 4.4–6.1 s；编辑 13.7 s） | 69.2 s | 同一实例兼做文生图与参考编辑 | 11-28 |

### 视频（`minimax-h3-video`，独占）

1344×768（768p）；5 s 片段 = 124 帧，15 s = 362 帧。四档：`best`（精确）、`standard`（默认）、`turbo`（≤ 8 s）、`fast`。

| 任务 | best | standard | turbo | fast | 出处 |
| --- | ---: | ---: | ---: | ---: | --- |
| 768p 5 s 文生视频 | 约 690 s（11.5 min） | 约 283 s（4.7 min） | 约 191 s（3.2 min） | 约 162 s（2.7 min） | best 11-18；其余 11-21 |
| 768p 5 s 首帧条件 | 约 761 s | 约 318 s | 约 218 s | — | 11-18 |
| 768p 5 s 首尾帧 | — | 363 s | — | — | 11-22 |
| 768p 15 s 文生视频 | — | — | 不支持 | 758 s（12.6 min） | 早期版本（V2） |
| 832×480 15 s 文生视频 | — | 447 s | — | — | 11-17 |
| 512² 5 s 文生视频 | — | 49 s | — | — | 11-22 |
| 512² 参考视频续写（3 s 上下文 → 8 s） | — | 172 s | — | — | 11-22 |

之后 best／standard／turbo 去噪又快 1.4–1.8%（旋转 W8A8，11-22／23），表中未重测整次。渲染时另一个渲染请求返回 429。

### 语音

| 模型 | 速度 | 出处 |
| --- | --- | --- |
| `qwen3-asr-1.7b` | 11.3 分钟英文（100 条）11.0 s（约 60 倍实时）；15.8 分钟长英文 4.26 s（约 220 倍）；12 分钟长中文 2.44 s（约 290 倍）；decode 311–322 tok/s | 11-22，进程内 |
| `whisper-large-v3` | 11.3 分钟英文 19.1 s（约 35 倍实时）；decode 230 tok/s | 11-18，进程内 |
| `fireredasr2-aed` | 12 分钟中文 20.4 s（35 倍实时）；60 分钟 131 s（27 倍）；100 条短句逐条 50 s；CER zh100 2.06%、long_zh 0.69%，long_en WER 0.63% | 11-29，服务直测 |
| `parakeet-ultra` | 15.8 分钟英文 2.7 s（约 350 倍）；3 小时 31.7 s（341 倍）；en100 WER 2.14%（= 官方 FP32） | 11-29，服务直测 |
| `thewhisper-large-v3-turbo` | 60 分钟 17.7 s（203 倍）；en100 5.6 s，WER 1.76%；zh100 CER 7.38% | 11-29，服务直测 |
| `haas-ja-v1.0` | 2.7 小时日语长音频（11 条）38.8 s（250 倍实时）；FLEURS／JVNV 短句 193／173 倍；FLEURS CER 3.68%、JVNV 4.53%（与模型卡一致） | 11-30，经 HTTP |
| `qwen3-tts`／`-clone`／`-design` | 首段音频 0.08–0.14 s；实时率 0.17／0.18／0.17（约 5.5–6 倍实时） | 11-23，8 位，进程内 |
| `fish-drama-3` | 首段 0.17–0.20 s；实时率 0.37（约 2.6 倍实时）；加载约 2 s | 11-23 |
| `bs-roformer-leap-xe` | 1 分钟歌 4.0 s（15 倍实时）；10 分钟 27.6 s（21.7 倍）；30 分钟 80 s（22.5 倍）；加载 0.02 s | 11-29，服务直测 |
| `audio-analysis` | VAD／事件 60 min 2.3／2.6 s（1,400–1,570 倍）；分说话人 60 min 3.2 s（1,125 倍）；整段标签 3 h 4.1 s；对齐 100 句 1.8 s（290 倍）；说话人嵌入 1.5 s 窗 41 倍、等长 30 s 段 290 倍；Audiobox 60 min 4.4 s；UTMOSv2 100 句 35 s；冷启动约 9 s | 11-29，服务直测 |

### 嵌入、重排、决策

| 模型 | 速度 | 出处 |
| --- | --- | --- |
| `embeddinggemma-2` | 16 token 查询 5.6 ms；批量约 58,000 tok/s | 性能报告总览 |
| `embeddinggemma-2-multimodal` | 图片 0.04–0.12 s；5 s 音频 0.035 s；4 s 视频 0.34 s | 性能报告总览 |
| `qwen3-embedding-0.6b`／`4b`／`8b`、`voyage-4-nano` | 64 × 450 token：0.39／2.50 s、voyage 0.24 s；8b 短查询 29 ms | 性能报告总览 |
| `qwen3-reranker-0.6b`／`4b`／`8b` | 20 篇约 0.1／0.6／1.1 s | 性能报告总览 |
| `pplx-decider-flash` | 短请求 23–47 ms；8K／32.6K token 0.75／4.47 s | 11-23 |
| `elephant-1`／`mammoth-1` | 16.1K token 2.52／7.81 s | 11-23 |
| `joey-1`／`drex-v1.5` | 16K token 0.95 s／12.8K token 4.3 s | 11-23／11-16 |

## 5. 缺少实测的项

- `qwen3.8-flash-next-uncensored` 在现行 Strata（并发 MTP、chunk 2048、QSA 修复）上的速度和 wired 峰值：表中是 11-22 旧版数字。
- `hy4-flash` 从冷 SSD 加载（权重不在页缓存时）的时间；它按设计一次只跑一个请求，没有并发数字。
- 视频：768p 15 s 的 `best`／`standard`、首尾帧的 `turbo`／`fast`；15 s `fast` 是早期版本的数字，之后的 VAE 和 DiT 优化后没有重测整次。
- 图片：H3 4096² 与 Flash-Next 同驻的耗时只有优化前的约 120 s（11-16）；`qwen-image-2.1-turbo-pe` 的改写时间是旧版 Flash-Next 测的；`qwen-image-2.1` 2048²、`z-image-turbo` 多张（`n` > 1）没有测。
- 语音：TTS 8 位只有进程内实时率，没有经 HTTP 的端到端和长文本数字；Whisper 8 位没有长音频数字。
- 并存：第 3 节多数组合是按预约推算的，只有列出的几组实测过；多入口同时满载计算的速度没有系统测量。

# Strata Metal 部署

主要文本模型通过 Strata Metal 运行。当前路由包含 `qwen3.8-flash-next`、`qwen3.8-flash-next-uncensored`（均 2 槽 × 262144 token，Metal 省内存双槽，GPU 预约 69,500 MiB），以及按需切换的 `hy4-flash`（71,000 MiB）。2026-12-04 起默认常驻的是 `qwen4-35b-a3b`（1,048,576 token × 1 槽，51,000 MiB），Flash-Next 改为按需。这些参数来自目标 M5 Ultra 96 GiB 部署，不代表所有 Apple Silicon 都适用。

## 源码与优化

部署使用上游 Strata `v0.2.23`（`4560d0379`）和 [ain-soph/Strata](https://github.com/ain-soph/Strata/tree/serving) 的 Metal 补丁。Flash-Next、HY-4 Flash 与 Inkling 2 Mini 共用 [`d0e0f3115`](https://github.com/ain-soph/Strata/commit/d0e0f3115d2181a943b5e05a15e5e9ab9c3fccd4)，由 `native.lock.json` 固定。该版本在 `37e3c5abf` 基础上加入 `827a60320`（`ink_metal_m5max_cfg.h`、`ink_metal_runner.h`、`ink_metal_backend.mm`：将 `STRATA_INK_M5MAX=1` 与 DFlash 2 硬件白名单扩展至 Apple M5 Ultra）。Inkling 2 Mini 线上使用 M3 组合（`STRATA_INK_M5MAX=1`、`STRATA_INK_M5MAX_I8_TRUNK=0`、`STRATA_INK_M5MAX_FP8_KV=0`），在保留 F16 trunk + FP16 KV 零漂移的同时开启 M5U 快速 prefill 与 DFlash 2，避免未加白名单时 `--ring-check` 失败。请求省略采样参数时，Flash-Next 按上游使用模型卡采样。显式传入 `temperature: 0` 可继续使用贪心解码。上一版 Strata、Flash-Next 和 HY-4 Flash 可分别从 tag `serving-pre-inkling-m5u-20261128`（`37e3c5abf`）及旧版 `a21ef5378`、`4a6415f4e` 回滚。

该快照包含 Metal `--prefill auto` 修复。引擎 JSON 的 `parallel: 2` 生成 `--batch 2`，`STRATA_METAL_COMPACT_BATCH=1` 让预填与解码共用两套序列状态。MTP 草稿头为 Q2_0；`STRATA_METAL_BATCH_MTP=1` 让两路同时 decode 时每个槽也带 1 个草稿，在共享批窗口里验证（上游在 Metal 上关掉了 `--batch-mtp`；去掉这个 env 就只有单路请求做草稿）。KV 为 INT8。QSA indexer tail undo 默认开：被拒的草稿行写进 indexer tail 环的 key 在提交时恢复，长上下文（> 2051 cell）decode 与草稿窗口宽度无关、运行间可复现（`STRATA_METAL_QSA_UNDO=0` 回到旧行为；2026-11-24 起，长上下文较长生成的输出与之前不同）。`STRATA_METAL_PROMPT_CHUNK=2048`：Metal 的 prompt 每块读 2048 行，有意偏离上游默认的 1024 行。长提示 prefill 快约 13%，输出逐位相同，wired 多约 1.9 GiB；去掉这个 env 就回到 1024。其余按上游默认：图片由 Strata 自有的 Qwen 视觉塔处理；draft-cost 表开启，每台机器从前约 100 个真实请求被动学到（存于 `XDG_CONFIG_HOME/strata/draft-costs/`）；GPU keep-alive 开启。对话缓存不设 `--conversation-cache-mib`，由引擎在模型加载后按空闲内存自动定大小（可用内存减 2560 MiB 后的 40%，最多 8192 MiB，以 256 取整；本机常规加载为 7680–8192 MiB，引擎日志会写出取值）。不设大小时，服务端不加 `--conversation-cache-min-tokens 1024`，短会话也会停放。从内存缓存挤出的会话会写进权重目录下的 `conversation-spill/`（SSD 层，上限为 min(32 GiB, 空闲盘的 ¼)），续问时再读回。后续经过验证的 macOS 性能改动应先提交到引擎 fork，再更新部署锁定的 commit。本仓库不复制第三方引擎代码。

Qwen4-35B-A3B（`qwen4-35b-a3b`）需要上游 v0.2.26 起的 Qwen4 支持，单独用一个 release：[ain-soph/Strata `qwen4`](https://github.com/ain-soph/Strata/tree/qwen4) = 上游 v0.2.27（[`117c554a8`](https://github.com/ain-soph/Strata/commit/117c554a849ee34b46be7055de552d32fb1aa2b1)）+ 我们的两处改动（[`8ccf9f88e`](https://github.com/ain-soph/Strata/commit/8ccf9f88ea872966fd213776ee7f93d83e99de73)，2026-12-05）：QSA 索引 tail undo（`a0014a35b`，被拒草稿行的 key 还原）；Q6_K 专家 prompt GEMM 新 kernel `mm_gu7`/`mm_down7`（`d461f94aa`：组内每个 simdgroup 负责一个 16 行子块，threadgroup 每个 k 步只解包一次 Q6_K 块；输出逐位相同，prefill 32K +4.8%、131K +5.1%；`STRATA_PROMPT_V7=0` 退回旧 kernel）。`native.lock.json` 中的源 `strata-qwen4`，取值 `QWEN4_RELEASE`。引擎按 geometry q4_lite 构建（`build-metal-q4lite/strata`），另带同一 release 的 `build-vision/bin/strata-vision`。权重为 unsloth UD-Q6_K_XL 主干（`iq_pack.py --compat-bf16` 打包）+ Q8_0 n-gram 表（直接读，走页缓存，不 wired）+ mmproj-BF16；MTP 草稿头 q8_0 由 `STRATA_METAL_MTP_GGUF` 指定（不设时 Metal 加载 rt 同级的 q2_0）。原生 1,048,576 ctx（官方 rope 默认、无 YaRN；`--yarn-orig-ctx 1048576` 只是消掉引擎按 262144 给出的误报）。1 槽：该版本的 Metal 批窗口逐槽运行、多槽时关 MTP，`--batch N` 还要 N+1 套 KV。Flash-Next 的其余补丁（compact batch、并发 MTP、prompt chunk 2048）尚未移植到这个分支。切换 release：改 `.local/serving-values.json` 的 `QWEN4_RELEASE`，再跑 `tools/install_serving.py --update`（它同时渲染 `.local/serving.env` 和 `configs/qwen4-35b-a3b-q6-c1m.json`，引擎 exe 路径写在后者），然后 lsw-apply。

Strata 自带 `terminal/serve/server.py`，主仓库直接复用它提供 HTTP 接口；无需再写一个 Python 包装服务器。其 Python 运行依赖纳入主仓库的统一 uv 环境。

## 文件对应关系

| 文件 | 内容 |
| --- | --- |
| [`native.lock.json`](../native.lock.json) | Strata fork commit、Metal C++ 头文件校验值（ggml 与视觉代码随 Strata 源码自带） |
| [`tools/native.py`](../tools/native.py) | 拉取固定源码，构建 Flash-Next Metal、视觉编码器、HY-4 Flash Metal 与 Inkling 2 Mini Metal |
| [`platform/llama-swap/conf.d/strata.yaml`](../platform/llama-swap/conf.d/strata.yaml) | llama-swap 的两个聊天入口 ID、HTTP 启动命令和路由容量 |
| [`services/text/strata/configs/strata-ad427-c262k-p2-compact.json.in`](../services/text/strata/configs/strata-ad427-c262k-p2-compact.json.in) | AtomicChat AD-4.27 的引擎参数与视觉配置 |
| [`services/text/strata/configs/strata-uncensored-c262k-p2-compact.json.in`](../services/text/strata/configs/strata-uncensored-c262k-p2-compact.json.in) | Uncensored AD-4.27 的引擎参数与视觉配置 |
| [`services/text/inkling-2-mini/configs/inkling-2-mini-sq20-c128k-p2.json.in`](../services/text/inkling-2-mini/configs/inkling-2-mini-sq20-c128k-p2.json.in) | Inkling 2 Mini 的引擎参数、DFlash 2 与 M5U M3 环境变量 |
| [`models.required.json`](../models.required.json) | 需要另行迁移的模型目录与权重布局 |
| [`services/text/qwen4-35b-a3b/configs/qwen4-35b-a3b-q6-c1m.json.in`](../services/text/qwen4-35b-a3b/configs/qwen4-35b-a3b-q6-c1m.json.in) | Qwen4-35B-A3B 的引擎参数（1M ctx、MTP q8_0、视觉） |
| [`platform/llama-swap/conf.d/qwen4.yaml`](../platform/llama-swap/conf.d/qwen4.yaml) | `qwen4-35b-a3b` 入口、启动命令与容量 |
| [`tools/install_serving.py`](../tools/install_serving.py) | 由本机取值渲染引擎 JSON 和 `.local/serving.env`（`STRATA_RELEASE` 等） |

## 构建与启动路径

完成 `tools/bootstrap.sh` 后，可以只构建 Strata：

```sh
.venv/bin/python tools/native.py strata
```

`tools/native.py all` 也包含这一步。构建脚本准备 Metal C++ 头文件，构建 Strata 的三个 Metal 推理引擎和 Flash-Next 视觉编码器：

```text
.local/src/strata-d0e0f3115d21/
├── terminal/serve/server.py
├── build-metal-serving/strata
├── build-vision/bin/strata-vision
├── build-hy4/bin/strata-hy4-metal
├── build-inkling-serving/strata-inkling
└── serving-build.json
```

这些是本机构建产物，被 Git 忽略。`platform/llama-swap/conf.d/strata.yaml` 直接在线上使用，release 路径写成 `${env.STRATA_RELEASE}`（来自 `.local/serving.env`）；两个引擎 JSON 由 `*.json.in` 渲染到 `services/text/strata/configs/`。路由器按请求中的模型 ID 启动 HTTP 服务，再由 HTTP 服务启动 Metal 引擎。

HY-4 Flash 通过 `conf.d/hy4-flash.yaml` 按需加载。`inkling-2-mini` 入口 2026-12-04 按用户决定撤下、权重删除（旧片段 `.backup/platform/llama-swap/conf.d/inkling.yaml.20261204-rm-inkling`）；`tools/native.py` 仍会构建 `strata-inkling`，没有入口使用。

模型 pack、Metal GGUF、PLE、MTP 和视觉投影权重独立存储。迁移需要保留经过准备的目录布局，单独下载原始模型 checkpoint 不能替代现有转换产物。

本仓库已校验统一 Python 依赖及路由配置。全新系统上的源码重编译与完整推理恢复尚未演练；这份说明不将构建脚本误标为已完成冷安装验证。

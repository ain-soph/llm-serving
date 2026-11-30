# Haas-ja-v1.0：日语语音转写

入口 `haas-ja-v1.0`（2026-11-30 上线），与 `whisper-large-v3`、`qwen3-asr-1.7b` 并存；默认 ASR 仍是 `qwen3-asr-1.7b`。
接口与其他语音转写模型相同：`POST /v1/audio/transcriptions`（multipart），`response_format` = json / text / srt / vtt / verbose_json，
`timestamp_granularities[]=word` 时 verbose_json 带 `words`。

- 模型：Third Intelligence [Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0)（Apache-2.0），0.6B FastConformer
  编码器 + TDT 解码器（预测网络是 Kimi Delta Attention）。官方实现只支持 CUDA。
- 运行：社区 MLX 移植 [haas-ja-local](https://github.com/basyauma-tech/haas-ja-local)（Apache-2.0）的 fork
  [ain-soph/haas-ja-local](https://github.com/ain-soph/haas-ja-local/tree/serving)（`serving` 分支只放宽了 `requires-python`，
  代码未改），装在共用 `.venv`（commit 固定在 `uv.lock`）。服务 `services/asr/haas/server.py`，复用 `services/asr/http_api.py`。
- 权重：`~/models/haas-ja-v1.0-mlx` = [basyauma-tech/Haas-ja-v1.0-mlx](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx)，BF16，1.2 GB。
  编码器 BF16 计算，预测网络和联合网络 FP32（TF32 关，库的默认）；没有 KV 缓存（TDT），预测网络状态 FP32。

```sh
curl -s http://127.0.0.1:8080/v1/audio/transcriptions -H "Authorization: Bearer $KEY" \
  -F model=haas-ja-v1.0 -F file=@voice.wav -F response_format=srt
```

## 参数和限制（都是模型本身的约束）

| 字段 | 行为 | 原因 |
|---|---|---|
| `language` | 省略、`ja`、`japanese`、`auto` 都按日语；其他语言返回 400 | 模型只有日语词表，没有语言标记，不能识别别的语言 |
| `prompt`、`temperature` | 接受但不起作用 | TDT 没有文本上下文输入；解码是贪心 TDT（与 NeMo 相同），没有采样 |
| 音频长度 | 不限 | 超过 30 s 时按模型自带方式切块：在每个 30 s 处前后 2 s 内找最安静的 100 ms 窗口切开，每块单独解码再拼接。内存只取决于块长（约 32 s） |
| 时间戳精度 | 80 ms 一格 | 编码器帧 = 10 ms hop × 8 倍下采样；所有 start / end 都是 0.08 s 的倍数 |
| `words` | 是分词器的 piece（一到几个字），不是词 | 日语没有词间空格，模型只给 token 级时间 |
| 段（srt / vtt / segments） | 在句末标点（。！？!?…）、≥ 1.0 s 的停顿和 30 s 切块边界处分段 | 模型不输出段；按 token 时间拼成句子 |
| 最短音频 | 0.05 s（共用 HTTP 层的规则） | |

- 不用 Silero VAD 切分：评测里它几乎听不到无声耳语（19 分钟全程耳语的音轨只剩约 1/4 的字），见私有评测报告 `reports/ja-asr-eval.md`。
- 输入：16 kHz 单声道 16 位 WAV 直接读；其他格式由 ffmpeg 解码为 16 kHz 单声道（与其他 ASR 入口相同）。

## 正确性（2026-11-30，经 HTTP，M5 Ultra）

[asr-ja-bench v1.1](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)（模型卡用的基准）的 FLEURS 和 JVNV 子集，
按其 `rebuild.py` 的规则重建（全部转写都通过官方哈希校验），用官方打分库 jacer 1.2.0（v1.2 指标，语料级微平均）：

| 子集 | 发话数 | 时长 | CER strict | flex | kana | 模型卡（官方 NeMo，H200） |
|---|---:|---:|---:|---:|---:|---|
| FLEURS | 650 | 2.36 h | 3.68 | 3.01 | 2.38 | 3.67 / 2.98 / 2.34 |
| JVNV | 1,375 | 3.33 h | 4.53 | 3.07 | 2.26 | 4.53 / 3.08 / 2.26 |

与模型卡的差都在 0.04 个百分点以内。

另有 11 条私有日语长录音（共 2.7 h，含耳语和喘息）：经网关 :8080、直连服务和评测时直接调库，三者输出逐字相同。
回归：`bin/regress` 的 `asr-haas-ja-v1.0`（quick，FLEURS 一句 10.4 s）和 `asrlong-haas-ja-v1.0`（四句拼成 52 s，走 30 s 切块），
输入在 `evals/golden/inputs/ja/`（本机录制，不提交）。

## 速度和内存（独占 GPU）

| 项目 | 值 |
|---|---|
| 实时倍率（HTTP，11 条长音频共 2.7 h，c1） | 250 倍（9,693 s 音频 38.8 s） |
| 实时倍率（HTTP，FLEURS／JVNV 短句，c1） | 193／173 倍（每个请求的 HTTP 开销占比更大） |
| 加载 | 约 1 s 内 /health 就绪（权重在页缓存时） |
| wired 增量峰值 | +3,208 MiB（含 MLX 1 GiB 缓存上限）；RSS 峰值 2.4 GB |
| llama-swap `capacities.gpu` | 4,000 |
| prefill／decode tok/s | 不适用：TDT 不是自回归文本解码，用端到端实时倍率 |

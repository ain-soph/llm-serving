# MOSS-Audio 与 MOSS-Music 8B

MOSS-Audio 用于语音、环境音和一般音频问答。MOSS-Music 面向音乐描述、歌词转写、曲式与乐理分析。每个系列都提供 Instruct 和 Thinking。四套权重均来自 OpenMOSS，许可为 Apache-2.0。

| 服务模型 ID | Hugging Face 检查点 |
| --- | --- |
| `moss-audio-8b-instruct` | [MOSS-Audio-8B-Instruct](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-8B-Instruct) |
| `moss-audio-8b-thinking` | [MOSS-Audio-8B-Thinking](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-8B-Thinking) |
| `moss-music-8b-instruct` | [MOSS-Music-8B-Instruct](https://huggingface.co/OpenMOSS-Team/MOSS-Music-8B-Instruct) |
| `moss-music-8b-thinking` | [MOSS-Music-8B-Thinking](https://huggingface.co/OpenMOSS-Team/MOSS-Music-8B-Thinking) |

## 调用

向网关的 `POST /v1/chat/completions` 发送 OpenAI 聊天请求。音频用 `input_audio` 的 Base64 内容，或用 `audio_url` 的 `data:audio/…;base64,…` URL。支持文本消息、多条用户音频和 SSE 流式返回。Thinking 变体将模型输出的推理段放入 `reasoning_content`，回答放入 `content`。

```python
import base64
import os
from pathlib import Path

import requests

sample = base64.b64encode(Path("clip.wav").read_bytes()).decode()
response = requests.post(
    "http://127.0.0.1:8080/v1/chat/completions",
    headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
    json={
        "model": "moss-audio-8b-instruct",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"format": "wav", "data": sample}},
                {"type": "text", "text": "请用中文描述这段音频。"},
            ],
        }],
        "max_completion_tokens": 256,
    },
    timeout=120,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

上下文为模型上限 40,960 token（输入加输出），API 不再另设上限。音频约 12.5 token/秒，另加每 2 秒一个时间标记，30 秒窗口约 420 token，长音频约 14.3 token/秒，单请求最多约 2,860 秒音频（多段合计）。超过上下文的请求返回 400。JSON 最大 1 GiB，足够容纳最长音频的 48 kHz 双声道 16 位 WAV。

`max_completion_tokens`（或 `max_tokens`）可取到上下文剩余量，不传时为 1,024 与剩余上下文中的较小值。采样字段均可选，只校验数学定义域：`temperature` ≥ 0（默认 0，即贪心）、`top_p` ∈ (0, 1]、`top_k` ≥ 0（0 为关闭）、`min_p` ∈ [0, 1]、`repetition_penalty` > 0、`presence_penalty`／`frequency_penalty`（任意有限数）及各自的 `*_context_size` ≥ 1（默认 20）、`logit_bias`（token id → 偏置）、`n` ≥ 1（多个候选并行生成）、`seed`（第 i 个候选用 `seed + i`，与同批其他请求无关，可复现）。设置 `stream: true` 启用 SSE（`n` > 1 时各候选按 `index` 交错输出），`stream_options.include_usage: true` 在结尾返回 token 用量。

并发请求自动连续批处理：每个模型进程最多 64 路同时解码，新请求随时加入，结束的立即离开。显存预算是一个完整上下文：路数 × 最长一路的（prompt + `max_tokens`）≤ 40,960 位置，超出的请求排队等待。批量打标时请传入实际需要的 `max_tokens`（例如 64–128）：30 秒窗口（约 440 token）配 `max_tokens: 64` 时 64 路可同时运行；不传则每路按 1,024 预留，只能 27 路。单独一个请求的输出与旧版单路逐 token 相同；同批多路时与单路的差别只在 BF16 舍入（对 FP32 参考的误差相同），贪心输出可能在若干 token 后出现不同措辞。

## 权重准备

用 `hf` 下载下面的固定版本。目标是 `$LLM_MODELS` 中与服务 ID 同名的目录，默认位于 `~/models`。

```sh
models="${LLM_MODELS:-$HOME/models}"
hf download OpenMOSS-Team/MOSS-Audio-8B-Instruct --revision d4dc5a6d8cd79b43dcd82884c75e303b1ecd016d --local-dir "$models/moss-audio-8b-instruct" --exclude 'assets/*' --exclude 'examples/*'
hf download OpenMOSS-Team/MOSS-Audio-8B-Thinking --revision aacbb8036eb06dd968c105f91d2663af8fbee720 --local-dir "$models/moss-audio-8b-thinking" --exclude 'assets/*' --exclude 'examples/*'
hf download OpenMOSS-Team/MOSS-Music-8B-Instruct --revision fce7f8304e96cc2d3398b8106456cbb2ecec3139 --local-dir "$models/moss-music-8b-instruct" --exclude 'assets/*' --exclude 'examples/*'
hf download OpenMOSS-Team/MOSS-Music-8B-Thinking --revision 2ce899988b94b8ecc5dd0dacbc5ce1874d3500e3 --local-dir "$models/moss-music-8b-thinking" --exclude 'assets/*' --exclude 'examples/*'
```

由生产 `.venv` 中已有的 mlx-audio 执行。每个变体按需加载，独立预约 GPU 内存，空闲 1800 秒后卸载。每次加载 MOSS 时，容量路由会在需要空间时卸载 Flash-Next。见[实测数据](performance.md#moss-audio-与-moss-music-8b)。

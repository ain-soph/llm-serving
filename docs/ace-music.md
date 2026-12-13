# ACE Music V1 Flash

`ace-music-v1-flash` 通过 llama-swap 按需加载，使用原生 MLX 与 4 位语言模型。空闲 600 秒释放 GPU，已生成的歌曲保存在 `data/ace-music/versions/`。卸载后再次取文件会启动模型，已完成的作品会从原目录读取。

## 生成与下载

使用现有网关的 Bearer API Key。下例的 `wait=1` 会等任务结束，让 llama-swap 在整次生成期间保留 GPU 份额。HTTP 返回中的 `status` 是歌曲状态，`id` 是文件下载所需的会话 ID。

```sh
base=http://127.0.0.1:8080/upstream/ace-music-v1-flash
curl -fsS "$base/api/sessions?wait=1" \
  -H "Authorization: Bearer $LLM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"caption":"Warm instrumental piano trio","duration":30,"seed":42}'
curl -fsS "$base/api/sessions/$SONG_ID/flac" \
  -H "Authorization: Bearer $LLM_API_KEY" -o song.flac
```

省略 `wait=1` 可立即拿到会话 ID，再用 `GET /api/sessions/$SONG_ID` 或 `GET /api/sessions/$SONG_ID/events?since=0` 查询。异步任务可能随显存换出而暂停，可调用同一会话的 `POST /api/sessions/$SONG_ID/resume` 接续。使用 `lyrics` 提供歌词，`duration` 指定目标秒数。HTTP 响应里的资源路径相对于该模型的 `/upstream/ace-music-v1-flash` 前缀。[官方请求字段](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.1.0/docs/API.md)

## MCP 工具（2026-12-13）

聊天模型经 llm-mcp 的 `generate_music`（描述、歌词、时长、seed、1–4 首）和 `get_music`（重取文件或等没完成的歌）使用它，
默认返回 32 位浮点 WAV（由 `/pcm` 原始样点拼成），也可选 `flac`、`mp3`；在 Open WebUI 里存进对话文件库、用 `display_file` 播放。
细节见 `docs/clients.md` 的“MCP 服务”。

## 恢复运行文件

从仓库根目录运行以下命令。Python 依赖由共享的 `uv.lock` 固定。模型和原生程序分别固定到官方快照和 v0.1.0 发布包。

```sh
tmp=$(mktemp -d)
curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/download/v0.1.0/acemusic-darwin-arm64.tar.gz -o "$tmp/acemusic.tar.gz"
printf '%s  %s\n' 9266a1d4d0bfc90b7db18c0046bc6ae853e258be94c707646fbd7a39d97cecc7 "$tmp/acemusic.tar.gz" | shasum -a 256 -c -
mkdir -p services/audio/ace-music/bin
tar -xzf "$tmp/acemusic.tar.gz" -C services/audio/ace-music/bin acemusic
HF_HUB_DISABLE_XET=1 hf download ACE-Music/ACE-Music-V1-Flash \
  --revision 5d871e92f030e22ff9f2f8b1c61c78ffc7de6549 \
  --local-dir "${LLM_MODELS:-$HOME/models}/ace-music-v1-flash" \
  --include 'config.json' --include 'LICENSE*' --include 'lm/*' \
  --include 'drafter/*' --include 'dit/*' --include 'decoder/*'
uv sync --frozen
```

ACE Music 代码采用 Apache-2.0，其权重受专门的 Community License 管辖。[ACE Music](https://acemusic.ai) · [权重许可](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/5d871e92f030e22ff9f2f8b1c61c78ffc7de6549/LICENSE)

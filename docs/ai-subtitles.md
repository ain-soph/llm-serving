# AI 字幕（kikoeru worker）：已迁出

2026-12-13 起，kikoeru 的 AI 字幕 worker（haas 日语 ASR + 中文翻译，以及配套的交互 CLI 和监控）不在这个仓库里了：
它在 Mac mini 上和 kikoeru 一起以容器运行，像其它 API 客户端一样调用本机的 llama-swap 网关（`/v1/audio/transcriptions`、
`/v1/chat/completions`）。Mac Studio 只提供标准的 AI 服务（用户决定）。

这里的最后版本：代码 `services/subtitles/` 在 2d05725，说明（本页旧版）在 b84c575；两者的历史已一并带到新位置。

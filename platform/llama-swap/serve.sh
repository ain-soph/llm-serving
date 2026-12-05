#!/bin/zsh
# Start llama-swap (OpenAI-compatible API on port 8080) in front of llama-server and the H3-Image wrapper.
# Models are defined in config.yaml next to this script, plus one fragment per area in conf.d/*.yaml
# (models and selectors only; a model ID may be defined once). Each request is routed by its "model" field,
# and the capacity router keeps loaded whatever fits in the GPU pool (bin/gpu-pool), unloading by evict_cost.
# Listens on 127.0.0.1:8081 only; the Caddy gateway (platform/gateway, com.local.llm-gateway) serves :8080.
# API key is read from .api_key in this directory and passed to llama-swap as LLAMA_API_KEY.
# The previous llama-server router setup is kept in legacy-router/.
# Usage: ./serve.sh [extra llama-swap args...]
set -e
DIR="${0:A:h}"

export LLAMA_API_KEY="$(<"$DIR/.api_key")"
# machine values and the capacity pool (config.yaml / conf.d use ${env.NAME}); see env.sh
export LLM_SERVING="${LLM_SERVING:-${DIR:h:h}}"
source "$DIR/env.sh"
# record the effective config this llama-swap starts with ("hash pid epoch"; exec keeps the pid): bin/lsw-apply skips
# a restart that would change nothing (2026-12-04). Never fatal.
h="$("$LLM_SERVING/bin/lsw-apply" --config-hash 2>/dev/null)" || h=
if [[ -n $h ]]; then
  { mkdir -p "$LLM_SERVING/.locks" && print -r -- "$h $$ $(date +%s)" > "$LLM_SERVING/.locks/lsw-config.started"; } 2>/dev/null || true
fi
exec llama-swap \
  -config "$DIR/config.yaml" \
  -config-dir "$DIR/conf.d" \
  -listen 127.0.0.1:8081 \
  "$@"

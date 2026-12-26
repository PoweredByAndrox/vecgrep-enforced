#!/bin/sh
# One shared VecGrep MCP server for every Claude Code session: http://127.0.0.1:8795/mcp
# Edit the roots, make the file executable, then name it as "server_command" in guard.json.
export VECGREP_HTTP_PORT=8795
export VECGREP_REFRESH_ROOTS="$HOME/code/my-app;$HOME/code/my-api"
export VECGREP_REFRESH_SECONDS=300
export VECGREP_MODEL=jinaai/jina-embeddings-v2-base-code
export VECGREP_MAX_FILE_BYTES=2097152
# GPU: a folder that holds the onnxruntime-gpu package (docs/CONFIGURATION.md). Leave it out for the CPU.
# export VECGREP_ORT_CUDA_DIR="$HOME/tools/ort-cuda"
mkdir -p "$HOME/.vecgrep"
exec vecgrep >> "$HOME/.vecgrep/server.log" 2>&1

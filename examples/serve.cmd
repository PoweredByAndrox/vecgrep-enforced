@echo off
rem One shared VecGrep MCP server for every Claude Code session: http://127.0.0.1:8795/mcp
rem Edit the roots and the log folder, then name this file as "server_command" in guard.json.
set VECGREP_HTTP_PORT=8795
set VECGREP_REFRESH_ROOTS=C:\code\my-app;C:\code\my-api
set VECGREP_REFRESH_SECONDS=300
set VECGREP_MODEL=jinaai/jina-embeddings-v2-base-code
set VECGREP_MAX_FILE_BYTES=2097152
set PYTHONIOENCODING=utf-8
rem GPU: a folder that holds the onnxruntime-gpu package and cuDNN 9 (docs/CONFIGURATION.md). Leave it out for the CPU.
rem set VECGREP_ORT_CUDA_DIR=C:\tools\ort-cuda
rem set VECGREP_BATCH_SIZE=512
if not exist "%USERPROFILE%\.vecgrep" mkdir "%USERPROFILE%\.vecgrep"
vecgrep >> "%USERPROFILE%\.vecgrep\server.log" 2>&1

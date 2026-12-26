# Server configuration

Everything is an environment variable.

## Server

| Variable | Default | Meaning |
|---|---|---|
| `VECGREP_HTTP_PORT` | empty | Set: one shared streamable-HTTP server on `127.0.0.1`. Empty: stdio, one process per session |
| `VECGREP_REFRESH_ROOTS` | empty | Index roots to follow live, separated by `;`. Roots without an index are built at start |
| `VECGREP_REFRESH_SECONDS` | `0` | Seconds between two full comparisons with the disk, which catch events the watcher missed. `0`: none, and new roots are not built automatically |
| `VECGREP_STATS_PORT` | `8794` | Port of the dashboard. It runs when `VECGREP_REFRESH_ROOTS` is set |
| `VECGREP_HOME` | `~/.vecgrep` | Where the indexes live |

## What is indexed

| Variable | Default | Meaning |
|---|---|---|
| `VECGREP_MAX_FILE_BYTES` | `524288` | Larger files are skipped |
| `VECGREP_MAX_FILE_BYTES_EXT` | empty | Other limits per type: `.sql=8388608;.md=4194304` |
| `VECGREP_ALSO_INDEX` | empty | File types to index in a top folder that `.gitignore` hides: `notes=*.md,*.py` |

`.gitignore` files are followed the way git does, and files git tracks stay indexed. A `.vecgrepignore` in the root uses the same
syntax, is applied last and always wins. Folders such as `node_modules`, `build`, `dist`, `target` and `.venv` are always
skipped.

## Model

| Variable | Default | Meaning |
|---|---|---|
| `VECGREP_MODEL` | `isuruwijesiri/all-MiniLM-L6-v2-code-search-512` | Embedding model. `jinaai/jina-embeddings-v2-base-code` is slower and finds more |
| `VECGREP_BACKEND` | `onnx` | `onnx` (fastembed) or `torch` (needs the `torch` extra) |
| `VECGREP_BATCH_SIZE` | `64` | Texts per batch; 512 suits a GPU |
| `VECGREP_ORT_CUDA_DIR` | empty | Folder with the CUDA build of ONNX Runtime. Empty: CPU |
| `FASTEMBED_CACHE_PATH` | fastembed's own | Where models are kept |

An index remembers its model. After changing `VECGREP_MODEL`, rebuild with `index_codebase(force=true)`; the root guard refuses
that call, so run it with the hook off or from another MCP client.

### GPU on Windows

`VECGREP_ORT_CUDA_DIR` is a folder made with `pip install --target <folder> onnxruntime-gpu` that also holds cuDNN 9 under
`nvidia/cudnn/bin` (the layout of the `nvidia-cudnn-cu12` and `nvidia-cudnn-cu13` packages). The CUDA runtime comes from
`CUDA_PATH`. When the folder is set and CUDA does not load, the server reports an error instead of quietly using the CPU.
On Linux the folder is put first on the import path and the system loader finds the CUDA libraries; this path is untested.

## Search and memory

| Variable | Default | Meaning |
|---|---|---|
| `VECGREP_RETRIEVE_MODE` | `mix` | `mix` (keywords first, then vectors), `fuse` (reciprocal rank fusion), `kw`, `vec` |
| `VECGREP_EXACT_ROW_LIMIT` | `50000` | Up to this many chunks the vector search is exact; above it an ANN index is used |
| `VECGREP_FIND_USES_CACHE_MB` | `1024` | Text kept in memory for `find_uses` |
| `VECGREP_INDEX_CACHE_MB`, `VECGREP_METADATA_CACHE_MB` | `512`, `256` | LanceDB caches, shared by all roots |

## Cloud providers

`index_codebase(provider="openai" | "voyage" | "gemini")` sends chunks to that service. It needs the extra
(`pip install "./vecgrep-enforced[openai]"`) and `VECGREP_OPENAI_KEY`, `VECGREP_VOYAGE_KEY` or `VECGREP_GEMINI_KEY`. This code
comes from upstream unchanged and is not covered by the tests here.

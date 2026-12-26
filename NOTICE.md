# Notice

vecgrep-enforced is a modified version of [VecGrep](https://github.com/VecGrep/VecGrep) 2.0.0 (PyPI package `vecgrep`),
copyright (c) 2026 iamvirul, used under the MIT license. The license text in [LICENSE](LICENSE) covers the original work and
the changes.

In the source, `Fork addition` and `Fork change` mark the places that differ from upstream.

| File | State |
|---|---|
| `src/vecgrep/migrate.py` | unchanged |
| `src/vecgrep/server.py` | changed: 15 new tools, shared HTTP mode, live sync, paging, caches |
| `src/vecgrep/store.py` | changed: keyword column, row ids that name the file version, shared cache limits |
| `src/vecgrep/chunker.py` | changed: PHP, text outside functions, no recursion limit |
| `src/vecgrep/embedder.py` | changed: CUDA through ONNX Runtime, a model per index |
| `src/vecgrep/graph.py` | changed: name paths, C/C++, C#, PHP, declarations, incremental updates |
| `src/vecgrep/neon.py` | new: BM25 and vector retrieval, CUDA setup, parser loading |
| `src/vecgrep/codenav.py` | new: symbol trees, references and edits on tree-sitter |
| `src/vecgrep/brief.py` | new: the text of `task_brief` |
| `src/vecgrep/live.py` | new: watcher, freshness checks, statistics server |
| `src/vecgrep/ignore.py` | new: `.gitignore` with git semantics |
| `src/vecgrep/sc_chunk.py` | new: PROC/FUNC script files |
| `src/vecgrep/accept_guard.py` | new: keeps the Windows listener open after a reset connection |
| `src/vecgrep/dash.html`, `dash.py` | new: web and console dashboards |
| `hooks/`, `skills/`, `examples/`, `tests/`, `docs/` | new |

The names and behaviour of the symbol tools follow [Serena](https://github.com/oraios/serena). No Serena code is included.

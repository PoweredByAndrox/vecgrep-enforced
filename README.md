# vecgrep-enforced

[![tests](https://github.com/PoweredByAndrox/vecgrep-enforced/actions/workflows/tests.yml/badge.svg)](https://github.com/PoweredByAndrox/vecgrep-enforced/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Code search for Claude Code that the agent cannot walk around.

It has two halves:

1. **An MCP server** that indexes your repositories and answers semantic, exact and symbol-level questions about them.
   It is a fork of [VecGrep](https://github.com/VecGrep/VecGrep) 2.0.0 by iamvirul.
2. **Claude Code hooks and a skill** that refuse `grep`, `rg`, `find`, `Select-String` and every homemade replacement for
   them, and point the agent to the right MCP tool instead.

## Why

Telling an agent "use the index, not grep" in `CLAUDE.md` does not hold. In practice it calls the index once, for form's sake,
and returns to Grep. Refuse the Grep tool, and it runs `grep` in the shell. Refuse that, and it writes the same search as
`cat file | grep`, `sed -n '/x/p'`, a python heredoc or `node -e`. Each of these floods the context with raw lines, and whole
files get read to find one function.

The hook in this repository was written against those exact moves, one by one. It looks at what a command *does*: it splits
pipelines, unwraps `bash -c`, reads heredocs, and parses python with `ast` (local imports included) to tell a content search
from a build, a test run or a mechanical edit.

A ban only works when the replacement is good enough. That is why the server got an exact census (`find_uses`), symbol
tools, and an index that follows the disk live.

## What the agent sees

```text
> grep -rn "RetryPolicy" src

Refused: grep is a content search. Search code with the VecGrep MCP tools only: ... find_uses gives every line that
holds an exact text (the replacement for grep, with glob and count) ...

> find_uses(path="C:/code/my-app", texts=["RetryPolicy"], glob="src/*")

src/net/client.py:14: from .retry import RetryPolicy
src/net/retry.py:8: class RetryPolicy:
find_uses: 2 lines in 2 files; shown lines 1-2 of 2, no more
```

## Compared with upstream VecGrep 2.0.0

| | Upstream 2.0.0 | This fork |
|---|---|---|
| Tools | 8 | 23 |
| Search | vector only | BM25 keywords and vectors combined, then graph re-ranking |
| Exact text | no | `find_uses`: every matching line, paged, with a total |
| Symbols | graph search | outline, bodies, references, declarations, implementations, call paths |
| Edits by symbol | no | replace, insert, rename (dry run first), safe delete |
| C and C++ functions in the graph | none (`function_definition` has no name field) | definitions, declarations, prototypes, classes, macros |
| C# | no calls in the graph | calls resolved through namespaces, usings, base classes and extension methods |
| PHP | no | functions, methods, classes, calls |
| Text outside functions (macros, constants, tables) | not indexed when the file has functions | every line with text is indexed |
| Freshness | on demand, or a watcher | watcher, plus a flush before every search, plus a check of every hit against the disk |
| Processes | one server and one model per session | one shared HTTP server for all sessions |
| GPU | through PyTorch | ONNX Runtime CUDA, with memory given back after each batch |
| `.gitignore` | simplified | git semantics (`!`, anchored patterns, nested files), plus `.vecgrepignore` |
| Dashboard | no | web page and console view |

It also fixes a data loss bug: after an edit, `replace_file_chunks` deleted the chunks the edit had *not* touched, because old
and new rows shared an id. Files slowly vanished from search. There is a regression test for it.

## Install

You need Python 3.12 (`tree-sitter-languages` has no wheels for later versions) and Claude Code.

```bash
git clone https://github.com/PoweredByAndrox/vecgrep-enforced
uv tool install --python 3.12 ./vecgrep-enforced
```

or `pip install ./vecgrep-enforced` inside a Python 3.12 environment. The package installs the commands `vecgrep` and
`vecgrep-dash`. It replaces the PyPI package `vecgrep`, so do not install both into one environment.

There are two ways to run it. Start with the first; move to the second when you work in several sessions at once.

### A. One server per session (simplest)

```bash
claude mcp add --scope user vecgrep -- vecgrep
```

Ask Claude to run `index_codebase` and `index_graph` on your repository once. For the hooks, set `"port": 0` in `guard.json`,
because there is no shared server to probe.

### B. One shared server for all sessions

The model is loaded once, and the index follows the disk.

1. Copy [`examples/serve.cmd`](examples/serve.cmd) (Windows) or [`examples/serve.sh`](examples/serve.sh), and set your
   repositories in `VECGREP_REFRESH_ROOTS`.
2. Start it. The first run downloads the embedding model and builds every index by itself.
3. Register it:

   ```bash
   claude mcp add --scope user --transport http vecgrep http://127.0.0.1:8795/mcp
   ```

## Turn the ban on

1. Copy [`examples/guard.example.json`](examples/guard.example.json) to `~/.vecgrep/guard.json` and list your index roots.
2. Merge [`examples/settings.example.json`](examples/settings.example.json) into `~/.claude/settings.json`, with the real path
   of the [`hooks`](hooks) folder. Leave the `SessionStart` part out in setup A.
3. Copy [`skills/vecgrep-first`](skills/vecgrep-first) to `~/.claude/skills/`. It teaches the agent which tool answers which
   question.
4. Take what you need from [`examples/CLAUDE.md`](examples/CLAUDE.md) for your own `CLAUDE.md`.

Start a new session and ask Claude to grep for something. The refusal should name `find_uses`.

The hooks use the Python standard library only, so any `python` 3.10 or later can run them.

### What is refused, and what is not

| Refused | Allowed |
|---|---|
| The Grep tool, Glob with `**` | Glob in one folder, Read |
| `grep`, `rg`, `ag`, `ack`, `findstr`, `Select-String`, `git grep`, `git log -S` | `make test \| grep FAIL` (filtering a program's output) |
| `cat f \| grep x`, `git show rev:f \| grep x` | `git diff --name-only \| grep cpp` |
| `sed -n '/x/p' f`, `awk '/x/' f` | `sed -n 10,40p f`, `sed -i s/a/b/ f` |
| `find`, `fd`, `ls -R`, `Get-ChildItem -Recurse` in an index root | the same outside every root |
| python, node, perl, ruby or php that searches indexed source | tests, builds, mechanical edits, any work on logs, tables and JSON |
| opening the index store from a script | |

The search guard **fails open**: with a missing configuration, a server that does not answer or an error of its own, it
allows the call and says so on stderr. A session is never left with neither VecGrep nor grep.

It is a guard rail for a cooperative agent, not a security boundary. Someone who wants to get around it can.

More in [docs/HOOKS.md](docs/HOOKS.md).

## Tools

Every tool takes `path`, the absolute path of one index root.

| Tool | What it answers |
|---|---|
| `task_brief` | Start here: ranked files, the symbols around the hits, a census of the names in the task, line ranges to read |
| `hybrid_search` | Where, how and what questions, re-ranked by the code graph |
| `search_code` | The same without the graph |
| `find_uses` | Every line that holds an exact text |
| `find_references` | Every use of a symbol in code, without comments and strings |
| `outline` | The symbols of one file with lines and signatures |
| `find_symbol` | A function, class or macro by name path (`Player/Update`), with its body on request |
| `symbol_context` | Body, declarations, callers, callees and class members in one answer |
| `find_declaration`, `find_implementations` | Declarations, definitions, derived classes, overrides |
| `call_path` | The shortest chain of calls from A to B |
| `search_graph`, `graph_neighbors` | Nodes and edges of the code graph |
| `replace_symbol_body`, `insert_before_symbol`, `insert_after_symbol` | Edits by symbol |
| `rename_symbol` | Rename at every use; a dry run until `apply=true` |
| `safe_delete_symbol` | Delete only when nothing uses it |
| `index_codebase`, `index_graph`, `get_index_status`, `stop_watching`, `fill_line_gaps` | Index upkeep |

Arguments, answers and limits are in [docs/TOOLS.md](docs/TOOLS.md).

**Languages.** Symbols and graph: C, C++, C#, Python, JavaScript, TypeScript, Go, Rust, Java, PHP, Ruby, Swift, Kotlin, and
PROC/FUNC script files (`.sc`, `.sch`). Everything is parsed with tree-sitter: no compiler, no compile database and no
language server. Other text files (Markdown, SQL, shaders, YAML and more) are searchable as text.

## Dashboard

With a shared server, open <http://127.0.0.1:8794/> for the queue, the size of each index, and every request with its timing
and answer. `vecgrep-dash` shows the same in a console.

![Dashboard](docs/dashboard.jpg)

## Measurements

These come from the author's own use on one Windows machine and one private C++ code base of 392,346 chunks, with 24 questions
whose answers were known. They are not a public benchmark, so expect other numbers on your code.

| | Before | After |
|---|---|---|
| Right file in the top 10, upstream defaults against this fork's retrieval with `jina-embeddings-v2-base-code` | 8 of 24 | 19 of 24 |
| One search on that table, exact scan against the ANN index with refinement | 1.09 s, 1176 MB read | 0.06 s, 2 MB read |
| GPU memory held after a batch of 96 rows | 5436 MB | 1212 MB |

## How it works

```mermaid
flowchart LR
    A[Claude Code] -->|tool call| H{PreToolUse hooks}
    H -->|grep, find, scripts that search| R[Refused, with the tool to use]
    R --> A
    H -->|mcp__vecgrep__*| S[Shared MCP server]
    D[(Repositories)] -->|file watcher| Q[Queue]
    Q --> C[tree-sitter chunks and symbols]
    C --> V[(LanceDB: vectors and BM25)]
    C --> G[(Code graph)]
    S -->|flush queue, then search| V
    S --> G
```

Before every search the server indexes the files that changed, and it compares each hit with the file on disk. A result that
still cannot be brought up to date is marked instead of being returned as current. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Privacy

Everything runs locally. With the default provider no code leaves the machine; the embedding model is downloaded from Hugging
Face once. Both servers listen on `127.0.0.1` only and have no authentication, so any program on the machine can query them.
The cloud providers (`openai`, `voyage`, `gemini`) send code chunks to those services and are used only when you ask for one.

## Limits

- Names are resolved by text, not by type. `obj.Run` of two classes cannot be told apart, so read the dry run of
  `rename_symbol`.
- "No callers" is not proof. Calls through pointers, delegates, interfaces and virtual methods may be missing, and the tools
  say so.
- In JavaScript, TypeScript, Go and Rust the graph holds plain calls `f()` only, not `a.f()`. For Ruby, Swift and Kotlin it
  holds none. `find_references` still lists every use.
- Developed on Windows. Linux is covered by the test suite; macOS is untested.

## Development

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
python -m pytest
```

The tests use a throwaway index folder and a stand-in embedder, so they download nothing and never touch `~/.vecgrep`.

## Credits and license

MIT, see [LICENSE](LICENSE). The original VecGrep is copyright (c) 2026 iamvirul, and
[the upstream project](https://github.com/VecGrep/VecGrep) deserves the credit for the idea and the foundation. The symbol
tools follow the design of [Serena](https://github.com/oraios/serena), written from scratch on tree-sitter. This fork is not
affiliated with either project, nor with Anthropic. [NOTICE.md](NOTICE.md) lists what changed, file by file.

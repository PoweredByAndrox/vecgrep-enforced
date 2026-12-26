# Architecture

One process, standard Python, no compiler and no language server.

```text
server.py      MCP tools (FastMCP, stdio or streamable HTTP)
  live.py      file watcher, freshness, reconcile pass, statistics server
  store.py     LanceDB tables: chunks (vector, text, keywords), file_stats, meta
  neon.py      retrieval: BM25 and cosine, combined; CUDA setup; parser loading
  embedder.py  local ONNX or torch model, or a cloud provider
  chunker.py   files to chunks (sc_chunk.py for PROC/FUNC scripts)
  graph.py     code graph: files and symbols; contains, calls, imports, inherits, defines
  codenav.py   symbol trees, references and text edits on tree-sitter
  brief.py     the text of task_brief
```

Each root has a folder of its own under `~/.vecgrep`, named by a hash of its path: `lancedb/`, `graph.json`, `merkle.json` and
`empty.json`.

## Indexing

A file is cut at functions and classes. Lines outside them (macros, constants, tables) land in windows of 50 lines, so every
line with text is in some chunk. Each chunk stores its vector, its text and a keyword column: the text, every identifier split
into words (`AddContentFolder` gives "add content folder"), and the words of the path.

## Search

`search_code` takes candidates from BM25 and from cosine similarity. By default the first 60 % of a page are keyword hits and the
rest are vector hits. `hybrid_search` turns the rank of each candidate into a score and blends it with the distance to the
symbols in the graph that match the query. Pages are stable: the order does not depend on how far you read.

`find_uses` does not rank. It matches the exact text against every indexed line, sorted by file and line. It first indexes files
that changed, so it can serve as the count before a rename.

## Staying current

1. A watcher queues every change the moment it happens. A worker indexes it one second after the last event of the file.
2. A search first indexes what is still queued for its root, for at most 20 seconds. If that is not enough, the answer lists the
   files that are behind.
3. Each hit is compared with the file on disk by size and time. A changed file is indexed again and the search repeated. A hit
   that is still behind is marked `[file changed after indexing]`.
4. Every `VECGREP_REFRESH_SECONDS` the whole tree is compared with the index, and old table versions are removed.

Steps 1, 2 and 4 need `VECGREP_REFRESH_ROOTS`. Step 3 always works for `search_code`, `hybrid_search` and `task_brief`.

## Symbols without a compiler

Real C and C++ breaks tree-sitter grammars: export macros in class heads, `#if` branches that each open a brace, calling
conventions, MSVC inline assembly. `codenav.prepare` replaces such constructs with blanks *of the same length* before the
parse, so every line and column still points into the original file. If errors remain, the file is parsed again with only the
conditional lines blanked, then with the first branch of each conditional, and the parse with the fewest errors wins. `outline`
names the lines where the parse still broke.

A call is linked by name: to the class it is qualified with, else to the caller's class and its bases, else to the same file, else
to the one file that defines the name. An ambiguous name is not linked. C# uses namespaces, usings, field types and argument
counts as well. The tools say when a language has no calls in the graph, so an empty list is not mistaken for proof.

## One shared server

Tools run in worker threads, so a long index pass does not block other sessions. HTTP is stateless with plain JSON replies: a
restart strands nobody. On Windows, `accept_guard.py` keeps the listener open when a client resets its connection during accept;
the asyncio default is to close the listener and leave a process that answers nobody.

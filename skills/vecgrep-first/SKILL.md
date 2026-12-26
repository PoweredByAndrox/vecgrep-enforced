---
name: vecgrep-first
description: Use when you need to find, count, trace, rename or read code in a repository that VecGrep indexes, before any Grep, Glob, find, rg, findstr or Select-String call, and when a hook has refused one of those with "Search code with the VecGrep MCP tools only".
---

# VecGrep first

Code in an indexed root is searched with the `mcp__vecgrep__*` tools and with nothing else. A shell search is not a
fallback, and neither is the same search written in python, node, sed or awk.

If the tools are deferred, load them in one call:
`ToolSearch select:mcp__vecgrep__task_brief,mcp__vecgrep__find_uses,mcp__vecgrep__find_references,mcp__vecgrep__outline,mcp__vecgrep__find_symbol,mcp__vecgrep__symbol_context,mcp__vecgrep__hybrid_search,mcp__vecgrep__search_code`

## Pick the tool by the question

| Question | Tool |
|---|---|
| Where do I start on this task? | `task_brief` (task in English, with every exact name you know) |
| Where / how / what handles X? | `hybrid_search`; `search_code` when there is no graph yet |
| Every line that holds this exact text (what grep was for) | `find_uses` (`glob`, `count=true` for files only) |
| Every use of this symbol in code, without comments and strings | `find_references` |
| Show me this function or class | `find_symbol` with `include_body=true` |
| Its body, callers, callees and class in one call | `symbol_context` |
| What is in this file? | `outline`, then Read only the lines you need |
| How does A reach B? | `call_path` |
| Which classes derive from it, what overrides it? | `find_implementations` |
| Rename it, replace it, delete it if unused | `rename_symbol`, `replace_symbol_body`, `safe_delete_symbol` |

## Rules

1. `path` is exactly one configured index root. Narrow with `glob`, `relative_path` or the query, never by passing a
   subfolder: that builds a second index.
2. After a hit, Read only the returned range (`offset`/`limit`). Do not read a whole file to look for something.
3. The first line of a paged answer says whether more results exist. Read the next page with `offset`, same `top_k`.
4. Before you change a name, take the census with `find_uses`. `rename_symbol` is a dry run until `apply=true`: read the
   dry run, because `obj.name` sites of other classes are listed too.
5. "Callers: none linked" is not proof. Calls through pointers, virtual methods and interfaces may be missing from the
   graph; check with `find_references`.
6. Never pass `force=true` or `watch=true` to `index_codebase` or `index_graph`.
7. Write queries in English, also when the conversation is in another language.
8. When you start a subagent, put this policy and the index roots into its prompt; it does not inherit them.

## When a search is refused

The refusal names the reason. Do not look for another command that does the same search. Map it to the table above:
`grep -rn Foo src` is `find_uses(texts=["Foo"], glob="src/*")`, `grep -c` is `count=true`, `find -name '*.cpp'` is
`task_brief` or `find_uses` with a `glob`, and `sed -n 10,40p file` is still allowed (so is Read).

If the VecGrep server is down, say so. The hook lets shell searches through until it answers again.

## Files outside the index

Logs, tables, JSON dumps and reports are not source: Read them or process them with a script.

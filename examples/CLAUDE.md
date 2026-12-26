## Codebase search policy (VecGrep)

This rule binds every session and every subagent.

- Search code with the `mcp__vecgrep__*` tools (load them with ToolSearch `select:` when they are deferred). The Grep tool
  and shell searches (`grep`, `rg`, `findstr`, `Select-String`, `find`, python or node over source) are refused by a hook.
- Start a task with `task_brief`: one call with the task in English, the exact names you know, and one index root.
- Then `symbol_context` for one symbol, or Read with offset/limit on the ranges the tools returned. Never read a whole
  source file to find something in it.
- `find_uses` is the exact count of a text before a change; `find_references` is the per-symbol view.
- `path` is always exactly one index root. Narrow with `glob` or `relative_path`, never with a subfolder as `path`.
- Never call `index_codebase` or `index_graph` with `force=true` or `watch=true`.
- Built-in Explore and Plan agents do not receive this file: repeat this rule and the index roots in every subagent prompt.

Index roots:
- `C:/code/my-app`
- `C:/code/my-api`

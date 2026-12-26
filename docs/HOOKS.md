# Hooks

Three scripts, standard library only, configured by one file.

| Script | Event | Job |
|---|---|---|
| [`vecgrep_search_guard.py`](../hooks/vecgrep_search_guard.py) | `PreToolUse` on `Grep`, `Glob`, `Bash`, `PowerShell` | Refuses content searches and names the MCP tool to use |
| [`vecgrep_root_guard.py`](../hooks/vecgrep_root_guard.py) | `PreToolUse` on `mcp__vecgrep__.*` | Allows only the configured index roots; refuses `force=true` and `watch=true` |
| [`vecgrep_server_ensure.py`](../hooks/vecgrep_server_ensure.py) | `SessionStart` | Starts the shared server when nothing listens on its port |

The search guard also covers the sandbox tools of the `context-mode` plugin, because they run shell and python code too.

## guard.json

The file is `~/.vecgrep/guard.json`, or the one named by `VECGREP_GUARD_CONFIG`.

| Key | Default | Meaning |
|---|---|---|
| `roots` | none | Index roots. Without roots the guards allow everything |
| `aliases` | `{}` | `{"path of a link or junction": "index root"}`, for the search guard |
| `strict` | `true` | `true`: Grep and shell searches are refused everywhere. `false`: only where they touch an index root |
| `port` | `8795` | Port of the shared server. While it does not answer, searches are allowed. `0`: do not probe (stdio setup) |
| `max_indexed_bytes` | `524288` | Larger files are treated as not indexed. Keep it equal to `VECGREP_MAX_FILE_BYTES` |
| `trusted_scripts` | `[]` | Scripts or folders of scripts that are never inspected |
| `code_suffixes`, `script_suffixes` | see the script | What counts as source |
| `extra_message` | empty | A sentence added to every refusal, for example whom to tell when the server is down |
| `server_command` | empty | What `vecgrep_server_ensure.py` starts |
| `server_wait_seconds` | `60` | How long it waits for the port |

## How the search guard decides

1. The command is split into statements and pipeline stages, outside quotes. `$(...)`, backticks, `bash -c`,
   `powershell -Command` and `cmd /c` are looked into.
2. Wrappers such as `env`, `time`, `sudo` and `VAR=x` are removed, so `env X=1 grep` is `grep`.
3. A grep that filters the output of a program passes. A grep fed by something that prints files (`cat`, `git show`,
   `git diff`, a listing) does not.
4. Python, from `-c`, a heredoc or a script file, is parsed with `ast`. The guard collects what is opened, listed, searched and
   written, follows the local modules it imports, and refuses code that reads indexed source *and* searches it. Code that
   writes the file it read is an edit and passes.
5. node, perl, ruby and php code is checked by pattern: it must read a file, search text and name an indexed source file.

A refusal is a normal `permissionDecision: "deny"` with a reason, so the agent reads why and which tool to call.

## Failing open

Missing or broken configuration, no roots, a dead server, an exception in the guard: the call is allowed and the reason goes to
stderr. The root guard is stricter in one case: when its input is not JSON it refuses, because it cannot see the path.

## Known gaps

- It is a guard rail, not a sandbox. A compiled program, an unusual language or an obfuscated script gets through.
- Editor and IDE searches outside Claude Code are not covered.
- Built-in Explore and Plan agents go through the hooks, but they do not read `CLAUDE.md`. Put the policy into their prompt, or
  they learn it from refusals.
- Hooks are read at session start. Start a new session after changing `settings.json`; `guard.json` is read on every call.

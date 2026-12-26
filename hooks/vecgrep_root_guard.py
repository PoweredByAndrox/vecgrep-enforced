"""Claude Code PreToolUse hook for the VecGrep MCP tools: only the configured index roots are indexed and searched.

A VecGrep call whose path is any other folder makes the server build a separate index of that folder. Such an index
ignores the root's .vecgrepignore (its patterns are relative to the root), and every folder an agent tries leaves an index
store of its own under ~/.vecgrep.

Rules:
- path, when given, is one index root, or a file under one;
- index_codebase and index_graph run with force=false and watch=false only: a full rebuild is the owner's decision, and the
  shared server already follows its roots live.

The roots come from guard.json (VECGREP_GUARD_CONFIG, else ~/.vecgrep/guard.json); without roots the hook allows
everything. Exit 2 with the reason on stderr refuses the call; exit 0 lets it run. Standard library only.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def config_path() -> Path:
    named = os.environ.get("VECGREP_GUARD_CONFIG", "")
    return Path(named) if named else Path.home() / ".vecgrep" / "guard.json"


def norm(path: str) -> str:
    """Real path in one spelling, no trailing separator (a link or junction resolves to its target)."""
    real = os.path.realpath(os.path.expanduser(path.strip().strip('"')))
    return os.path.normcase(real).rstrip("\\/")


def check(tool: str, args: dict, roots: list[str]) -> str | None:
    """Reason to refuse, or None."""
    if tool.split("__")[-1] in ("index_codebase", "index_graph"):
        if args.get("force") is True:
            return "force=true rebuilds a whole index; only force=false (incremental) is allowed"
        if args.get("watch") is True:
            return "watch=true starts a second watcher; the server already follows the index roots live"
    path = args.get("path")
    if not isinstance(path, str) or not path.strip():
        return None
    p, known = norm(path), [norm(r) for r in roots]
    if p in known or (os.path.isfile(p) and any(p.startswith(r + os.sep) for r in known)):
        return None
    return (f"path {path} is not an index root; a VecGrep call on any other folder builds a separate index that ignores "
            f"the root's .vecgrepignore. Pass exactly one root and narrow with the query or glob: {'; '.join(roots)}")


def main() -> int:
    try:
        event = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))  # a PowerShell pipe adds a BOM
    except ValueError:
        print("Refused (vecgrep_root_guard): the hook input is not JSON, so the path cannot be checked", file=sys.stderr)
        return 2
    try:
        roots = [str(r) for r in json.loads(config_path().read_text(encoding="utf-8-sig")).get("roots") or []]
    except (OSError, ValueError, AttributeError) as exc:
        print(f"vecgrep_root_guard: no usable configuration at {config_path()} ({exc}); allowed", file=sys.stderr)
        return 0
    reason = check(str(event.get("tool_name", "")), event.get("tool_input") or {}, roots) if roots else None
    if reason:
        print(f"Refused (vecgrep_root_guard): {reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

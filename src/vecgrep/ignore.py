"""Git ignore rules with git's own semantics (fork addition).

The upstream matcher dropped every '!' pattern and matched each pattern against every path component, so a rule such as
'x64/' followed by '!/src/x64/' hid the whole src/x64 folder from the index, and an anchored '/bin' hid every folder named bin. This matcher follows gitignore(5):

- the root .gitignore, then the .gitignore of each folder on the way down, later rules win; the root .vecgrepignore
  (local index exclusions, for example vendor trees) is applied last and always wins;
- a file git tracks stays indexed although a .gitignore rule matches it (git ls-files -ci), unless .vecgrepignore hides it;
- '!' re-includes, a trailing '/' matches folders only, a pattern with a '/' before its end is anchored to the folder of
  its .gitignore, otherwise it matches at any depth;
- '*' and '?' do not cross '/', '**' does, '[...]' is a character class;
- a path whose parent folder is ignored stays ignored (git cannot re-include a file inside an excluded folder);
- matching ignores case on Windows, as git does with core.ignorecase.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

_FLAGS = re.IGNORECASE if os.name == "nt" else 0


def _translate(body: str) -> str:
    """Regex for one gitignore pattern body (no '!', no trailing '/', no leading '/')."""
    out: list[str] = []
    i, n = 0, len(body)
    while i < n:
        c = body[i]
        if c == "*":
            if body.startswith("**", i):
                at_start = i == 0 or body[i - 1] == "/"
                j = i + 2
                if at_start and j < n and body[j] == "/":
                    out.append("(?:.*/)?")  # '**/' : any number of folders, including none
                    i = j + 1
                    continue
                if at_start and j == n:
                    out.append(".*")  # trailing '/**' : everything inside
                    i = j
                    continue
                out.append("[^/]*")  # '**' elsewhere acts as '*'
                i = j
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            j = i + 1
            if j < n and body[j] in "!^":
                j += 1
            if j < n and body[j] == "]":
                j += 1
            while j < n and body[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(c))
            else:
                inner = body[i + 1 : j]
                if inner[:1] in "!^":
                    inner = "^" + inner[1:]
                out.append("[" + inner.replace("\\", "\\\\") + "]")
                i = j
        elif c == "\\" and i + 1 < n:
            i += 1
            out.append(re.escape(body[i]))
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


class _Rule:
    __slots__ = ("regex", "negate", "dir_only")

    def __init__(self, regex: re.Pattern[str], negate: bool, dir_only: bool):
        self.regex = regex
        self.negate = negate
        self.dir_only = dir_only


def _parse(text: str) -> list[_Rule]:
    rules: list[_Rule] = []
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        # trailing spaces are dropped unless escaped
        while line.endswith(" ") and not line.endswith("\\ "):
            line = line[:-1]
        if not line or line.startswith("#"):
            continue
        negate = False
        if line.startswith("!"):
            negate, line = True, line[1:]
        elif line.startswith("\\!") or line.startswith("\\#"):
            line = line[1:]
        dir_only = line.endswith("/")
        line = line.rstrip("/")
        if not line:
            continue
        anchored = "/" in line
        line = line.lstrip("/")
        if not line:
            continue
        prefix = "" if anchored else "(?:.*/)?"
        rules.append(_Rule(re.compile(prefix + _translate(line) + r"\Z", _FLAGS), negate, dir_only))
    return rules


class GitIgnore:
    """Ignore rules of one index root; nested .gitignore files are read when their folder is first matched."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._files: dict[str, list[_Rule]] = {}
        self._dirs: dict[str, bool] = {}
        self._files[""] = self._read(self.root / ".gitignore")
        self._local = self._read(self.root / ".vecgrepignore")
        self._keep_files: set[str] = set()
        self._keep_dirs: set[str] = set()
        self._load_tracked()

    @staticmethod
    def _read(f: Path) -> list[_Rule]:
        try:
            return _parse(f.read_text(errors="ignore")) if f.is_file() else []
        except OSError:
            return []

    @staticmethod
    def _key(parts: tuple[str, ...]) -> str:
        key = "/".join(parts)
        return key.lower() if _FLAGS else key

    def _local_hit(self, parts: tuple[str, ...], is_dir: bool) -> bool:
        rel = "/".join(parts)
        hit = False
        for rule in self._local:
            if (not rule.dir_only or is_dir) and rule.regex.match(rel):
                hit = not rule.negate
        return hit

    def _load_tracked(self) -> None:
        """Tracked files that a .gitignore rule matches: git indexes them, so the search does too."""
        if not (self.root / ".git").exists():
            return
        try:
            r = subprocess.run(["git", "-C", str(self.root), "ls-files", "-z", "--cached", "--ignored", "--exclude-standard"],
                               capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return
        if r.returncode:
            return
        for raw in r.stdout.split(b"\0"):
            if not raw:
                continue
            parts = tuple(raw.decode("utf-8", "replace").split("/"))
            if any(self._local_hit(parts[:i], i < len(parts)) for i in range(1, len(parts) + 1)):
                continue
            self._keep_files.add(self._key(parts))
            for i in range(1, len(parts)):
                self._keep_dirs.add(self._key(parts[:i]))

    def __len__(self) -> int:
        return sum(len(r) for r in self._files.values()) + len(self._local)

    def _rules_of(self, folder: str) -> list[_Rule]:
        rules = self._files.get(folder)
        if rules is None:
            f = self.root / folder / ".gitignore"
            try:
                rules = _parse(f.read_text(errors="ignore")) if f.is_file() else []
            except OSError:
                rules = []
            self._files[folder] = rules
        return rules

    def _match(self, parts: tuple[str, ...], is_dir: bool) -> bool:
        ignored = False
        for depth in range(len(parts)):  # rules of '', parts[0], ... parts[-2]; deeper files are read later and win
            base = "/".join(parts[:depth])
            rel = "/".join(parts[depth:])
            for rule in self._rules_of(base):
                if rule.dir_only and not is_dir:
                    continue
                if rule.regex.match(rel):
                    ignored = not rule.negate
        return ignored or self._local_hit(parts, is_dir)

    def _dir_ignored(self, parts: tuple[str, ...]) -> bool:
        key = "/".join(parts)
        hit = self._dirs.get(key)
        if hit is None:
            hit = (len(parts) > 1 and self._dir_ignored(parts[:-1])) or self._match(parts, True)
            self._dirs[key] = hit
        return hit

    def ignored(self, rel_path: str, is_dir: bool | None = None) -> bool:
        parts = tuple(p for p in Path(rel_path).parts if p not in ("", "."))
        if not parts:
            return False
        if is_dir is None:
            is_dir = (self.root / rel_path).is_dir()
        if is_dir:
            return self._key(parts) not in self._keep_dirs and self._dir_ignored(parts)
        if self._key(parts) in self._keep_files:
            return False
        if len(parts) > 1 and self._dir_ignored(parts[:-1]):
            return True
        return self._match(parts, False)

    def forget(self, folder_rel: str = "") -> None:
        """Drop cached results after a .gitignore under folder_rel changed ('' drops all nested files)."""
        if folder_rel:
            self._files.pop(folder_rel.replace("\\", "/"), None)
        else:
            self._files = {"": self._files[""]}
        self._dirs.clear()

"""Claude Code PreToolUse hook: code is searched through the VecGrep MCP tools, never through grep and its relatives.

A rule in CLAUDE.md alone does not hold: an agent makes one token VecGrep call and goes back to Grep, and when Grep is
refused it writes the same search as `cat | grep`, `sed -n /x/p`, a python heredoc or `node -e`. This hook refuses the
search itself, whatever program runs it, and names the MCP tool to use instead.

Refused:
- the Grep tool, and Glob with a recursive pattern (**); a one-folder Glob is allowed;
- shell content searches: grep, egrep, fgrep, rg, ag, ack, ugrep, git grep, findstr, Select-String and sls, xargs feeding
  one of them, sed and awk scripts with a /regex/ address over files, awk index(), match() or ~ over source files,
  git log -S and -G. A grep that only filters the output of an earlier program in the pipeline is allowed, unless that
  pipeline reads files (cat, Get-Content, head, a listing, git show, git diff, git log -p);
- PowerShell pattern searches over indexed source (Get-Content with -match, Where-Object and so on);
- recursive file finding (find, fd, ls -R, Get-ChildItem -Recurse, dir /s) in an index root or in a folder that holds one;
- interpreters that search indexed source: python -c, heredocs, here-strings and scripts (read through their syntax tree,
  with the local modules they import), node, perl, ruby, php, and the context-mode sandbox tools;
- the index store opened behind the server's back (lancedb, or the vecgrep package, from interpreter code).

Still allowed: printing a line range (the same as Read), a mechanical edit that writes the file it read, line end counts,
running programs and tests, and all work on files that are not indexed source (logs, tables, JSON, reports).

Configuration: guard.json, named by VECGREP_GUARD_CONFIG, else ~/.vecgrep/guard.json (see examples/guard.example.json).
Without a readable configuration, without roots, while the VecGrep server does not answer, and on any failure of its own
the hook allows the call and says so on stderr: it must never leave a session with neither VecGrep nor grep.

Reads the hook JSON on stdin; prints a deny decision as JSON, or nothing to allow. Standard library only.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shlex
import socket
import sys
from pathlib import Path

# ---------------------------------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------------------------------

DEFAULT_CODE_SUFFIXES = [
    "c", "cc", "cpp", "cxx", "h", "hh", "hpp", "hxx", "inl", "inc", "cs", "lua", "hlsl", "hlsli", "fx", "fxh", "cmake",
    "asm", "java", "kt", "swift", "go", "rs", "rb", "php", "ts", "tsx", "js", "mjs", "cjs", "jsx", "vue", "svelte", "html",
    "css", "scss", "sql",
]
DEFAULT_SCRIPT_SUFFIXES = ["py", "ps1", "psm1", "bat", "cmd", "sh"]


class Config:
    """guard.json as the hook uses it; paths are normalized the way norm() does."""

    def __init__(self, data: dict) -> None:
        self.aliases = {plain(k): plain(v) for k, v in (data.get("aliases") or {}).items()}
        self.roots = [plain(r) for r in data.get("roots") or []]
        self.shown_roots = [str(r) for r in data.get("roots") or []]
        # strict: the Grep tool and shell greps are refused everywhere. Otherwise only where an index root is searched.
        self.strict = bool(data.get("strict", True))
        self.port = int(data.get("port", 8795))  # 0: do not probe a server (stdio setups)
        self.max_indexed_bytes = int(data.get("max_indexed_bytes", 512 * 1024))
        self.trusted = [plain(p) for p in data.get("trusted_scripts") or []]
        self.code = {s.lower().lstrip(".") for s in data.get("code_suffixes") or DEFAULT_CODE_SUFFIXES}
        self.scripts = {s.lower().lstrip(".") for s in data.get("script_suffixes") or DEFAULT_SCRIPT_SUFFIXES}
        self.message = str(data.get("extra_message", ""))
        ends = "|".join(sorted(re.escape(s) for s in self.code))
        self.code_path = re.compile(r"[\w:./\\-]+\.(?:" + ends + r")\b", re.I)
        self.bare_code = re.compile(r"^[\w*?.\[\]-]*\.(?:" + ends + r")$", re.I)


def plain(path: str) -> str:
    """Absolute path in one spelling: forward slashes, no trailing slash, lower case on Windows."""
    p = os.path.normpath(os.path.expanduser(str(path))).replace("\\", "/")
    p = p.rstrip("/") or "/"
    return p.lower() if os.name == "nt" else p


def config_path() -> Path:
    named = os.environ.get("VECGREP_GUARD_CONFIG", "")
    return Path(named) if named else Path.home() / ".vecgrep" / "guard.json"


CFG = Config({})


def load_config() -> None:
    global CFG
    CFG = Config(json.loads(config_path().read_text(encoding="utf-8-sig")))


def how() -> str:
    text = (
        "Search code with the VecGrep MCP tools only: no Grep tool, no grep/rg/findstr/Select-String/find, no sed or awk "
        "pattern search, no python, node or perl over indexed source. Load the tools (ToolSearch "
        "select:mcp__vecgrep__task_brief,mcp__vecgrep__find_uses,mcp__vecgrep__find_references,mcp__vecgrep__outline,"
        "mcp__vecgrep__find_symbol,mcp__vecgrep__symbol_context,mcp__vecgrep__search_code,mcp__vecgrep__hybrid_search) "
        "and pass path = one index root (" + ", ".join(CFG.shown_roots) + "). task_brief starts a task; find_uses gives "
        "every line that holds an exact text (the replacement for grep, with glob and count); find_references every use of "
        "a symbol in code; find_symbol and symbol_context a function or class by name path; outline the symbols of one "
        "file; call_path how one function reaches another; hybrid_search answers where/how/what. Then open the returned "
        "file:line range with Read (offset/limit). Logs, tables and other files outside the index: Read them, or process "
        "them in python."
    )
    return text + (" " + CFG.message if CFG.message else "")


# ---------------------------------------------------------------------------------------------------------------------
# Command vocabulary
# ---------------------------------------------------------------------------------------------------------------------

GREPS = {"grep", "egrep", "fgrep", "rg", "ag", "ack", "ugrep", "findstr", "select-string", "sls"}
FINDERS = {"find", "fd"}
LISTERS = {"get-childitem", "gci", "dir", "ls"}
FILE_READERS = {"cat", "type", "get-content", "gc", "head", "tail", "more", "less", "bat", "nl"} | LISTERS
WRAPPERS = {"command", "env", "time", "nice", "nohup", "exec", "sudo", "rtk", "proxy", "bypass"}
POSIX_SHELLS = {"bash", "sh", "zsh"}
PS_SHELLS = {"powershell", "pwsh"}
# grep and rg options that take a value in the next token
GREP_VALUE_OPTS = {"-e", "-f", "-m", "-A", "-B", "-C", "-d", "-D", "-g", "-t", "--regexp", "--file", "--max-count",
                   "--glob", "--type", "--include", "--exclude", "--context", "--after-context", "--before-context"}
PS_VALUE_OPTS = {"-pattern", "-encoding", "-context", "-include", "-exclude", "-filter", "-depth"}

PYTHONS = re.compile(r"^(python|pythonw|py)(\d+(\.\d+)*)?$")
OTHER_INTERPRETERS = {"node", "perl", "ruby", "php"}
INTERPRETER_WORD = re.compile(r"\b(python[\d.]*|pythonw|py|node|perl|ruby|php)(\.exe)?\b", re.I)
AWK_TEXT_TEST = re.compile(r"\bindex\s*\(|\bmatch\s*\(|~")
NOT_INDEXED = ("/build/", "/.git/", "/node_modules/", "/__pycache__/", "/.venv/", "/venv/", "/dist/", "/target/")
SCRIPT_SIZE_LIMIT = 1 << 20

SEARCH_CALLS = {"search", "match", "fullmatch", "findall", "finditer", "find", "rfind", "index", "rindex", "startswith"}
LIST_CALLS = {"listdir", "scandir", "iterdir", "glob", "iglob"}
LINE_ENDS = {"\n", "\r", "\r\n", b"\n", b"\r", b"\r\n"}
PATH_WRAPPERS = {"Path", "PurePath", "WindowsPath", "PosixPath", "abspath", "normpath", "realpath", "expanduser", "str",
                 "resolve"}

HEREDOC = re.compile(r"(?<!<)<<(-?)\s*(['\"]?)([A-Za-z_][\w.-]*)\2")
HEREDOC_MARK = re.compile(r"__HEREDOC_(\d+)__")
HERE_STRING = re.compile(r"@(['\"])[ \t]*\r?\n(.*?)\r?\n\1@", re.S)
PS_READ = re.compile(r"\b(get-content|gc|cat|type)\b|readalltext|readalllines|readlines", re.I)
PS_SEARCH = re.compile(
    r"-[ci]?(not)?(match|like)\b|\.contains\(|\.indexof\(|\[regex\]|\bwhere-object\b|\bwhere\s*\{|\?\s*\{", re.I)
TEXT_READ = re.compile(r"readFile|createReadStream|\bopen\b|File\.read|IO\.read|file_get_contents|FILE_CONTENT")
TEXT_SEARCH = re.compile(
    r"\.(includes|indexOf|match|matchAll|test|search|exec|scan|find|findall|finditer|count)\(|=~|\bgrep\b"
    r"|\bre\.|\bin\s+\w+")

# ---------------------------------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------------------------------


def norm(path: str, cwd: str) -> str:
    p = path.strip().strip('"').strip("'").replace("\\", "/")
    if os.name == "nt":
        drive = re.match(r"^/([a-zA-Z])/(.*)$", p)  # Git Bash spelling
        if drive:
            p = f"{drive.group(1)}:/{drive.group(2)}"
    p = os.path.expanduser(p)
    if not re.match(r"^[a-zA-Z]:/|^/", p):
        p = os.path.join(cwd, p)
    p = plain(p)
    for alias, target in CFG.aliases.items():
        if p == alias or p.startswith(alias + "/"):
            p = target + p[len(alias):]
    return p


def in_index(p: str) -> bool:
    """True when p is inside an index root, is one, or holds one."""
    return any(p == r or p.startswith(r + "/") or r.startswith(p.rstrip("/") + "/") for r in CFG.roots)


def indexed_file(p: str) -> bool:
    """True when p is a path inside an index root and not a file VecGrep leaves out."""
    if not any(p.startswith(r + "/") for r in CFG.roots) or any(part in p + "/" for part in NOT_INDEXED):
        return False
    try:
        return os.path.getsize(p) <= CFG.max_indexed_bytes
    except OSError:
        return True


def suffix_of(text: str) -> str:
    m = re.search(r"\.([A-Za-z0-9]+)$", text.strip().rstrip("*"))
    return m.group(1).lower() if m else ""


def is_source(p: str) -> bool:
    return suffix_of(p) in CFG.code | CFG.scripts and indexed_file(p)


def path_targets(args: list[str], cwd: str) -> list[str]:
    """The paths a command names, or its working folder when it names none."""
    if os.name == "nt":  # /s and /b are switches there, /c/work is a Git Bash path
        args = [t for t in args if not t.startswith("/") or re.match(r"^/[a-zA-Z]/", t)]
    paths = [t for t in args if not t.startswith("-") and re.search(r"[\\/]|^[a-zA-Z]:|^\.{1,2}$", t)]
    return [norm(t.rstrip("*").rstrip("/\\") or t, cwd) for t in paths] or [norm(cwd, cwd)]


# ---------------------------------------------------------------------------------------------------------------------
# Shell parsing
# ---------------------------------------------------------------------------------------------------------------------


def split_pipelines(cmd: str) -> list[list[str]]:
    """Statements (split on && || ; newline) of pipeline stages (split on |), outside quotes."""
    statements: list[list[str]] = []
    stages: list[str] = []
    buf: list[str] = []
    quote = None
    i = 0
    while i < len(cmd):
        c = cmd[i]
        if quote:
            buf.append(c)
            if c == quote:
                quote = None
            i += 1
            continue
        if c in "'\"":
            quote = c
            buf.append(c)
            i += 1
            continue
        double = cmd[i:i + 2] in ("&&", "||")
        if double or c in ";\n":
            stages.append("".join(buf))
            statements.append(stages)
            stages, buf = [], []
            i += 2 if double else 1
            continue
        if c == "|":
            stages.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(c)
        i += 1
    stages.append("".join(buf))
    statements.append(stages)
    return [[s.strip() for s in st if s.strip()] for st in statements if any(s.strip() for s in st)]


def tokenize(stage: str, posix: bool) -> list[str]:
    try:
        tokens = shlex.split(stage, posix=posix)
    except ValueError:
        tokens = stage.split()
    return tokens if posix else [t.strip('"').strip("'") for t in tokens]


def head_of(token: str) -> str:
    h = token.strip('"').strip("'").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return h[:-4] if h.endswith(".exe") else h


def is_interpreter(head: str) -> bool:
    return bool(PYTHONS.match(head)) or head in OTHER_INTERPRETERS


def unwrap(tokens: list[str]) -> list[str]:
    while tokens and (re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[0]) or head_of(tokens[0]) in WRAPPERS):
        tokens = tokens[1:]
    return tokens


def non_options(tokens: list[str], value_opts: set[str], lower: bool) -> list[str]:
    out: list[str] = []
    skip = False
    for t in tokens:
        if skip:
            skip = False
        elif (t.lower() if lower else t) in value_opts:
            skip = True
        elif not (t.startswith("-") and len(t) > 1):
            out.append(t)
    return out


def grep_file_args(head: str, args: list[str]) -> int:
    """Number of file arguments of a grep-like call (0 means it filters stdin)."""
    if head == "findstr":
        rest = [t for t in args if not t.startswith("/")]
        by_option = any(t.lower().startswith(("/c:", "/g:")) for t in args)
    elif head in ("select-string", "sls"):
        low = [t.lower() for t in args]
        if "-path" in low or "-literalpath" in low:
            return 1
        rest = non_options(args, PS_VALUE_OPTS, True)
        by_option = "-pattern" in low
    else:
        rest = non_options(args, GREP_VALUE_OPTS, False)
        by_option = any(t in ("-e", "-f", "--regexp", "--file") or t.startswith(("--regexp=", "--file=")) for t in args)
    return len(rest) if by_option else max(0, len(rest) - 1)


GIT_VALUE_OPTS = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"}
GIT_CONTENT_SUBCOMMANDS = {"show", "cat-file", "blame", "annotate", "diff", "format-patch", "archive"}
GIT_NAME_ONLY = {"--stat", "--name-only", "--name-status", "--numstat", "--shortstat", "--summary", "--dirstat",
                 "-s", "--no-patch", "--oneline"}


def git_subcommand(args: list[str]) -> tuple[str, list[str]]:
    """The git subcommand after the global options, and its own arguments."""
    i = 0
    while i < len(args):
        if args[i] in GIT_VALUE_OPTS:
            i += 2
        elif args[i].startswith("-"):
            i += 1
        else:
            return args[i].lower(), args[i + 1:]
    return "", []


def git_prints_contents(args: list[str]) -> bool:
    """True when a git call prints file contents (a revision's file, a diff, a patch)."""
    sub, rest = git_subcommand(args)
    if sub in ("show", "diff", "log") and any(t in GIT_NAME_ONLY for t in rest):
        return False
    if sub in GIT_CONTENT_SUBCOMMANDS:
        return True
    return sub == "log" and any(t in ("-p", "-u", "--patch", "--full-diff") or t.startswith("--patch") for t in rest)


# ---------------------------------------------------------------------------------------------------------------------
# Python code, read through its syntax tree
# ---------------------------------------------------------------------------------------------------------------------


class Facts:
    """What a piece of python does, collected from its syntax tree and the local modules it imports."""

    def __init__(self) -> None:
        self.literals: set[str] = set()
        self.assigns: dict[str, ast.expr] = {}
        self.reads: list[ast.expr] = []
        self.writes: list[ast.expr] = []
        self.imports: set[str] = set()
        self.recursive = False
        self.lists = False
        self.searches = False


def call_name(func: ast.expr) -> tuple[str, str]:
    """Called name and the name of its owner, if the owner is a plain name."""
    if isinstance(func, ast.Name):
        return func.id, ""
    if isinstance(func, ast.Attribute):
        return func.attr, func.value.id if isinstance(func.value, ast.Name) else ""
    return "", ""


def open_call(node: ast.Call, owner: str, facts: Facts) -> None:
    """Sort an open() call into reads and writes; p.open(mode) has the file in its owner, os.open is not ours."""
    if owner == "os":
        return
    func = node.func
    method = isinstance(func, ast.Attribute) and owner not in ("io", "codecs", "builtins", "gzip", "bz2", "lzma")
    args = list(node.args)
    target = func.value if method else (args.pop(0) if args else None)
    mode_expr = args[0] if args else next((k.value for k in node.keywords if k.arg == "mode"), None)
    mode = mode_expr.value if isinstance(mode_expr, ast.Constant) and isinstance(mode_expr.value, str) else "r"
    if target is None:
        return
    if any(c in mode for c in "wax+"):
        facts.writes.append(target)
    if "r" in mode or "+" in mode:
        facts.reads.append(target)


def collect(tree: ast.AST, facts: Facts) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str) and len(node.value) < 300 and "\n" not in node.value:
                facts.literals.add(node.value)
                facts.recursive = facts.recursive or "**" in node.value
        elif isinstance(node, ast.Import):
            facts.imports.update(n.name.split(".")[0] for n in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                facts.imports.add(node.module.split(".")[0])
        elif isinstance(node, ast.Assign):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                facts.assigns[node.targets[0].id] = node.value
        elif isinstance(node, ast.Compare):
            for op, right in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)) and not isinstance(right, (ast.Tuple, ast.List, ast.Set, ast.Dict)):
                    facts.searches = True
        elif isinstance(node, ast.Call):
            name, owner = call_name(node.func)
            attribute = isinstance(node.func, ast.Attribute)
            if name == "open":
                open_call(node, owner, facts)
            elif name in ("read_text", "read_bytes") and attribute:
                facts.reads.append(node.func.value)
            elif name in ("write_text", "write_bytes") and attribute:
                facts.writes.append(node.func.value)
            elif (name, owner) in (("getline", "linecache"), ("getlines", "linecache"), ("input", "fileinput")) and node.args:
                facts.reads.append(node.args[0])
            elif name in ("walk", "rglob"):
                facts.recursive = facts.lists = True
            elif name in LIST_CALLS:
                facts.lists = True
            elif name in SEARCH_CALLS or (name == "compile" and owner == "re"):
                facts.searches = True
            elif name == "count":
                # counting line ends is a file property check (CRLF edits), counting anything else is a search
                first = node.args[0] if node.args else None
                if not (isinstance(first, ast.Constant) and first.value in LINE_ENDS):
                    facts.searches = True


def resolve(expr: ast.expr | None, facts: Facts, depth: int = 0) -> str | None:
    """The text a path expression ends with, as far as the code shows it."""
    if expr is None or depth > 8:
        return None
    if isinstance(expr, ast.Constant):
        return expr.value if isinstance(expr.value, str) else None
    if isinstance(expr, ast.Name):
        return resolve(facts.assigns.get(expr.id), facts, depth + 1)
    if isinstance(expr, ast.Attribute):
        return resolve(facts.assigns.get(expr.attr), facts, depth + 1)
    if isinstance(expr, ast.BinOp):
        return resolve(expr.right, facts, depth + 1) or resolve(expr.left, facts, depth + 1)
    if isinstance(expr, ast.JoinedStr):
        parts = [v.value for v in expr.values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
        return parts[-1] if parts else None
    if isinstance(expr, ast.Call):
        name, _ = call_name(expr.func)
        if name == "join" and expr.args:
            return resolve(expr.args[-1], facts, depth + 1)
        if name in PATH_WRAPPERS:
            if expr.args:
                return resolve(expr.args[-1], facts, depth + 1)
            if isinstance(expr.func, ast.Attribute):
                return resolve(expr.func.value, facts, depth + 1)
    return None


def classify(expr: ast.expr, facts: Facts, cwd: str) -> str:
    """code: indexed source. outside: source elsewhere. data: not source. unknown: cannot tell."""
    text = resolve(expr, facts)
    suffix = suffix_of(text) if text else ""
    if not suffix:
        return "unknown"
    if suffix not in CFG.code | CFG.scripts:
        return "data"
    absolute = re.match(r"^[a-zA-Z]:|^/", text) if os.name != "nt" else re.match(r"^[a-zA-Z]:|^/[a-zA-Z]/", text)
    if text.startswith(("/", "\\", ".")) and not absolute and not text.startswith(("./", "../", ".\\", "..\\")):
        return "unknown"  # the tail of a joined path
    return "code" if indexed_file(norm(text, cwd)) else "outside"


def judge(facts: Facts, cwd: str) -> str | None:
    kinds = [classify(e, facts, cwd) for e in facts.reads]
    paths = [norm(s, cwd) for s in facts.literals if re.search(r"[\\/]", s) or re.match(r"^[a-zA-Z]:", s)]
    read_keys = {ast.dump(e) for e in facts.reads} | {resolve(e, facts) for e in facts.reads} - {None}
    if any(ast.dump(e) in read_keys or resolve(e, facts) in read_keys for e in facts.writes):
        return None  # a mechanical edit of the file it read
    bare = any(CFG.bare_code.match(s) for s in facts.literals)
    source_named = any(suffix_of(p) in CFG.code and indexed_file(p) for p in paths)
    dir_named = any(not suffix_of(p) and in_index(p) for p in paths)
    other_dir = any(not suffix_of(p) and not in_index(p) and re.match(r"^[a-z]:/|^/", p) for p in paths)
    root_cwd = (indexed_file(cwd) or cwd in CFG.roots) and not other_dir
    if facts.recursive and (bare or source_named) and (dir_named or source_named or root_cwd):
        return "python walks a source tree that VecGrep indexes"
    listed = facts.lists and bare and (dir_named or root_cwd)
    source_read = "code" in kinds or ("unknown" in kinds and (source_named or listed))
    return "python searches source that VecGrep indexes" if source_read and facts.searches else None


def parse_into(code: str, facts: Facts) -> bool:
    try:
        collect(ast.parse(code), facts)
        return True
    except (SyntaxError, ValueError, RecursionError):
        return False


def python_reason(code: str, cwd: str, dirs: list[str], args: tuple[str, ...] = ()) -> str | None:
    facts = Facts()
    if not parse_into(code, facts):
        return None
    if facts.imports & {"lancedb", "vecgrep"}:
        return "interpreter code that opens the VecGrep index store"
    for module in sorted(facts.imports):
        for folder in dirs:
            path = os.path.join(folder, module + ".py")
            if os.path.isfile(path) and os.path.getsize(path) <= SCRIPT_SIZE_LIMIT:
                with open(path, encoding="utf-8", errors="replace") as f:
                    parse_into(f.read(), facts)
                break
    facts.literals.update(args)
    return judge(facts, cwd)


def text_reason(code: str, cwd: str, tool: str) -> str | None:
    """Plain text check for node, perl, ruby, php and the sandbox languages."""
    if TEXT_READ.search(code) and TEXT_SEARCH.search(code):
        if any(indexed_file(norm(p, cwd)) for p in CFG.code_path.findall(code)):
            return f"{tool} searches source that VecGrep indexes"
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------------------------------


def python_stage(args: list[str], posix: bool, cwd: str) -> str | None:
    i = 0
    while i < len(args):
        t = args[i]
        if t in ("-X", "-W"):
            i += 2
        elif t == "-":
            return None
        elif t.startswith("-") and not t.startswith("--"):
            if t.endswith("c") and i + 1 < len(args):
                return python_reason(args[i + 1], cwd, [cwd])
            if "m" in t:
                return None
            i += 1
        elif t.startswith("--"):
            i += 1
        else:
            break
    if i >= len(args):
        return None
    rest = args[i + 1:]
    if "--" in rest:  # a runner: script.py ... -- command
        reason = check_stage(rest[rest.index("--") + 1:], 0, [], posix, cwd)
        if reason:
            return reason
    script = norm(args[i], cwd)
    if any(script == t or script.startswith(t + "/") for t in CFG.trusted):
        return None
    if not os.path.isfile(script) or os.path.getsize(script) > SCRIPT_SIZE_LIMIT:
        return None
    with open(script, encoding="utf-8", errors="replace") as f:
        text = f.read()
    return python_reason(text, cwd, [os.path.dirname(script), cwd], tuple(rest))


def other_interpreter_stage(head: str, args: list[str], cwd: str) -> str | None:
    code = ""
    for i, t in enumerate(args[:-1]):
        if re.match(r"^-[a-zA-Z]*[eEr]$", t):
            code = args[i + 1]
    files = [t for t in args if suffix_of(t) in CFG.code and indexed_file(norm(t, cwd))]
    if head == "perl" and files and any(re.match(r"^-[a-zA-Z]*[np]", t) for t in args):
        return "perl -n over indexed source is a content search"
    return text_reason(code + " " + " ".join(files), cwd, head)


def sed_stage(args: list[str], previous: list[str]) -> str | None:
    scripts = [args[i + 1] for i, t in enumerate(args[:-1]) if t in ("-e", "--expression")]
    rest = non_options(args, {"-e", "--expression", "-f", "--file"}, False)
    if not scripts and rest:
        scripts, rest = [rest[0]], rest[1:]
    if any(re.search(r"(^|[;{,\n])\s*/", s) for s in scripts) and (rest or any(h in FILE_READERS for h in previous)):
        return "sed with a /regex/ address is a content search"
    return None


def awk_stage(args: list[str], previous: list[str], cwd: str) -> str | None:
    rest = non_options(args, {"-F", "-v", "-f"}, False)
    if not rest:
        return None
    script, files = rest[0], rest[1:]
    piped = any(h in FILE_READERS for h in previous)
    if re.search(r"(^|[;{\s!&|(])/[^/\n]+/", script) and (files or piped):
        return "awk with a /regex/ pattern is a content search"
    if AWK_TEXT_TEST.search(script) and (piped or any(is_source(norm(f, cwd)) for f in files)):
        return "awk index(), match() or ~ over source is a content search"
    return None


def check_stage(tokens: list[str], index: int, previous: list[str], posix: bool, cwd: str) -> str | None:
    tokens = unwrap(tokens)
    if not tokens:
        return None
    head, args = head_of(tokens[0]), tokens[1:]
    if head in POSIX_SHELLS | PS_SHELLS | {"cmd"}:
        for i, t in enumerate(args):
            if t.lower() in ("-c", "-command", "/c", "/k") and i + 1 < len(args):
                return check_command(" ".join(args[i + 1:]), head in POSIX_SHELLS, cwd)
        return None
    if PYTHONS.match(head):
        return python_stage(args, posix, cwd)
    if head in OTHER_INTERPRETERS:
        return other_interpreter_stage(head, args, cwd)
    searches_index = CFG.strict or any(in_index(p) for p in path_targets(args, cwd))
    if head == "xargs":
        rest = unwrap([t for t in args if not t.startswith("-")])
        if rest and head_of(rest[0]) in GREPS | FINDERS and searches_index:
            return f"xargs {head_of(rest[0])} searches file contents"
        return None
    if head == "git":
        sub, rest = git_subcommand(args)
        if sub == "grep" and searches_index:
            return "git grep is a content search"
        if sub == "log" and searches_index and any(re.match(r"^-[SG]", t) or t.startswith("--pickaxe") for t in rest):
            return "git log -S or -G searches history contents"
        return None
    if head in GREPS:
        if index > 0 and grep_file_args(head, args) == 0 and not any(h in FILE_READERS for h in previous):
            return None  # filters the output of an earlier command
        return f"{head} is a content search" if searches_index else None
    if head in ("sed", "gsed"):
        return sed_stage(args, previous) if searches_index else None
    if head in ("awk", "gawk", "mawk"):
        return awk_stage(args, previous, cwd) if searches_index else None
    if head in LISTERS:
        if head == "ls" and posix:
            recursive = any(t == "--recursive" or (re.match(r"^-[A-Za-z]+$", t) and "R" in t) for t in args)
        else:
            recursive = any(t.lower() in ("-r", "-recurse", "-rec", "/s") for t in args)
        if not recursive:
            return None
    elif head not in FINDERS:
        return None
    for p in path_targets(args, cwd):
        if in_index(p):
            return f"{head} walks {p}, which is indexed by VecGrep"
    return None


def strip_heredocs(cmd: str, posix: bool) -> tuple[str, list[str]]:
    """Take heredoc and here-string bodies out of a command; a placeholder token stays where each one started."""
    bodies: list[str] = []
    if not posix:
        def take(m: re.Match) -> str:
            bodies.append(m.group(2))
            return f" __HEREDOC_{len(bodies) - 1}__ "
        return HERE_STRING.sub(take, cmd), bodies
    lines = cmd.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        tags: list[tuple[str, bool]] = []

        def mark(m: re.Match) -> str:
            before = line[:m.start()]
            if before.count('"') % 2 or before.count("'") % 2:
                return m.group(0)  # a shift inside a quoted string, not a heredoc
            tags.append((m.group(3), m.group(1) == "-"))
            return f" __HEREDOC_{len(bodies) + len(tags) - 1}__ "

        out.append(HEREDOC.sub(mark, line))
        for tag, dash in tags:
            body: list[str] = []
            while i < len(lines):
                current = lines[i]
                i += 1
                if (current.strip() if dash else current.rstrip("\r")) == tag:
                    break
                body.append(current)
            bodies.append("\n".join(body))
    return "\n".join(out), bodies


def body_reason(body: str, cwd: str, command: str) -> str | None:
    reason = python_reason(body, cwd, [cwd])
    if reason:
        return reason
    if re.search(r"\b(node|perl|ruby|php)\b", command, re.I):
        return text_reason(body, cwd, "script")
    return None


def powershell_search(cmd: str, cwd: str) -> str | None:
    if PS_READ.search(cmd) and PS_SEARCH.search(cmd):
        if any(indexed_file(norm(p, cwd)) for p in CFG.code_path.findall(cmd)):
            return "a PowerShell pattern search over indexed source is a content search"
    return None


def check_command(cmd: str, posix: bool, cwd: str) -> str | None:
    cmd, bodies = strip_heredocs(cmd, posix)
    done: set[int] = set()
    for inner in re.findall(r"\$\(([^()]*)\)", cmd) + re.findall(r"`([^`]*)`", cmd if posix else ""):
        reason = check_command(inner, posix, cwd)
        if reason:
            return reason
    for statement in split_pipelines(cmd):
        heads: list[str] = []
        fed_source = False
        for index, stage in enumerate(statement):
            tokens = tokenize(stage, posix)
            if len(tokens) > 1 and head_of(tokens[0]) in ({"cd"} if posix else {"cd", "set-location", "sl", "pushd"}):
                cwd = norm(tokens[1] if posix else tokens[-1], cwd)
            reason = check_stage(tokens, index, heads, posix, cwd)
            if reason:
                return reason
            unwrapped = unwrap(tokens)
            head = head_of(unwrapped[0]) if unwrapped else ""
            if fed_source and is_interpreter(head):
                return "piping indexed source into an interpreter is a content search"
            if head in FILE_READERS and any(suffix_of(t) in CFG.code and indexed_file(norm(t, cwd)) for t in unwrapped[1:]):
                fed_source = True
            if head == "git" and git_prints_contents(unwrapped[1:]):
                head = "cat"  # a later grep or interpreter in this pipeline reads file contents
                fed_source = in_index(cwd)
            heads.append(head)
        if any(is_interpreter(h) for h in heads):
            for mark in HEREDOC_MARK.findall(" ".join(statement)):
                done.add(int(mark))
                reason = body_reason(bodies[int(mark)], cwd, cmd) if int(mark) < len(bodies) else None
                if reason:
                    return reason
    if not posix:
        reason = powershell_search(cmd, cwd)
        if reason:
            return reason
    if INTERPRETER_WORD.search(cmd):  # a script written by a heredoc and run later in the same command
        for number, body in enumerate(bodies):
            reason = body_reason(body, cwd, cmd) if number not in done else None
            if reason:
                return reason
    return None


def sandbox_reason(name: str, ti: dict, cwd: str) -> str | None:
    """The context-mode plugin's sandbox runs code too, so it is judged like the shell and the interpreters."""
    language = str(ti.get("language", "")).lower()
    code = str(ti.get("code", ""))
    if name == "ctx_batch_execute":
        for item in ti.get("commands") or []:
            reason = check_command(str(item.get("command", "")) if isinstance(item, dict) else str(item), True, cwd)
            if reason:
                return reason
        return None
    path = norm(str(ti.get("path", "")), cwd) if ti.get("path") else ""
    if name == "ctx_index":
        if path and (path in CFG.roots or indexed_file(path)) and suffix_of(path) not in ("md", "txt", "tsv", "json", "log"):
            return "ctx_index over indexed source is a second search index"
        return None
    if name == "ctx_execute_file":
        if suffix_of(path) in CFG.code and indexed_file(path) and TEXT_SEARCH.search(code):
            return "ctx_execute_file searches source that VecGrep indexes"
        return None
    if language in ("shell", "bash", "sh"):
        return check_command(code, True, cwd)
    if language in ("python", "py"):
        return python_reason(code, cwd, [cwd])
    return text_reason(code, cwd, "ctx_execute")


# ---------------------------------------------------------------------------------------------------------------------
# Hook
# ---------------------------------------------------------------------------------------------------------------------


def server_up() -> bool:
    """The shared VecGrep server must answer, or the session would be left with neither VecGrep nor grep."""
    if not CFG.port:
        return True
    try:
        socket.create_connection(("127.0.0.1", CFG.port), timeout=0.3).close()
        return True
    except OSError:
        return False


def decide(event: dict) -> str | None:
    """Reason to refuse a tool call, or None."""
    if not CFG.roots:
        return None
    tool = event.get("tool_name", "")
    ti = event.get("tool_input") or {}
    cwd = norm(event.get("cwd") or os.getcwd(), os.getcwd())
    if tool == "Grep":
        where = norm(str(ti["path"]), cwd) if ti.get("path") else cwd
        return "the Grep tool is refused" if CFG.strict or in_index(where) else None
    if tool == "Glob":
        where = norm(str(ti["path"]), cwd) if ti.get("path") else cwd
        recursive = "**" in str(ti.get("pattern", ""))
        return "a recursive Glob (**) is a file search" if recursive and (CFG.strict or in_index(where)) else None
    if tool == "Bash":
        return check_command(str(ti.get("command", "")), True, cwd)
    if tool == "PowerShell":
        return check_command(str(ti.get("command", "")), False, cwd)
    if tool.startswith("mcp__") and "context-mode" in tool:
        return sandbox_reason(tool.rsplit("__", 1)[-1], ti, cwd)
    return None


def main() -> int:
    try:
        event = json.loads(sys.stdin.buffer.read().decode("utf-8-sig") or "{}")
        try:
            load_config()
        except (OSError, ValueError) as exc:
            print(f"vecgrep_search_guard: no usable configuration at {config_path()} ({exc}); everything is allowed",
                  file=sys.stderr)
            return 0
        reason = decide(event)
        if not reason:
            return 0
        if not server_up():
            print(f"vecgrep_search_guard: VecGrep server 127.0.0.1:{CFG.port} does not answer; allowed: {reason}",
                  file=sys.stderr)
            return 0
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": f"Refused: {reason}. {how()}",
        }}))
    except Exception as exc:  # noqa: BLE001 - see the docstring
        print(f"vecgrep_search_guard: {exc!r}; allowed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Helpers of the task_brief tool: one call that tells an agent what matters for its task and where.

Fork addition: agents read whole files and ran many search calls to find
the few functions a task needs. task_brief (server.py) gathers the ranked search hits, an exact census of the code
names in the task, the symbols around each hit and their graph neighbours, and this module turns them into a short,
budgeted text. Pure functions: no vecgrep import, no index access, so the tests load this file by path.
"""

from __future__ import annotations

import dataclasses
import re

_TOKEN = re.compile(r"[A-Za-z_~][A-Za-z0-9_]*(?:(?:::|->|\.|/)[A-Za-z_~][A-Za-z0-9_]*)*")
_FILE_EXTENSIONS = {
    "c", "cc", "cpp", "cxx", "h", "hh", "hpp", "hxx", "inl", "cs", "py", "ts", "tsx", "js", "jsx", "vue", "rs", "go",
    "java", "kt", "php", "lua", "hlsl", "glsl", "json", "md", "sc", "sch", "txt", "xml", "ini", "toml", "yaml", "yml",
    "sql", "ps1", "bat", "cmd", "sh", "vcxproj", "props", "def", "inc",
}
_MINOR_KINDS = {"field", "enumerator", "variable", "parameter"}
_SKIP_KINDS = {"namespace"}
_WHOLE_SYMBOL_LINES = 80
_LONG_SYMBOL_READ = 60
_WORD = re.compile(r"[A-Za-z].*[A-Za-z]")
_COMMENT_PREFIXES = ("/**", "///", "//!", "//", "/*", "*/", "*", "--")
_HASH_COMMENT_LANGUAGES = {"python", "ruby"}
_DOC_CHARS = 120
_CALLERS_SHOWN = 3
_CALLEES_SHOWN = 5
_READ_RANGES_SHOWN = 12


@dataclasses.dataclass
class Hit:
    """One ranked search chunk: file relative to the root, 1-based inclusive lines, score."""

    rel: str
    start: int
    end: int
    score: float


@dataclasses.dataclass
class Entry:
    """One line range of a file in the brief: a symbol, or a text range of a file without a grammar."""

    start: int
    end: int
    kind: str
    label: str
    doc: str = ""
    callers: list[str] = dataclasses.field(default_factory=list)
    callees: list[str] = dataclasses.field(default_factory=list)
    read: tuple[int, int] | None = None


@dataclasses.dataclass
class FileBrief:
    rel: str
    language: str
    n_lines: int
    score: float
    entries: list[Entry]


@dataclasses.dataclass
class TermCount:
    """find_uses census of one name of the task: matching lines, files, the first places."""

    term: str
    lines: int
    files: int
    first: list[str]
    paths: list[str] = dataclasses.field(default_factory=list)  # for a file name: the indexed files of that name


def _is_code_name(token: str) -> bool:
    if "::" in token or "->" in token:
        return True
    if "/" in token:
        parts = token.split("/")
        return len(parts) >= 3 or any(_is_code_name(p) for p in parts)
    if "." in token:
        parts = token.split(".")
        if parts[-1].lower() in _FILE_EXTENSIONS:
            return True
        return all(len(p) >= 2 for p in parts)
    core = token.strip("_")
    if "_" in core:
        return True
    if token.isupper():
        return False
    return any(c.isupper() for c in token[1:])


def code_terms(task: str, limit: int = 8) -> list[str]:
    """The code-like names of a task text, in order, without repeats: A::B, CamelCase, snake_case, dotted keys,
    file names and paths. Plain words and all-capital words without an underscore (HUD, API) are left out."""
    out: list[str] = []
    for m in _TOKEN.finditer(task or ""):
        token = m.group(0)
        if token not in out and _is_code_name(token):
            out.append(token)
            if len(out) >= limit:
                break
    return out


def is_file_term(term: str) -> bool:
    """A file name or a path that ends in a file name (Router.cpp, net/Router.cpp): its census is the files of that
    name, not the lines that mention it."""
    if "::" in term or "->" in term or "." not in term:
        return False
    return term.rsplit(".", 1)[1].lower() in _FILE_EXTENSIONS


def files_named(term: str, rels: list[str]) -> list[str]:
    """The files, relative to the root, whose path ends with the parts of a file term, case ignored; sorted."""
    want = [p for p in term.lower().replace("\\", "/").split("/") if p]
    out = []
    for rel in rels:
        parts = rel.lower().replace("\\", "/").split("/")
        if parts[-len(want):] == want:
            out.append(rel)
    return sorted(out)


def merge_ranges(ranges: list[tuple[int, int]], gap: int = 2) -> list[tuple[int, int]]:
    """Sorted line ranges with overlaps and gaps of at most gap lines joined."""
    merged: list[list[int]] = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1] + gap + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _merge_scored(ranges: list[tuple[int, int, float]], gap: int = 2) -> list[tuple[int, int, float]]:
    """merge_ranges for scored ranges: a joined range keeps the best score."""
    merged: list[list] = []
    for a, b, s in sorted(ranges):
        if merged and a <= merged[-1][1] + gap + 1:
            merged[-1][1] = max(merged[-1][1], b)
            merged[-1][2] = max(merged[-1][2], s)
        else:
            merged.append([a, b, s])
    return [(a, b, s) for a, b, s in merged]


def rank_files(hits: list[Hit], boost: dict[str, float] | None = None
               ) -> list[tuple[str, float, list[tuple[int, int, float]]]]:
    """One row per file: (file, score, merged hit ranges with their best score), best first. The score is the best
    hit, plus 0.1 for every other hit up to 0.3, plus the file's boost (files that hold a name of the task)."""
    by_file: dict[str, list[Hit]] = {}
    for h in hits:
        by_file.setdefault(h.rel, []).append(h)
    rows = []
    for rel, file_hits in by_file.items():
        best = max(h.score for h in file_hits)
        score = best + min(0.3, 0.1 * (len(file_hits) - 1)) + (boost or {}).get(rel, 0.0)
        rows.append((rel, score, _merge_scored([(h.start, h.end, h.score) for h in file_hits])))
    rows.sort(key=lambda r: (-r[1], r[0]))
    return rows


def _overlap(s, a: int, b: int) -> int:
    return min(s.end_line, b) - max(s.start_line, a) + 1


def _overlapping(flat: list, a: int, b: int) -> list:
    return [s for s in flat if s.kind not in _SKIP_KINDS and s.start_line <= b and s.end_line >= a]


def free_ranges(flat: list, ranges: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    """The hit ranges that no symbol (a namespace aside) overlaps: text between functions, or a file without symbols."""
    return [r for r in ranges if not _overlapping(flat, r[0], r[1])]


def pick_symbols(flat: list, ranges: list[tuple[int, int, float]], cap: int = 6
                 ) -> list[tuple[object, tuple[int, int]]]:
    """The innermost symbols that overlap the scored hit ranges, each with the lines to read, in file order.

    flat holds objects with name_path, kind, start_line and end_line. A namespace is never picked; a field, enumerator
    or variable only when no function or type is innermost there. With more than cap symbols the ones with the best
    hit score stay (then the most hit lines). A symbol up to 80 lines is read whole; a longer one only around its best
    hit range, at most 60 lines."""
    picked: dict[int, list] = {}
    for a, b, score in ranges:
        over = _overlapping(flat, a, b)
        innermost = [s for s in over if not any(
            o is not s and s.start_line <= o.start_line and o.end_line <= s.end_line
            and (o.start_line, o.end_line) != (s.start_line, s.end_line) for o in over)]
        major = [s for s in innermost if s.kind not in _MINOR_KINDS]
        for s in major or innermost:
            lo, hi, lines = max(s.start_line, a), min(s.end_line, b), _overlap(s, a, b)
            held = picked.get(id(s))
            if held is None:
                picked[id(s)] = [s, score, lines, (lo, hi), (score, lines)]
            else:
                held[1] = max(held[1], score)
                held[2] += lines
                if (score, lines) > held[4]:
                    held[3], held[4] = (lo, hi), (score, lines)
    rows = sorted(picked.values(), key=lambda r: (-r[1], -r[2], r[0].start_line))[:cap]
    rows.sort(key=lambda r: r[0].start_line)
    out = []
    for s, _, _, (lo, hi), _ in rows:
        if s.end_line - s.start_line + 1 <= _WHOLE_SYMBOL_LINES:
            out.append((s, (s.start_line, s.end_line)))
        else:
            out.append((s, (lo, min(hi, lo + _LONG_SYMBOL_READ - 1))))
    return out


def _strip_comment(text: str) -> str:
    for prefix in _COMMENT_PREFIXES + ("#",):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    if text.endswith("*/"):
        text = text[:-2]
    return text.strip()


def doc_line(lines: list[str], sym_start: int, language: str = "") -> str:
    """The first text line of the comment block right above a symbol (1-based start line), else for Python the first
    line of its docstring; at most 120 characters. A C or C++ # line is a preprocessor line, not a comment."""
    hash_comments = language in _HASH_COMMENT_LANGUAGES
    block: list[str] = []
    i = sym_start - 2
    while 0 <= i < len(lines):
        s = lines[i].strip()
        if s.startswith(_COMMENT_PREFIXES) or (hash_comments and s.startswith("#")):
            block.insert(0, s)
            i -= 1
        else:
            break
    for s in block:
        text = _strip_comment(s)
        if _WORD.search(text):
            return text[:_DOC_CHARS]
    if language == "python":
        for k in range(max(0, sym_start - 1), min(len(lines), sym_start + 20)):
            head = lines[k].strip()
            if head.startswith(("def ", "async def ", "class ")) and head.endswith(":"):
                for body in lines[k + 1:k + 3]:
                    text = body.strip()
                    for quote in ('"""', "'''"):
                        if text.startswith(quote):
                            text = text[3:].replace(quote, "").strip()
                            if text:
                                return text[:_DOC_CHARS]
                    if text:
                        break
                break
    return ""


def heading_for(lines: list[str], line: int) -> str:
    """The nearest Markdown heading at or above a 1-based line, or an empty text."""
    for i in range(min(line, len(lines)) - 1, -1, -1):
        if lines[i].lstrip().startswith("#"):
            return lines[i].strip()[:_DOC_CHARS]
    return ""


def _entry_lines(e: Entry) -> list[str]:
    head = f"   {e.start}-{e.end} {e.kind}: {e.label}"
    if e.doc:
        head += f"  // {e.doc}"
    out = [head]
    parts = []
    # Several graph nodes can carry one name (a declaration and its definition, overloads): each name once.
    callers, callees = list(dict.fromkeys(e.callers)), list(dict.fromkeys(e.callees))
    if callers:
        more = len(callers) - _CALLERS_SHOWN
        parts.append("callers: " + ", ".join(callers[:_CALLERS_SHOWN]) + (f" (+{more} more)" if more > 0 else ""))
    if callees:
        more = len(callees) - _CALLEES_SHOWN
        parts.append("callees: " + ", ".join(callees[:_CALLEES_SHOWN]) + (f" (+{more} more)" if more > 0 else ""))
    if parts:
        out.append("      " + "; ".join(parts))
    return out


def _read_block(included: list[tuple[str, Entry]]) -> list[str]:
    per_file: dict[str, list[tuple[int, int]]] = {}
    for rel, e in included:
        if e.read is not None:
            per_file.setdefault(rel, []).append(e.read)
    rows = [f"  {rel} offset={a} limit={b - a + 1}" for rel, rs in per_file.items() for a, b in merge_ranges(rs)]
    extra = len(rows) - _READ_RANGES_SHOWN
    rows = rows[:_READ_RANGES_SHOWN] + ([f"  ... {extra} more ranges"] if extra > 0 else [])
    return ["Read next (Read offset/limit):"] + (rows or ["  (nothing to read)"])


def render(task: str, root_label: str, files: list[FileBrief], census: list[TermCount], max_lines: int = 120) -> str:
    """The brief as text, at most max_lines lines: ranked files with their symbols, the census of the task's names and
    the ranges to read. Entries that do not fit are counted in one line, never dropped silently."""
    head = [f"task_brief for: '{task}' in {root_label}: {len(files)} files"]
    if census:
        names = ["Names in the task (find_uses census):"]
        for t in census:
            if t.paths:
                more = len(t.paths) - 3
                names.append(f"  {t.term}: file {', '.join(t.paths[:3])}" + (f" (+{more} more)" if more > 0 else ""))
            elif t.lines == 0:
                names.append(f"  {t.term}: 0 lines in this root")
            else:
                first = f"; first {', '.join(t.first)}" if t.first else ""
                names.append(f"  {t.term}: {t.lines} lines in {t.files} files{first}")
    else:
        names = ["Names in the task: none"]
    footer = ["Next: symbol_context for one symbol, Read only the ranges above; never a whole file."]

    body: list[str] = []
    included: list[tuple[str, Entry]] = []
    cut_entries, cut_files = 0, set()
    full = False
    for n, f in enumerate(files, 1):
        shown_header = False
        for e in f.entries:
            if full:
                cut_entries += 1
                cut_files.add(f.rel)
                continue
            add = ([] if shown_header else [f"{n}. {f.rel} ({f.language or 'text'}, {f.n_lines} lines) "
                                            f"score {f.score:.2f}"]) + _entry_lines(e)
            trial = included + [(f.rel, e)]
            remaining = sum(len(x.entries) for x in files) - len(trial)
            total = len(head) + len(body) + len(add) + len(names) + len(_read_block(trial)) + len(footer)
            if remaining > 0:
                total += 1
            if total > max_lines:
                full = True
                cut_entries += 1
                cut_files.add(f.rel)
                continue
            body += add
            included = trial
            shown_header = True
    cut = [f"... {cut_entries} entries cut in {len(cut_files)} files; raise max_lines or narrow with glob"] \
        if cut_entries else []
    return "\n".join(head + body + cut + names + _read_block(included) + footer)

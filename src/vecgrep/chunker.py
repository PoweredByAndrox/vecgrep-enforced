"""AST-based code chunking using tree-sitter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

try:
    import tree_sitter_languages  # type: ignore  # noqa: F401 (presence check)

    from vecgrep.neon import get_parser

    HAS_TREE_SITTER = True
except ImportError:
    HAS_TREE_SITTER = False

MAX_CHUNK_CHARS = 1800  # ~512 tokens
SLIDING_WINDOW_LINES = 50
SLIDING_WINDOW_OVERLAP = 25

LANGUAGE_MAP = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".rb": "ruby",
    ".swift": "swift",
    ".kt": "kotlin",
    ".cs": "c_sharp",
    # Fork addition.
    ".php": "php",
    # Fork addition: Node test and script files.
    ".mjs": "javascript",
    ".cjs": "javascript",
}

# Node types to extract per language
CHUNK_NODE_TYPES: dict[str, list[str]] = {
    "python": [
        "function_definition",
        "async_function_definition",
        "class_definition",
        "decorated_definition",
    ],
    "javascript": [
        "function_declaration",
        "function_expression",
        "arrow_function",
        "class_declaration",
        "method_definition",
        "export_statement",
    ],
    "typescript": [
        "function_declaration",
        "function_expression",
        "arrow_function",
        "class_declaration",
        "method_definition",
        "interface_declaration",
        "type_alias_declaration",
        "export_statement",
    ],
    "tsx": [
        "function_declaration",
        "function_expression",
        "arrow_function",
        "class_declaration",
        "method_definition",
        "interface_declaration",
        "type_alias_declaration",
        "export_statement",
    ],
    "rust": [
        "function_item",
        "impl_item",
        "struct_item",
        "enum_item",
        "trait_item",
        "mod_item",
    ],
    "go": [
        "function_declaration",
        "method_declaration",
        "type_declaration",
        "interface_type",
    ],
    "java": [
        "method_declaration",
        "class_declaration",
        "interface_declaration",
        "constructor_declaration",
    ],
    "c": [
        "function_definition",
        "struct_specifier",
    ],
    "cpp": [
        "function_definition",
        "class_specifier",
        "struct_specifier",
        "namespace_definition",
    ],
    "ruby": [
        "method",
        "singleton_method",
        "class",
        "module",
    ],
    "swift": [
        "function_declaration",
        "class_declaration",
        "struct_declaration",
        "protocol_declaration",
        "extension_declaration",
    ],
    "kotlin": [
        "function_declaration",
        "class_declaration",
        "object_declaration",
        "interface_declaration",
    ],
    "c_sharp": [
        "method_declaration",
        "class_declaration",
        "interface_declaration",
        "constructor_declaration",
        "property_declaration",
    ],
    # Fork addition: one chunk per PHP function and method. The class node is left
    # out on purpose: a matched node is not descended into, so a class chunk would hide its methods; the class header,
    # properties and constants land in the gap windows. A Blade template has no such node and gets sliding windows.
    "php": [
        "function_definition",
        "method_declaration",
    ],
}


@dataclass
class Chunk:
    content: str
    file_path: str
    start_line: int
    end_line: int
    language: str


def _source_lines(source: str) -> list[str]:
    """Lines as tree-sitter and an editor count them.

    Fork change: only a line feed ends a line (read_text already turned CRLF into
    LF). str.splitlines also breaks at a form feed and other separators, which moved the text of every later chunk away
    from its line numbers.
    """
    lines = source.split("\n")
    if lines and not lines[-1]:
        lines.pop()
    return lines


def _gap_windows(lines: list[str], chunks: list[Chunk], file_path: str, language: str) -> list[Chunk]:
    """Windows over the lines no semantic chunk holds.

    Fork addition: file scope tables, macros, globals, enums, a C++ class in a .h
    parsed as C and whatever tree-sitter could not parse had no chunk, so no search and no census could find them. Every
    line with a letter or digit now lands in a chunk. A window starts at the first such line and runs for
    SLIDING_WINDOW_LINES lines, across chunks if need be, so a file with many small gaps gets a few windows and not one
    per gap; the census drops the lines it sees twice.
    """
    held = bytearray(len(lines) + 2)
    for chunk in chunks:
        for number in range(chunk.start_line, min(chunk.end_line, len(lines)) + 1):
            held[number] = 1
    windows = []
    number = 1
    while number <= len(lines):
        if held[number] or not any(ch.isalnum() for ch in lines[number - 1]):
            number += 1
            continue
        last = min(number + SLIDING_WINDOW_LINES - 1, len(lines))
        windows.append(
            Chunk(
                content="\n".join(lines[number - 1 : last]),
                file_path=file_path,
                start_line=number,
                end_line=last,
                language=language,
            )
        )
        number = last + 1
    return windows


def _split_large_chunk(content: str, file_path: str, start_line: int, language: str) -> list[Chunk]:
    """Split oversized chunks by lines."""
    lines = content.split("\n")
    chunks = []
    i = 0
    while i < len(lines):
        batch = lines[i : i + SLIDING_WINDOW_LINES]
        chunk_content = "\n".join(batch)
        chunks.append(
            Chunk(
                content=chunk_content,
                file_path=file_path,
                start_line=start_line + i,
                end_line=start_line + i + len(batch) - 1,
                language=language,
            )
        )
        i += SLIDING_WINDOW_LINES - SLIDING_WINDOW_OVERLAP
        if i >= len(lines):
            break
    return chunks


def _sliding_window_chunks(source: str, file_path: str, language: str) -> list[Chunk]:
    """Fallback: sliding window over lines for unsupported languages."""
    lines = _source_lines(source)
    chunks = []
    i = 0
    while i < len(lines):
        batch = lines[i : i + SLIDING_WINDOW_LINES]
        content = "\n".join(batch)
        chunks.append(
            Chunk(
                content=content,
                file_path=file_path,
                start_line=i + 1,
                end_line=i + len(batch),
                language=language,
            )
        )
        step = SLIDING_WINDOW_LINES - SLIDING_WINDOW_OVERLAP
        i += step
        if i >= len(lines):
            break
    return chunks


def _ast_chunks(source: str, file_path: str, language: str) -> list[Chunk]:
    """Extract semantic chunks from AST nodes."""
    if not HAS_TREE_SITTER:
        return _sliding_window_chunks(source, file_path, language)
    try:
        parser = get_parser(language)
    except Exception:
        return _sliding_window_chunks(source, file_path, language)

    tree = parser.parse(source.encode())
    target_types = set(CHUNK_NODE_TYPES.get(language, []))
    if not target_types:
        return _sliding_window_chunks(source, file_path, language)

    lines = _source_lines(source)
    chunks: list[Chunk] = []
    seen_ranges: set[tuple[int, int]] = set()

    def visit(node) -> bool:
        """Chunk a matched node; return True when its children must not be visited."""
        if node.type in target_types:
            start_line = node.start_point[0]
            end_line = node.end_point[0]
            span = (start_line, end_line)
            if span not in seen_ranges:
                seen_ranges.add(span)
                content = "\n".join(lines[start_line : end_line + 1])
                if len(content) > MAX_CHUNK_CHARS:
                    sub = _split_large_chunk(content, file_path, start_line + 1, language)
                    chunks.extend(sub)
                else:
                    chunks.append(
                        Chunk(
                            content=content,
                            file_path=file_path,
                            start_line=start_line + 1,
                            end_line=end_line + 1,
                            language=language,
                        )
                    )
                # Don't recurse into matched nodes to avoid duplication
                return True
        return False

    # Fork change: an explicit stack in place of recursion, in the same pre-order,
    # so a deeply nested syntax tree (a large generated table) no longer raises RecursionError.
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if not visit(node):
            stack.extend(reversed(node.children))

    # If no semantic nodes found, fall back to sliding window
    if not chunks:
        return _sliding_window_chunks(source, file_path, language)

    chunks.extend(_gap_windows(lines, chunks, file_path, language))
    return chunks


# Fork addition: PROC/FUNC script source has no grammar; vecgrep.sc_chunk cuts it by
# routine with no overlap, in place of the 50/25 sliding window that embedded every line twice.
SC_SUFFIXES = {".sc", ".sch"}


def _sc_chunks(source: str, file_path: str, language: str) -> list[Chunk]:
    from vecgrep.sc_chunk import sc_ranges

    lines = _source_lines(source)
    return [
        Chunk(
            content="\n".join(lines[start - 1 : end]),
            file_path=file_path,
            start_line=start,
            end_line=end,
            language=language,
        )
        for start, end in sc_ranges(lines, MAX_CHUNK_CHARS, SLIDING_WINDOW_LINES)
    ]


def chunk_file(file_path: str) -> list[Chunk]:
    """Chunk a source file into semantic units."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    language = LANGUAGE_MAP.get(suffix)

    try:
        source = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    if not source.strip():
        return []

    if suffix in SC_SUFFIXES:
        return _sc_chunks(source, file_path, suffix.lstrip("."))

    if language and language in CHUNK_NODE_TYPES:
        return _ast_chunks(source, file_path, language)
    else:
        lang_label = language or path.suffix.lstrip(".") or "text"
        return _sliding_window_chunks(source, file_path, lang_label)

"""Knowledge-graph store: AST-based structural extraction and graph queries."""

from __future__ import annotations

import datetime
import itertools
import json
import logging
import os
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterable

import networkx as nx
from networkx.readwrite import json_graph

try:
    import tree_sitter_languages  # type: ignore  # noqa: F401 (presence check)

    from vecgrep.neon import get_parser

    # Verify the parser is real at import time.
    # Guards against two failure modes:
    # 1. tree-sitter version mismatch (get_parser raises TypeError at runtime)
    # 2. Mock injection by test_chunker_ast.py (root_node.type is not a str)
    _probe = get_parser("python")
    _probe_tree = _probe.parse(b"x = 1")
    _HAS_TREE_SITTER = isinstance(_probe_tree.root_node.type, str)
    del _probe, _probe_tree
except Exception:
    _HAS_TREE_SITTER = False

from vecgrep import codenav

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_GRAPH_FILENAME = "graph.json"

# Fork addition: extractor version 2. C, C++ and PROC/FUNC script files
# are read by vecgrep.codenav: every function and method definition, method declaration, prototype, class, struct,
# union, enum and macro is a node with its name path (engine/core/Player/ProcessInput) and, for an out-of-class
# definition, its qualifier (engine::core::Player); namespaces live in the name paths, not as nodes. The stock extractor
# found no C++ function at all (a function_definition has no name field). Edges: contains, calls, inherits (C++ base
# classes) and defines (an out-of-class or free definition to the declarations of its own class or namespace). A
# graph built by an older extractor is rebuilt by index_graph(force=False) once (GraphStore.outdated).
# Version 3: class head macros (class ENGINE_EXPORT_VTABLE Entity) no longer hide the class
# (codenav.prepare), class nodes carry their base names ("bases"), and a call resolves through the base classes of
# the caller's class before its file; a lone declaration is a call target only when the name has no definition.
# Version 4: a qualified call (Body::ProcessInput()) resolves in the scope it names (an unknown
# scope such as std:: links nowhere), and a file whose parse breaks on #if/#else branches that each open a brace is
# parsed again with only the first branch of every conditional (codenav.parse).
# Version 5: that second parse blanks the conditional lines too (a #ifdef inside an expression).
# Version 6: export macros at a declaration head (ENGINE_CORE_API void f()) are blanked before the parse, and
# a file node carries "parse_errors" (places the parse broke, at most 10) when its parse still has errors.
# Version 7: codenav.prepare and codenav.parse repair what the grammars reject in real C and C++: `};`
# after a function body or namespace, this->A::f() and b.A::g(), block comments inside a multi-line #define,
# parameter attribute macros (__RWUNUSED__), calling conventions (__stdcall, WINAPI), C++20 bit-field initializers,
# MSVC _asm, anonymous enum base types, pointers to members, and function pointer types passed to macros.
# Version 8: `extern "C" {` and its `}` inside #ifdef __cplusplus guards are blanked (they made nearly every
# C header fall back to its first branches and lose the macros of its #else branches), and the text of a #define is
# left as it is (version 7 blanked `#define WINAPI __stdcall` and made blank values take the next line).
# Version 9: `};` at the end of a file (the parse put a missing name before the `;`), pointer parameter packs
# (Ts*... ts), bit-field brace initializers (c : 7 { 0 }), `inline friend`, and a friend function defined in a class
# body is a node (a free function under the class name path).
# Version 10: a file node also carries "parse_error_lines", each place the parse broke as "line: text".
# Version 11: more repairs from the census of those lines: assignments inside parentheses, the Const macro,
# braced default arguments, operator names as macro arguments and calls of operator new/delete, unnamed bit-fields,
# new T*[n] and new const T[n], constexpr friend, pure virtual destructors, member pointer fields, #include lines
# inside code, types as macro arguments, underscore attribute macros, declaration head and calling-convention macros,
# macros joined to string literals, offsetof member paths, __declspec, _inline, dead #if 0 branches; after the parse,
# a macro call standing as a whole statement where the parse broke is blanked, and a file that still has errors is
# parsed again with every branch kept and only the conditional lines blanked; the parse with the fewest errors wins.
# Version 12: a C++ function, prototype or class template starts at its first
# `template <...>` line (deleting it left that line behind), and a decorated Python definition's signature stops at
# its header.
# Version 13: C# goes through codenav and gets calls and inherits edges (_CSharpIndex); before, a C# root held
# no call at all and call_path answered "No call chain" for a direct call. Records and structs own their methods, every
# overload is a node. C# nodes are linked only with each other (a JavaScript call Load() went to a C# method Load).
EXTRACTOR_VERSION = 13
_CODENAV_LANGUAGES = {"c", "cpp", "sc", "c_sharp"}
_SKIP_KINDS = {"namespace"}
_KIND_CLASS = {
    "function": "call", "method": "call", "proc": "call", "func": "call", "macro": "call", "constructor": "call",
    "method_decl": "decl", "prototype": "decl",
    "class": "type", "struct": "type", "union": "type",
}

_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".c": "c",
    # Fork change: headers parse as C++ (the C++ grammar reads C headers too, the
    # C grammar breaks on every class in many engine headers), and the other C++ header suffixes join them.
    ".h": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".inl": "cpp",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    # Fork addition: PROC/FUNC script source, read by vecgrep.codenav without a grammar.
    ".sc": "sc",
    ".sch": "sc",
    ".rb": "ruby",
    ".swift": "swift",
    ".kt": "kotlin",
    ".cs": "c_sharp",
    # Fork addition.
    ".php": "php",
}

# AST node types that represent named declarations, per language
_DECL_NODE_TYPES: dict[str, dict[str, str]] = {
    "python": {
        "function_definition": "function",
        "async_function_definition": "function",
        "class_definition": "class",
        "decorated_definition": "decorated",
    },
    "javascript": {
        "function_declaration": "function",
        "class_declaration": "class",
        "method_definition": "method",
    },
    "typescript": {
        "function_declaration": "function",
        "class_declaration": "class",
        "method_definition": "method",
        "interface_declaration": "interface",
    },
    "tsx": {
        "function_declaration": "function",
        "class_declaration": "class",
        "method_definition": "method",
        "interface_declaration": "interface",
    },
    "rust": {
        "function_item": "function",
        "impl_item": "impl",
        "struct_item": "struct",
        "enum_item": "enum",
        "trait_item": "trait",
    },
    "go": {
        "function_declaration": "function",
        "method_declaration": "method",
        "type_declaration": "type",
    },
    "java": {
        "method_declaration": "method",
        "class_declaration": "class",
        "interface_declaration": "interface",
        "constructor_declaration": "constructor",
    },
    "c": {
        "function_definition": "function",
        "struct_specifier": "struct",
    },
    "cpp": {
        "function_definition": "function",
        "class_specifier": "class",
        "struct_specifier": "struct",
    },
    "ruby": {
        "method": "method",
        "class": "class",
        "module": "module",
    },
    "swift": {
        "function_declaration": "function",
        "class_declaration": "class",
        "struct_declaration": "struct",
        "protocol_declaration": "protocol",
    },
    "kotlin": {
        "function_declaration": "function",
        "class_declaration": "class",
    },
    "c_sharp": {
        "method_declaration": "method",
        "class_declaration": "class",
        "interface_declaration": "interface",
        "constructor_declaration": "constructor",
        # Fork addition: without them their methods had no owner in the name path.
        "record_declaration": "class",
        "struct_declaration": "struct",
        "record_struct_declaration": "struct",
    },
    # Fork addition.
    "php": {
        "function_definition": "function",
        "method_declaration": "method",
        "class_declaration": "class",
        "interface_declaration": "interface",
        "trait_declaration": "trait",
        "enum_declaration": "enum",
    },
}

# Fork addition: PHP call nodes and the field that holds the called name. PHP has
# several call node types and its names are "name" nodes, so it does not fit the one-type table of _collect_call_names.
_PHP_CALL_FIELDS: dict[str, str] = {
    "function_call_expression": "function",
    "member_call_expression": "name",
    "nullsafe_member_call_expression": "name",
    "scoped_call_expression": "name",
}

# ---------------------------------------------------------------------------
# ID helpers
# ---------------------------------------------------------------------------


def _make_id(*parts: str) -> str:
    """Build a stable, lowercase node ID from name parts."""
    combined = "_".join(p.strip("_.") for p in parts if p)
    combined = unicodedata.normalize("NFKC", combined)
    cleaned = re.sub(r"[^\w]+", "_", combined, flags=re.UNICODE)
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned.strip("_").casefold()


def _file_id(rel_path: Path) -> str:
    """Stable file-level node ID: '{parent}_{stem}' relative to project root."""
    parent = rel_path.parent.name
    stem = rel_path.stem
    if parent and parent not in (".", ""):
        return _make_id(parent, stem)
    return _make_id(stem)


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------


def _get_name(node: Any) -> str | None:
    name_node = node.child_by_field_name("name")
    if name_node:
        return name_node.text.decode(errors="ignore")
    for child in node.children:
        if child.type == "identifier":
            return child.text.decode(errors="ignore")
    return None


def _get_bases_python(class_node: Any) -> list[str]:
    bases: list[str] = []
    arg_list = class_node.child_by_field_name("superclasses")
    if arg_list is None:
        return bases
    for child in arg_list.children:
        if child.type == "identifier":
            bases.append(child.text.decode(errors="ignore"))
        elif child.type == "attribute":
            bases.append(child.children[-1].text.decode(errors="ignore"))
    return bases


# Fork change: moved out of _collect_call_names, so calls_note can tell which languages
# have calls in the graph.
_CALL_SPEC: dict[str, tuple[str, str]] = {
    "python": ("call", "function"),
    "javascript": ("call_expression", "function"),
    "typescript": ("call_expression", "function"),
    "tsx": ("call_expression", "function"),
    "go": ("call_expression", "function"),
    "rust": ("call_expression", "function"),
    "java": ("method_invocation", "name"),
    "c": ("call_expression", "function"),
    "cpp": ("call_expression", "function"),
}
# _collect_call_names knows only the member name nodes of Python here: a.f() of these languages is not in the graph.
_PLAIN_CALLS_ONLY = {"javascript", "typescript", "tsx", "go", "rust"}


def calls_note(files: Iterable[str]) -> str:
    """Fork addition: what the graph does not hold of the calls in the languages of
    the given files, in plain words; "" when it holds them. An empty list of callers was taken for a proof."""
    languages = {_LANGUAGE_MAP.get(Path(f).suffix.lower(), "") for f in files} - {""}
    blind = sorted(languages - _CODENAV_LANGUAGES - set(_CALL_SPEC) - {"php"})
    plain = sorted(languages & _PLAIN_CALLS_ONLY)
    out = []
    if blind:
        out.append(f"Blind: calls of {', '.join(blind)} are not in the graph, so it can show no caller, callee or chain "
                   f"there; find_references lists every use of a name.")
    if plain:
        out.append(f"Partly blind: of {', '.join(plain)} only plain calls f() are in the graph, not calls on an object or "
                   f"module (a.f()); find_references lists every use of a name.")
    return "\n".join(out)


NO_PROOF = ("This is no proof that there is none: a call through a pointer, delegate, interface or virtual method, a call "
            "outside every function (a property, a field initializer) and a call whose target is ambiguous are not "
            "linked; find_references lists every use of a name.")


def _collect_call_names(node: Any, language: str) -> list[str]:
    """Walk an AST subtree and collect called function/method names."""
    if language == "php":
        # Fork addition: foo(), $a->foo(), $a?->foo(), A::foo(); a name with a
        # namespace (\App\foo()) gives its last part. An explicit stack, so a deep tree cannot raise RecursionError.
        php_names: list[str] = []
        stack = [node]
        while stack:
            n = stack.pop()
            field = _PHP_CALL_FIELDS.get(n.type)
            if field:
                fn = n.child_by_field_name(field)
                if fn is not None and fn.type == "qualified_name" and fn.children:
                    fn = fn.children[-1]
                if fn is not None and fn.type == "name":
                    php_names.append(fn.text.decode(errors="ignore"))
            stack.extend(reversed(n.children))
        return php_names
    spec = _CALL_SPEC.get(language)
    if spec is None:
        return []
    call_type, fn_field = spec
    names: list[str] = []

    def _walk(n: Any) -> None:
        if n.type == call_type:
            fn = n.child_by_field_name(fn_field)
            if fn is not None:
                if fn.type in ("attribute", "member_expression", "field_expression"):
                    ident = fn.children[-1]
                    if ident.type == "identifier":
                        names.append(ident.text.decode(errors="ignore"))
                elif fn.type == "identifier":
                    names.append(fn.text.decode(errors="ignore"))
        for child in n.children:
            _walk(child)

    _walk(node)
    return names


# ---------------------------------------------------------------------------
# Import extraction (regex — no AST needed)
# ---------------------------------------------------------------------------


def _collect_imports_python(source: str, rel_path: Path, root: Path) -> list[str]:
    imported: list[str] = []
    # Relative: from .sibling import x
    for m in re.finditer(r"^from\s+(\.+)([\w.]*)\s+import", source, re.MULTILINE):
        dots, module_path = len(m.group(1)), m.group(2)
        base = rel_path.parent
        for _ in range(dots - 1):
            base = base.parent
        if module_path:
            imported.append(str(base / module_path.replace(".", "/")))
    # Absolute: import x.y or from x.y import z
    for m in re.finditer(r"^(?:import|from)\s+([\w.]+)", source, re.MULTILINE):
        mod = m.group(1).replace(".", "/")
        for suffix in ("", ".py", "/__init__.py"):
            candidate = root / (mod + suffix)
            if candidate.exists():
                rel = str(candidate.relative_to(root))
                imported.append(rel.removesuffix(".py").removesuffix("/__init__"))
                break
    return list(set(imported))


def _collect_imports_js(source: str) -> list[str]:
    paths: list[str] = []
    for pat in (
        re.compile(r"""(?:import|export)[^'"]*['"](\.[^'"]+)['"]"""),
        re.compile(r"""require\s*\(\s*['"](\.[^'"]+)['"]\s*\)"""),
    ):
        for m in pat.finditer(source):
            paths.append(m.group(1))
    return list(set(paths))


# ---------------------------------------------------------------------------
# Per-file extraction
# ---------------------------------------------------------------------------


def _extract_file(
    file_path: Path,
    root: Path,
    language: str,
) -> tuple[list[dict], list[dict]]:
    """Extract nodes and edges from a single source file via tree-sitter.

    Returns (nodes, edges). If tree-sitter is unavailable or parse fails, only
    a file-level node is emitted (same graceful fallback as the chunker).
    """
    nodes: list[dict] = []
    edges: list[dict] = []

    try:
        source = file_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return nodes, edges

    try:
        rel_path = file_path.relative_to(root)
    except ValueError:
        rel_path = file_path

    file_node_id = _file_id(rel_path)
    rel_str = str(rel_path)
    line_count = source.count("\n") + 1

    nodes.append({
        "id": file_node_id,
        "label": rel_path.name,
        "kind": "file",
        "source_file": rel_str,
        "start_line": 1,
        "end_line": line_count,
    })

    if language in _CODENAV_LANGUAGES:
        return _extract_codenav(source, rel_path, language, line_count)

    if not _HAS_TREE_SITTER:
        return nodes, edges

    decl_types = _DECL_NODE_TYPES.get(language)
    if not decl_types:
        return nodes, edges

    try:
        parser = get_parser(language)
    except Exception:
        _log.debug("graph: get_parser(%s) failed, skipping AST for %s", language, file_path)
        return nodes, edges

    tree = parser.parse(source.encode())

    # Traverse AST, tracking the nearest enclosing declaration node_id
    # so that method nodes get a `contains` edge from their class, not the file.
    # Fork change: each node also carries its name path (Class/method), which
    # find_symbol and the other codenav tools of server.py match on.
    def _collect_decls(node: Any, parent_id: str, parent_path: str = "") -> None:
        kind = decl_types.get(node.type)
        if kind:
            if node.type == "decorated_definition" and language == "python":
                for child in node.children:
                    if child.type in decl_types:
                        inner_kind = decl_types[child.type]
                        name = _get_name(child)
                        if name:
                            node_id = _make_id(parent_id, name)
                            name_path = f"{parent_path}/{name}" if parent_path else name
                            start_line = node.start_point[0] + 1
                            end_line = node.end_point[0] + 1
                            nodes.append({
                                "id": node_id, "label": name, "kind": inner_kind,
                                "source_file": rel_str,
                                "start_line": start_line, "end_line": end_line, "name_path": name_path,
                            })
                            edges.append({
                                "source": parent_id, "target": node_id, "relation": "contains",
                            })
                            if inner_kind == "class":
                                for base in _get_bases_python(child):
                                    edges.append({
                                        "source": node_id, "target": _make_id(base),
                                        "relation": "inherits",
                                        "_unresolved_target_label": base,
                                    })
                            for called in _collect_call_names(child, language):
                                edges.append({
                                    "source": node_id, "target": _make_id(called),
                                    "relation": "calls",
                                    "_unresolved_target_label": called,
                                })
                            for grandchild in node.children:
                                _collect_decls(grandchild, node_id, name_path)
                        break
                return

            name = _get_name(node)
            if name:
                node_id = _make_id(parent_id, name)
                name_path = f"{parent_path}/{name}" if parent_path else name
                start_line = node.start_point[0] + 1
                end_line = node.end_point[0] + 1
                nodes.append({
                    "id": node_id, "label": name, "kind": kind,
                    "source_file": rel_str,
                    "start_line": start_line, "end_line": end_line, "name_path": name_path,
                })
                edges.append({"source": parent_id, "target": node_id, "relation": "contains"})

                if kind == "class" and language == "python":
                    for base in _get_bases_python(node):
                        edges.append({"source": node_id, "target": _make_id(base),
                                      "relation": "inherits", "_unresolved_target_label": base})

                for called in _collect_call_names(node, language):
                    edges.append({"source": node_id, "target": _make_id(called),
                                  "relation": "calls", "_unresolved_target_label": called})

                # Recurse with this node as the new parent (finds nested/methods)
                for child in node.children:
                    _collect_decls(child, node_id, name_path)
                return

        for child in node.children:
            _collect_decls(child, parent_id, parent_path)

    _collect_decls(tree.root_node, file_node_id)

    # Import edges (regex — independent of tree-sitter)
    if language == "python":
        for imp_path in _collect_imports_python(source, rel_path, root):
            edges.append({
                "source": file_node_id,
                "target": _file_id(Path(imp_path)),
                "relation": "imports",
            })
    elif language in ("javascript", "typescript", "tsx"):
        for imp_path in _collect_imports_js(source):
            imp_abs = (file_path.parent / imp_path).resolve()
            for suffix in ("", ".ts", ".tsx", ".js", ".jsx"):
                candidate = Path(str(imp_abs) + suffix) if suffix else imp_abs
                if candidate.is_file():
                    try:
                        edges.append({
                            "source": file_node_id,
                            "target": _file_id(candidate.relative_to(root)),
                            "relation": "imports",
                        })
                    except ValueError:
                        pass
                    break

    return nodes, edges


def _owner(name_path: str) -> str:
    """Last scope of a name path: engine/Player/Run -> Player, engine/Helper -> engine, Tick -> ''."""
    head = name_path.rpartition("/")[0]
    return head.rpartition("/")[2]


def _extract_codenav(source: str, rel_path: Path, language: str, line_count: int) -> tuple[list[dict], list[dict]]:
    """Fork addition: nodes and edges of a C, C++, C# or PROC/FUNC script file from
    vecgrep.codenav (extractor version 2; C# since 13). The file id holds the whole relative path with its suffix, so
    Ped.h and Ped.cpp keep apart (the stock id was folder + stem); a second symbol with the same name path in one file
    (overloads) gets its start line in its id, in C# its number, so the callers of an overload stay linked when an edit
    above it moves its lines (update_files). Edges to other symbols carry a label and _strict (C#: _cs, the call as
    codenav.CsFile describes it, and _file, its using lines), resolved by _resolve_edges."""
    rel_str = str(rel_path)
    file_id = _make_id(rel_path.as_posix())
    nodes: list[dict] = [{"id": file_id, "label": rel_path.name, "kind": "file", "source_file": rel_str,
                          "start_line": 1, "end_line": line_count}]
    edges: list[dict] = []
    lines = source.split("\n")
    tree = None
    cs: codenav.CsFile | None = None
    if language == "sc":
        syms = codenav.sc_symbols(lines)
    else:
        if not _HAS_TREE_SITTER:
            return nodes, edges
        raw = source.encode("utf-8")
        tree = codenav.parse(get_parser(language), raw, language)
        if language == "c_sharp":
            cs = codenav.cs_file(tree, raw, _DECL_NODE_TYPES[language])
            syms = cs.symbols
        else:
            syms = codenav.symbols(tree, raw, language, members=False)
        broken = codenav.error_lines(tree)
        if broken:
            nodes[0]["parse_errors"] = len(broken)  # places the parse broke, at most 10
            # each place as "line: text", so where the grammar fails can be counted without reading the sources
            nodes[0]["parse_error_lines"] = [f"{n}: {lines[n - 1].strip()[:120]}" for n in broken if n <= len(lines)]

    ids: dict[int, str] = {}
    used: set[str] = {file_id}

    def visit(level: list[codenav.Symbol], parent_id: str) -> None:
        for s in level:
            if s.kind in _SKIP_KINDS:
                visit(s.children, parent_id)
                continue
            base = f"{file_id}_{_make_id(s.name_path)}"
            node_id, n = base, 1
            while node_id in used:
                node_id = f"{base}_l{s.start_line}" + (f"_{n}" if n > 1 else "") if cs is None else f"{base}_{n + 1}"
                n += 1
            used.add(node_id)
            ids[id(s)] = node_id
            node = {"id": node_id, "label": s.name, "kind": s.kind, "source_file": rel_str,
                    "start_line": s.start_line, "end_line": s.end_line, "name_path": s.name_path}
            if s.qualifier:
                node["qualifier"] = s.qualifier
            if s.bases:
                node["bases"] = list(s.bases)
            node.update(s.extra)
            nodes.append(node)
            edges.append({"source": parent_id, "target": node_id, "relation": "contains"})
            for base_class in s.bases:
                edge = {"source": node_id, "target": "", "relation": "inherits", "_unresolved_target_label": base_class,
                        "_strict": True}
                if cs is not None:
                    edge.update(_cs=(base_class, "inherits", base_class, 0), _file=cs)
                edges.append(edge)
            if s.kind == "function":
                edges.append({"source": node_id, "target": "", "relation": "defines",
                              "_unresolved_target_label": s.name, "_strict": True})
            visit(s.children, node_id)

    visit(syms, file_id)

    if cs is not None:
        edges += [{"source": ids[id(s)], "target": "", "relation": "calls", "_unresolved_target_label": call[0],
                   "_cs": call, "_file": cs} for s, found in cs.calls for call in found]
        return nodes, edges
    if tree is not None:
        per_def = [(ids[id(s)], found) for s, found in codenav.calls_by_definition(tree, syms) if id(s) in ids]
    else:
        per_def = [(ids[id(s)], [(name, line, "") for name, line in codenav.sc_calls(lines, s.start_line, s.end_line,
                                                                                      None)])
                   for s in syms if s.kind in ("proc", "func", "script") and id(s) in ids]
    for node_id, found in per_def:
        for name, scope in dict.fromkeys((name, scope) for name, _, scope in found):
            edge = {"source": node_id, "target": "", "relation": "calls", "_unresolved_target_label": name,
                    "_strict": True}
            if scope:
                edge["_scope"] = scope
            edges.append(edge)
    return nodes, edges


class _LabelIndex:
    """Fork addition: label lookups for edge resolution, built once per pass, so
    a call to a common name (Update, Init) costs a dict lookup instead of a walk over every node with that label."""

    def __init__(self, G: nx.DiGraph) -> None:
        self.G = G
        self.by_label: dict[str, list[str]] = {}
        self.by_label_file: dict[tuple[str, str], list[str]] = {}
        self.by_class: dict[tuple[str, str], list[str]] = {}
        self.by_owner: dict[tuple[str, str, str], list[str]] = {}
        self.by_file: dict[tuple[str, str, str], list[str]] = {}
        self._one_file: dict[tuple[str, str], bool] = {}
        self.bases: dict[str, list[str]] = {}  # class name -> base names, over every class of that name
        self._chains: dict[str, list[str]] = {}
        for node_id, data in G.nodes(data=True):
            label = data.get("label", "")
            if not label or _is_csharp(data):  # C# symbols are linked by _CSharpIndex, and only from C#
                continue
            source_file = data.get("source_file", "")
            self.by_label.setdefault(label, []).append(node_id)
            self.by_label_file.setdefault((label, source_file), []).append(node_id)
            cls = _KIND_CLASS.get(data.get("kind", ""))
            if cls == "type" and data.get("bases"):
                have = self.bases.setdefault(label, [])
                have.extend(b for b in data["bases"] if b not in have)
            if cls:
                self.by_class.setdefault((label, cls), []).append(node_id)
                self.by_owner.setdefault((label, _owner(data.get("name_path", label)), cls), []).append(node_id)
                self.by_file.setdefault((label, source_file, cls), []).append(node_id)

    def one_file(self, label: str, cls: str) -> bool:
        key = (label, cls)
        if key not in self._one_file:
            self._one_file[key] = len({self.G.nodes[c].get("source_file") for c in self.by_class.get(key, [])}) == 1
        return self._one_file[key]

    def strict(self, label: str, cls: str, owner: str, source_file: str) -> list[str]:
        """Candidates of one kind class: those of the same owner (class or namespace), else those of the same file,
        else all of them when they sit in one file (an overload set), else none (an ambiguous name is not linked)."""
        if (label, cls) not in self.by_class:
            return []
        if owner and (label, owner, cls) in self.by_owner:
            return self.by_owner[(label, owner, cls)]
        if (label, source_file, cls) in self.by_file:
            return self.by_file[(label, source_file, cls)]
        return self.by_class[(label, cls)] if self.one_file(label, cls) else []

    _MAX_CHAIN = 32

    def chain(self, owner: str) -> list[str]:
        """owner, then its base classes breadth first (nearest first), each once."""
        if owner not in self._chains:
            out, seen, i = [owner], {owner}, 0
            while i < len(out) and len(out) < self._MAX_CHAIN:
                for base in self.bases.get(out[i], ()):
                    if base not in seen:
                        seen.add(base)
                        out.append(base)
                i += 1
            self._chains[owner] = out
        return self._chains[owner]

    def call_targets(self, label: str, owner: str, source_file: str, scope: str = "") -> list[str]:
        """A call: the definition or declaration of the caller's own class, else of its nearest base class, else of
        the caller's file, else the definitions when they all sit in one file; a declaration elsewhere counts only
        when the name has no definition anywhere (else a call on another object's method would link to an unrelated
        class that happens to declare the same name). A qualified call (Body::ProcessInput()) looks only in
        the class or namespace it names and that class's bases: an unknown scope (std::min) links nowhere."""
        if scope:
            for name in self.chain(scope):
                for cls in ("call", "decl"):
                    hit = self.by_owner.get((label, name, cls))
                    if hit:
                        return hit
            return []
        if owner:
            for scope in self.chain(owner):
                for cls in ("call", "decl"):
                    hit = self.by_owner.get((label, scope, cls))
                    if hit:
                        return hit
        for cls in ("call", "decl"):
            hit = self.by_file.get((label, source_file, cls))
            if hit:
                return hit
        if (label, "call") in self.by_class:
            return self.by_class[(label, "call")] if self.one_file(label, "call") else []
        return self.by_class.get((label, "decl"), []) if self.one_file(label, "decl") else []

    def resolve(self, edge: dict) -> list[str]:
        label = edge["_unresolved_target_label"]
        src = self.G.nodes[edge["source"]]
        source_file = src.get("source_file", "")
        if not edge.get("_strict"):
            same_file = self.by_label_file.get((label, source_file))
            if same_file:
                return same_file[:1]
            return self.by_label.get(label, [])[:1]
        owner = _owner(src.get("name_path", src.get("label", "")))
        relation = edge["relation"]
        if relation == "defines":
            return self.by_owner.get((label, owner, "decl"), [])
        if relation == "inherits":
            return self.strict(label, "type", owner, source_file)
        return self.call_targets(label, owner, source_file, edge.get("_scope", ""))


def _is_csharp(data: dict) -> bool:
    return data.get("source_file", "").lower().endswith(".cs")


# Methods of the .NET library types (object, string, collections, LINQ, tasks, streams, delegates). A call x.Add(1) on
# an object whose type the file does not tell is most likely one of these, so it is not linked to a class of the
# root that happens to be the only one with a method of that name.
_CS_FRAMEWORK = frozenset("""
ToString Equals GetHashCode GetType CompareTo Compare Clone Dispose DisposeAsync Add AddRange TryAdd AddOrUpdate GetOrAdd
Remove RemoveAt RemoveAll RemoveRange RemoveWhere TryRemove TryUpdate TryGetValue GetValueOrDefault Clear Contains
ContainsKey ContainsValue Insert InsertRange IndexOf LastIndexOf Find FindAll FindIndex FindLast Exists TrueForAll ForEach
Sort Reverse CopyTo GetEnumerator MoveNext Push Pop Peek TryPop TryPeek Enqueue Dequeue TryDequeue TryTake UnionWith
IntersectWith ExceptWith AsReadOnly GetRange EnsureCapacity TrimExcess Split Trim TrimStart TrimEnd Replace Substring
StartsWith EndsWith ToLower ToUpper ToLowerInvariant ToUpperInvariant PadLeft PadRight ToCharArray Format Join Append
AppendLine AppendFormat AppendJoin Select SelectMany Where Any All First FirstOrDefault Last LastOrDefault Single
SingleOrDefault ElementAt ElementAtOrDefault Count LongCount Sum Min Max MinBy MaxBy Average OrderBy OrderByDescending
ThenBy ThenByDescending Order OrderDescending GroupBy GroupJoin ToList ToArray ToDictionary ToHashSet ToLookup Cast OfType
AsEnumerable AsQueryable AsParallel Concat Union Intersect Except Distinct DistinctBy Zip Skip SkipWhile SkipLast Take
TakeWhile TakeLast Aggregate Chunk DefaultIfEmpty SequenceEqual Prepend Run Wait WaitAsync WaitOne ContinueWith
ConfigureAwait GetAwaiter GetResult Start Stop Restart Cancel CancelAfter Register Release Set Reset SetResult
TrySetResult SetException TrySetException SetCanceled TrySetCanceled Read ReadAsync ReadLine ReadLineAsync ReadToEnd
ReadToEndAsync ReadByte Write WriteAsync WriteLine WriteLineAsync WriteByte Flush FlushAsync Close Open OpenAsync Seek
SetLength Invoke BeginInvoke EndInvoke DynamicInvoke GetInvocationList GetValue SetValue GetProperty GetMethod GetField
Update UpdateAsync Delete DeleteAsync InsertAsync Value Next NextDouble NextBytes AddDays AddHours AddMinutes AddSeconds
AddMilliseconds AddMonths AddYears Subtract ToUniversalTime ToLocalTime Send SendAsync Connect Bind Listen Accept Match
Matches IsMatch HasFlag TryFormat TryParse Parse
""".split())


class _CSharpIndex:
    """Fork addition: what a C# call or base name means, by the rules of the language
    as far as names alone allow them. A class is its full name with the namespace, so partial parts are one owner and
    the many classes named Repository are not. A name that two classes could mean is not linked. Read after the contains
    and (for calls) the inherits edges of the graph are in place."""

    def __init__(self, G: nx.DiGraph) -> None:
        self.G = G
        self.types: dict[str, list[str]] = {}
        self.methods: dict[tuple[str, str], list[str]] = {}
        self.constructors: dict[str, list[str]] = {}
        self.by_name: dict[str, list[str]] = {}
        self._chains: dict[str, list[str]] = {}
        for node_id, data in G.nodes(data=True):
            kind = data.get("kind", "")
            if kind == "file" or not _is_csharp(data):
                continue
            if kind == "method":
                self.methods.setdefault((self.owner(data), data["label"]), []).append(node_id)
                self.by_name.setdefault(data["label"], []).append(node_id)
            elif kind == "constructor":
                self.constructors.setdefault(self.owner(data), []).append(node_id)
            else:
                self.types.setdefault(self.full_name(data), []).append(node_id)

    @staticmethod
    def full_name(data: dict) -> str:
        path = data.get("name_path", data.get("label", "")).replace("/", ".")
        return f"{data['namespace']}.{path}" if data.get("namespace") else path

    def owner(self, data: dict) -> str:
        """The full name of the type a symbol stands in (its namespace when it stands in none)."""
        return self.full_name(data).rpartition(".")[0]

    def type_named(self, written: str, scope: str, file: codenav.CsFile) -> str:
        """The full name of the type `written` means inside the type or namespace scope: an alias, then a type of the
        scopes around it from the inside out, then one of the used namespaces; "" for none or more than one."""
        head, dot, rest = written.partition(".")
        written = file.aliases.get(head, head) + dot + rest
        if written.startswith("global::"):
            return written[8:] if written[8:] in self.types else ""
        while True:
            full = f"{scope}.{written}" if scope else written
            if full in self.types:
                return full
            if not scope:
                break
            scope = scope.rpartition(".")[0]
        found = {f"{u}.{written}" for u in file.usings} & self.types.keys()
        return found.pop() if len(found) == 1 else ""

    def chain(self, full: str) -> list[str]:
        """A type, then its base types breadth first, each once."""
        if full not in self._chains:
            out = [full]
            for name in out:
                for node_id in self.types.get(name, ()):
                    for _, base, d in self.G.out_edges(node_id, data=True):
                        if d.get("relation") == "inherits":
                            base_name = self.full_name(self.G.nodes[base])
                            if base_name not in out:
                                out.append(base_name)
            self._chains[full] = out
        return self._chains[full]

    def takes(self, node_id: str, count: int) -> bool:
        least, most = self.G.nodes[node_id].get("params", (0, -1))
        return least <= count and (most < 0 or count <= most)

    def members(self, chain: list[str], name: str, count: int) -> list[str]:
        """The methods of the nearest type of chain that has one of that name for that many arguments."""
        for full in chain:
            found = [m for m in self.methods.get((full, name), ()) if self.takes(m, count)]
            if found:
                return found
        return []

    def visible(self, node_id: str, scope: str, file: codenav.CsFile) -> bool:
        """Whether an extension method can be called from scope: its namespace is used there or stands around it."""
        space = self.G.nodes[node_id].get("namespace", "")
        return not space or space in file.usings or f"{scope}.".startswith(f"{space}.")

    def extends(self, node_id: str, full: str, written: str) -> bool:
        """Whether an extension method can be called on a type: full, or, when the root does not hold it, as written."""
        data = self.G.nodes[node_id]
        wanted = data["extends"]
        kinds = {written.rpartition(".")[2]}
        if full:
            for name in self.chain(full):
                kinds.add(name.rpartition(".")[2])
                for t in self.types.get(name, ()):
                    kinds.update(b.rpartition(".")[2] for b in self.G.nodes[t].get("bases", ()))
        if wanted in kinds:
            return True
        if data["label"] in _CS_FRAMEWORK:
            return False
        # a type of the library (List<T>) may implement an interface the method extends (IEnumerable<T>)
        return wanted in ("*", "object") or (not full and wanted[:1] == "I" and wanted[1:2].isupper())

    def one_owner(self, found: list[str]) -> bool:
        return len({self.owner(self.G.nodes[m]) for m in found}) == 1

    def on_type(self, name: str, full: str, written: str, count: int, scope: str, file: codenav.CsFile) -> list[str]:
        """A call on an object of a known type: its own method, else an extension method."""
        found = self.members(self.chain(full), name, count) if full else []
        if not found:
            found = [m for m in self.by_name.get(name, ()) if self.G.nodes[m].get("extends")
                     and self.visible(m, scope, file) and self.extends(m, full, written)]
            found = [m for m in found if self.takes(m, count + 1)] if self.one_owner(found) else []
        return found

    def on_object(self, name: str, count: int, scope: str, file: codenav.CsFile) -> list[str]:
        """A call on an object of unknown type: linked when one class alone has a method of that name."""
        if name in _CS_FRAMEWORK:
            return []
        found = [m for m in self.by_name.get(name, ())
                 if not self.G.nodes[m].get("extends") or self.visible(m, scope, file)]
        if not self.one_owner(found):
            return []
        return [m for m in found if not self.G.nodes[m].get("static")
                and self.takes(m, count + 1 if self.G.nodes[m].get("extends") else count)]

    def plain(self, name: str, count: int, owner: str, source_file: str, file: codenav.CsFile) -> list[str]:
        """f(): a method of the own type or its bases, then of the types around it, then of a `using static` type."""
        scope = owner
        while scope in self.types:
            found = self.members(self.chain(scope), name, count)
            if found:
                return found
            scope = scope.rpartition(".")[0]
        for written in file.statics:
            full = self.type_named(written, owner, file)
            found = self.members(self.chain(full), name, count) if full else []
            if found:
                return found
        if owner in self.types:
            return []
        # the parse lost the class around the caller: the methods of this file that lost theirs too
        return [m for m in self.methods.get((owner, name), ())
                if self.G.nodes[m].get("source_file") == source_file and self.takes(m, count)]

    def resolve(self, edge: dict) -> list[str]:
        name, how, what, count = edge["_cs"]
        file, src = edge["_file"], self.G.nodes[edge["source"]]
        owner = self.owner(src)
        if how == "inherits":
            return self.types.get(self.type_named(what, owner, file), [])
        if how == "plain":
            return self.plain(name, count, owner, src.get("source_file", ""), file)
        if how == "this":
            return self.on_type(name, owner if owner in self.types else "", "", count, owner, file)
        if how == "base":
            return self.members(self.chain(owner)[1:], name, count)
        if how == "new":
            if what in ("this", "base"):
                full = owner if what == "this" else next(iter(self.chain(owner)[1:]), "")
            else:
                full = self.type_named(what, owner, file)
            found = [m for m in self.constructors.get(full, ()) if self.takes(m, count)]
            # a type without a written constructor for these arguments: the type itself
            return found or ([] if what in ("this", "base") else self.types.get(full, []))
        if how == "typed":
            return self.on_type(name, self.type_named(what, owner, file), what, count, owner, file)
        if how == "path":
            full = self.type_named(what, owner, file)
            if full:
                return self.members(self.chain(full), name, count)
            # A name that starts with a capital or global:: and is no class of the root is one of the library (Console),
            # unless a class stands at its head (Main.Instance).
            if what[0].isupper() or "::" in what:
                while "." in what and not full:
                    what = what.rpartition(".")[0]
                    full = self.type_named(what, owner, file)
                if not full:
                    return []
        return self.on_object(name, count, owner, file)


def _resolve_edges(G: nx.DiGraph, edges: list[dict]) -> None:
    """Add edges to G; an edge with a label goes to the nodes _LabelIndex picks for it, a C# one to those of
    _CSharpIndex (base classes first, since a call follows them)."""
    csharp = [e for e in edges if "_cs" in e and e["source"] in G]
    if csharp:
        edges = [e for e in edges if "_cs" not in e]
    _resolve_labels(G, edges)
    if csharp:
        cs_index = _CSharpIndex(G)
        for wanted in ("inherits", "calls"):
            for e in csharp:
                if e["relation"] == wanted:
                    for tgt in cs_index.resolve(e):
                        if tgt != e["source"]:
                            G.add_edge(e["source"], tgt, relation=wanted)


def _resolve_labels(G: nx.DiGraph, edges: list[dict]) -> None:
    index: _LabelIndex | None = None
    for e in edges:
        src, relation = e["source"], e["relation"]
        if src not in G:
            continue
        if "_unresolved_target_label" in e:
            if index is None:
                index = _LabelIndex(G)
            targets = index.resolve(e)
        else:
            targets = [e["target"]]
        for tgt in targets:
            if tgt in G and tgt != src:
                G.add_edge(src, tgt, relation=relation)


# ---------------------------------------------------------------------------
# GraphStore
# ---------------------------------------------------------------------------


# Fork addition: the graphs of two very large roots (488 and 245 MB as JSON) filled
# the memory of the machine. json.loads makes a new string for each path, name and edge end.
# Here equal strings are one object and all edges of one relation share one attribute dict. Nothing writes into the dict
# of a loaded graph: update_files works on G.copy(), which makes its own dicts, and _share_edges joins them again after it.
def _graph_from_raw(raw: dict) -> nx.DiGraph:
    G = nx.DiGraph()
    G.graph.update(raw.get("graph", {}))
    same: dict[str, str] = {}
    nodes = raw.pop("nodes")
    nodes.reverse()
    while nodes:
        n = nodes.pop()
        G.add_node(same.setdefault(n["id"], n["id"]),
                   **{k: same.setdefault(v, v) if type(v) is str else v for k, v in n.items() if k != "id"})
    edges = raw.pop("links" if "links" in raw else "edges")
    edges.reverse()
    shared: dict[tuple, dict] = {}
    while edges:
        e = edges.pop()
        u, v = same.get(e["source"], e["source"]), same.get(e["target"], e["target"])
        attrs = {k: x for k, x in e.items() if k not in ("source", "target")}
        attrs = shared.setdefault(tuple(sorted(attrs.items())), attrs)
        if u not in G or v not in G or v in G._adj[u]:
            G.add_edge(u, v)
        G._adj[u][v] = attrs
        G._pred[v][u] = attrs
    return G


def _share_edges(G: nx.DiGraph) -> None:
    shared: dict[tuple, dict] = {}
    for u, targets in G._adj.items():
        for v, attrs in targets.items():
            one = shared.setdefault(tuple(sorted(attrs.items())), attrs)
            targets[v] = one
            G._pred[v][u] = one


def _write_items(out, items) -> None:
    """The items of a JSON array, as json.dumps writes them, 5000 at a time."""
    first = True
    while part := list(itertools.islice(items, 5000)):
        out.write(("" if first else ", ") + json.dumps(part, ensure_ascii=False)[1:-1])
        first = False


class GraphStore:
    def __init__(self, index_dir: Path) -> None:
        self.used = time.monotonic()
        self._load_lock = threading.Lock()
        self._index_dir = index_dir
        self._graph_path = index_dir / _GRAPH_FILENAME
        self._G: nx.DiGraph | None = None
        # Fork addition: the server keeps one GraphStore per root (vecgrep.server
        # _get_graph_store), so the graph file is read once and re-read only when another process rewrote it.
        self._loaded_mtime: float | None = None
        self._file_index: tuple[int, dict[str, list[tuple[int, int, str]]]] | None = None
        self._label_index: tuple[int, dict[str, list[str]]] | None = None  # fork addition

    def reload_if_changed(self) -> None:
        """Drop the cached graph when graph.json changed on disk since it was loaded or written here."""
        if self._G is None:
            return
        try:
            mtime = self._graph_path.stat().st_mtime
        except OSError:
            return
        if mtime != self._loaded_mtime:
            self._G = None
            self._file_index = None
            self._label_index = None

    def update_files(self, files: list[Path], gone: list[str], root: Path) -> dict[str, int]:
        """Fork addition: bring the graph up to date for changed and deleted files.

        Used by the live index sync (vecgrep.live). The nodes of every named file (and of every node under a deleted
        folder) are removed and the files are parsed again. Calls and inherits edges of the new nodes are resolved
        against the whole graph, as build() does; edges from other files into a node that comes back under the same id
        are kept. Edges from other files to a function that is new in a changed file appear at the next full build.
        The new graph is built on a copy, so searches running at the same time keep reading the old one.
        """
        if not self.exists():
            return {"nodes": 0, "edges": 0, "files": 0}
        G = self._load().copy()
        changed: dict[str, Path] = {}
        for fp in files:
            try:
                changed[str(fp.relative_to(root))] = fp
            except ValueError:
                continue
        gone_rel: set[str] = set()
        for g in gone:
            try:
                gone_rel.add(str(Path(g).relative_to(root)))
            except ValueError:
                continue
        gone_dirs = tuple(g + os.sep for g in gone_rel)

        def touched(source_file: str) -> bool:
            return source_file in changed or source_file in gone_rel or (bool(gone_dirs) and source_file.startswith(gone_dirs))

        removed = {n for n, d in G.nodes(data=True) if touched(d.get("source_file", ""))}
        kept_in = [(u, v, d.get("relation", "")) for v in removed for u, _, d in G.in_edges(v, data=True)
                   if u not in removed]
        G.remove_nodes_from(removed)

        new_nodes: list[dict] = []
        new_edges: list[dict] = []
        for rel, fp in changed.items():
            language = _LANGUAGE_MAP.get(fp.suffix.lower())
            if not language:
                new_nodes.append({"id": _file_id(Path(rel)), "label": fp.name, "kind": "file", "source_file": rel,
                                  "start_line": 1, "end_line": 1})
                continue
            try:
                nodes, edges = _extract_file(fp, root, language)
                new_nodes.extend(nodes)
                new_edges.extend(edges)
            except Exception:
                _log.warning("graph: skipped %s", fp, exc_info=True)
        for n in new_nodes:
            if n["id"] not in G:
                G.add_node(n["id"], **{k: v for k, v in n.items() if k != "id"})

        # Fork change: the kept edges first, since a C# call follows the inherits edges of other files.
        for u, v, relation in kept_in:
            if u in G and v in G and u != v:
                G.add_edge(u, v, relation=relation)
        _resolve_edges(G, new_edges)  # fork change: one resolver for build and update

        G.graph["last_updated"] = datetime.datetime.now(datetime.UTC).isoformat()
        _share_edges(G)
        self.used = time.monotonic()
        self._G = G
        self._file_index = None
        self._label_index = None
        self._persist()
        return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "files": len(changed)}

    def _nodes_by_file(self, G: nx.DiGraph) -> dict[str, list[tuple[int, int, str]]]:
        """{source_file: [(start_line, end_line, node_id)]}, cached for one graph object."""
        if self._file_index is not None and self._file_index[0] == id(G):
            return self._file_index[1]
        index: dict[str, list[tuple[int, int, str]]] = {}
        for node_id, data in G.nodes(data=True):
            index.setdefault(data.get("source_file", ""), []).append(
                (data.get("start_line", 0), data.get("end_line", 0), node_id))
        self._file_index = (id(G), index)
        return index

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self, files: list[Path], root: Path, progress: Callable[[str], None] | None = None,
              phase: Callable[[str], None] | None = None) -> dict[str, int]:
        """Extract nodes+edges from all files and persist the graph.

        Fork addition: progress(rel) is called after each file, phase("link") before
        the calls are linked and phase("write") before graph.json is written, so the live dashboard can show the build.

        Returns {"nodes": n, "edges": e, "files": f}.
        """
        all_nodes: list[dict] = []
        all_edges: list[dict] = []
        files_processed = 0

        for fp in files:
            try:
                rel = fp.relative_to(root)
            except ValueError:
                rel = fp
            suffix = fp.suffix.lower()
            language = _LANGUAGE_MAP.get(suffix)
            if not language:
                all_nodes.append({
                    "id": _file_id(rel),
                    "label": fp.name,
                    "kind": "file",
                    "source_file": str(rel),
                    "start_line": 1,
                    "end_line": 1,
                })
                files_processed += 1
            else:
                try:
                    nodes, edges = _extract_file(fp, root, language)
                    all_nodes.extend(nodes)
                    all_edges.extend(edges)
                    files_processed += 1
                except Exception:
                    _log.warning("graph: skipped %s", fp, exc_info=True)
            if progress is not None:
                progress(str(rel))

        if phase is not None:
            phase("link")
        G: nx.DiGraph = nx.DiGraph()

        seen_ids: set[str] = set()
        for n in all_nodes:
            if n["id"] not in seen_ids:
                G.add_node(n["id"], **{k: v for k, v in n.items() if k != "id"})
                seen_ids.add(n["id"])

        # Fork change: labels are resolved by _resolve_edges (strict for extractor 2).
        _resolve_edges(G, all_edges)

        G.graph["last_built"] = datetime.datetime.now(datetime.UTC).isoformat()
        G.graph["root"] = str(root)
        G.graph["extractor"] = EXTRACTOR_VERSION

        if phase is not None:
            phase("write")
        self._G = G
        self._file_index = None
        self._label_index = None
        self._persist()

        return {
            "nodes": G.number_of_nodes(),
            "edges": G.number_of_edges(),
            "files": files_processed,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _persist(self) -> None:
        G = self._G
        assert G is not None
        self._index_dir.mkdir(parents=True, exist_ok=True)
        # Fork addition: write a temporary file and replace, so a reader never sees half a graph.
        # Fork change: the text goes out in parts. Building it whole took several times the size of the
        # file (97 MB for one large root) at every saved source file. The bytes are the same as before.
        tmp = self._graph_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as out:
            out.write('{"directed": true, "multigraph": false, "graph": ' + json.dumps(G.graph, ensure_ascii=False))
            out.write(', "nodes": [')
            _write_items(out, ({**d, "id": n} for n, d in G.nodes(data=True)))
            out.write('], "edges": [')
            _write_items(out, ({**d, "source": u, "target": v} for u, v, d in G.edges(data=True)))
            out.write("]}")
        os.replace(tmp, self._graph_path)
        self._loaded_mtime = self._graph_path.stat().st_mtime

    def _load(self) -> nx.DiGraph:
        self.used = time.monotonic()
        G = self._G  # read once: drop_if_idle may set it to None in another thread
        if G is not None:
            return G
        if not self._graph_path.exists():
            raise FileNotFoundError("Graph not built. Run index_graph first.")
        with self._load_lock:  # two searches at once must not read a big graph twice
            G = self._G
            if G is not None:
                return G
            loaded_mtime = self._graph_path.stat().st_mtime
            G = _graph_from_raw(json.loads(self._graph_path.read_text(encoding="utf-8")))
            self.used = time.monotonic()
            self._loaded_mtime = loaded_mtime
            self._file_index = None
            self._label_index = None
            self._G = G
        return G

    def drop_if_idle(self, seconds: float) -> bool:
        """Fork addition: give the memory of a graph back that no search used for a while. The next
        search reads graph.json again."""
        if self._G is None or time.monotonic() - self.used < seconds:
            return False
        self._G = None
        self._file_index = None
        self._label_index = None
        return True

    # ------------------------------------------------------------------
    # Query: keyword search
    # ------------------------------------------------------------------

    def search(self, query: str, limit: int = 20) -> list[dict]:
        """Keyword search over node labels and source file paths."""
        G = self._load()
        query_tokens = set(re.findall(r"\w+", query.lower()))
        if not query_tokens:
            return []

        results: list[tuple[float, dict]] = []
        for node_id, data in G.nodes(data=True):
            label = data.get("label", "")
            all_tokens = set(re.findall(r"\w+", label.lower()))
            all_tokens |= set(re.findall(r"\w+", data.get("source_file", "").lower()))

            overlap = query_tokens & all_tokens
            if not overlap:
                continue

            score = len(overlap) / len(query_tokens)
            if label.lower() in query.lower() or query.lower() in label.lower():
                score = min(1.0, score + 0.4)

            results.append((score, {
                "id": node_id,
                "label": label,
                "kind": data.get("kind", ""),
                "source_file": data.get("source_file", ""),
                "start_line": data.get("start_line", 0),
                "end_line": data.get("end_line", 0),
                "score": round(score, 3),
                "degree": G.degree(node_id),
            }))

        results.sort(key=lambda x: (-x[0], -G.degree(x[1]["id"])))
        return [r for _, r in results[:limit]]

    # ------------------------------------------------------------------
    # Query: neighbors
    # ------------------------------------------------------------------

    def neighbors(self, node_id: str, depth: int = 1) -> dict:
        """Return categorised neighbors of node_id up to *depth* hops."""
        G = self._load()

        if node_id not in G:
            # Prefer exact label match, then substring
            exact = [
                n for n, d in G.nodes(data=True)
                if d.get("label", "").lower() == node_id.lower()
            ]
            partial = [
                n for n, d in G.nodes(data=True)
                if node_id.lower() in d.get("label", "").lower()
            ]
            candidates = exact or partial
            if not candidates:
                return {"error": f"Node '{node_id}' not found in graph"}
            node_id = candidates[0]

        node_data = {**G.nodes[node_id], "id": node_id}

        def _info(nid: str, relation: str) -> dict:
            return {**G.nodes[nid], "id": nid, "relation": relation}

        callers, callees, imports_, contains, contained_by, inherits = [], [], [], [], [], []

        visited = {node_id}
        frontier = {node_id}
        for _ in range(depth):
            next_frontier: set[str] = set()
            for nid in frontier:
                for _, tgt, data in G.out_edges(nid, data=True):
                    rel = data.get("relation", "")
                    if tgt not in visited:
                        next_frontier.add(tgt)
                        if rel == "calls":
                            callees.append(_info(tgt, rel))
                        elif rel == "imports":
                            imports_.append(_info(tgt, rel))
                        elif rel == "contains":
                            contains.append(_info(tgt, rel))
                        elif rel == "inherits":
                            inherits.append(_info(tgt, rel))
                for src, _, data in G.in_edges(nid, data=True):
                    rel = data.get("relation", "")
                    if src not in visited:
                        next_frontier.add(src)
                        if rel == "calls":
                            callers.append(_info(src, rel))
                        elif rel == "contains":
                            contained_by.append(_info(src, rel))
            visited |= next_frontier
            frontier = next_frontier

        return {
            "node": node_data,
            "callers": callers,
            "callees": callees,
            "imports": imports_,
            "contains": contains,
            "contained_by": contained_by,
            "inherits": inherits,
        }

    # ------------------------------------------------------------------
    # Query: chunk graph scores (for hybrid search)
    # ------------------------------------------------------------------

    def chunk_graph_scores(
        self,
        chunks: list[dict],
        query: str,
        max_bfs_depth: int = 3,
    ) -> list[float]:
        """Compute 0–1 graph-proximity scores for a list of chunks.

        1. Keyword-search the graph for "seed" nodes matching the query.
        2. BFS from seeds up to max_bfs_depth hops.
        3. For each chunk, find the graph node covering its (file, lines).
        4. Score = 1 / (1 + bfs_distance), 0 if unreachable.
        """
        G = self._load()

        seed_results = self.search(query, limit=10)
        if not seed_results:
            return [0.0] * len(chunks)

        # BFS from all seeds simultaneously
        dist: dict[str, int] = {r["id"]: 0 for r in seed_results}
        frontier = set(dist)
        for depth in range(1, max_bfs_depth + 1):
            next_frontier: set[str] = set()
            for nid in frontier:
                for nb in list(G.successors(nid)) + list(G.predecessors(nid)):
                    if nb not in dist:
                        dist[nb] = depth
                        next_frontier.add(nb)
            frontier = next_frontier

        # Fork addition: look up the nodes of the chunk's own file in a per-file index
        # instead of walking every node of the graph for every chunk (the stock loop took seconds on a large root).
        # A chunk path is absolute and a node path is relative to the root, so the file is matched by path suffix.
        by_file = self._nodes_by_file(G)
        root = G.graph.get("root", "")
        scores: list[float] = []
        for chunk in chunks:
            fp = chunk.get("file_path", "")
            start = chunk.get("start_line", 0)
            end = chunk.get("end_line", 0)
            rel = fp
            if root and fp.lower().startswith(root.lower()):
                rel = fp[len(root):].lstrip("\\/")
            candidates = by_file.get(rel)
            if candidates is None:
                candidates = [c for sf, items in by_file.items() if sf and fp.endswith(sf) for c in items]
            candidates = candidates + by_file.get("", [])
            best = 0.0
            for n_start, n_end, node_id in candidates:
                if n_end < start or n_start > end:
                    continue
                if node_id in dist:
                    best = max(best, 1.0 / (1.0 + dist[node_id]))
            scores.append(best)

        return scores

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def exists(self) -> bool:
        return self._graph_path.exists()

    def outdated(self) -> bool:
        """Fork addition: the graph on disk was built by an older extractor."""
        return self.exists() and self._load().graph.get("extractor", 1) < EXTRACTOR_VERSION

    # ------------------------------------------------------------------
    # Query: symbols by name path (fork addition)
    # ------------------------------------------------------------------

    def _labels(self, G: nx.DiGraph) -> dict[str, list[str]]:
        """{label: [node_id]} of every symbol node, cached for one graph object."""
        if self._label_index is not None and self._label_index[0] == id(G):
            return self._label_index[1]
        index: dict[str, list[str]] = {}
        for node_id, data in G.nodes(data=True):
            if data.get("kind") != "file" and data.get("label"):
                index.setdefault(data["label"], []).append(node_id)
        self._label_index = (id(G), index)
        return index

    def symbol_nodes(self, pattern: str, substring: bool = False, under: str = "") -> list[dict]:
        """Symbol nodes whose name path ends with the parts of pattern (A/B/name); a pattern that starts with "/" must
        match the whole name path. substring: the last part only has to occur in the name. under: a file or folder
        relative to the root. Sorted by file and line; each dict holds the node id and its attributes."""
        G = self._load()
        parts = [p for p in pattern.strip().strip("/").split("/") if p]
        if not parts:
            return []
        last = parts[-1]
        labels = self._labels(G)
        if substring:
            ids = [node_id for label, group in labels.items() if last in label for node_id in group]
        else:
            ids = labels.get(last, [])
        under = under.replace("\\", "/").strip("/")
        out = []
        for node_id in ids:
            data = G.nodes[node_id]
            if not codenav.match_name_path(data.get("name_path") or data.get("label", ""), pattern, substring):
                continue
            source_file = data.get("source_file", "").replace("\\", "/")
            if under and source_file != under and not source_file.startswith(under + "/"):
                continue
            out.append({"id": node_id, **data})
        out.sort(key=lambda r: (r.get("source_file", ""), r.get("start_line", 0)))
        return out

    def node(self, node_id: str) -> dict | None:
        G = self._load()
        return {"id": node_id, **G.nodes[node_id]} if node_id in G else None

    def related(self, node_id: str, relation: str, incoming: bool = False) -> list[dict]:
        """Nodes joined to node_id by edges of one relation (out-edges, or in-edges when incoming)."""
        G = self._load()
        if node_id not in G:
            return []
        edges = G.in_edges(node_id, data=True) if incoming else G.out_edges(node_id, data=True)
        out = [{"id": (u if incoming else v), **G.nodes[u if incoming else v]}
               for u, v, d in edges if d.get("relation") == relation]
        out.sort(key=lambda r: (r.get("source_file", ""), r.get("start_line", 0)))
        return out

    def call_path(self, sources: list[str], targets: set[str], max_depth: int = 6) -> list[str] | None:
        """Shortest chain of calls edges from any source to any target (node ids), or None within max_depth hops."""
        G = self._load()
        prev: dict[str, str | None] = {s: None for s in sources if s in G}
        frontier = list(prev)
        hit = next((s for s in frontier if s in targets), None)
        depth = 0
        while hit is None and frontier and depth < max_depth:
            depth += 1
            nxt = []
            for u in frontier:
                for _, v, d in G.out_edges(u, data=True):
                    if d.get("relation") == "calls" and v not in prev:
                        prev[v] = u
                        nxt.append(v)
                        if v in targets and hit is None:
                            hit = v
            frontier = nxt
        if hit is None:
            return None
        chain = [hit]
        while prev[chain[-1]] is not None:
            chain.append(prev[chain[-1]])
        return chain[::-1]

    def status(self) -> dict:
        if not self.exists():
            return {"exists": False, "nodes": 0, "edges": 0, "last_built": "never"}
        try:
            G = self._load()
            return {
                "exists": True,
                "nodes": G.number_of_nodes(),
                "edges": G.number_of_edges(),
                "last_built": G.graph.get("last_built", "unknown"),
            }
        except Exception:
            return {"exists": True, "nodes": 0, "edges": 0, "last_built": "corrupt"}

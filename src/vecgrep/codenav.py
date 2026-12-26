"""Compile-free code navigation: symbol trees, call sites, reference sites and text edits.

Fork addition: the Serena tool set (symbol overview, find symbol,
references, declaration, implementations, symbol edits, rename) without clangd or a compile database, on the
tree-sitter trees VecGrep already parses. Pure functions over a tree and its source bytes, with no other vecgrep import
and no index store access, so a test can load this file by path. graph.py builds its nodes from symbols() and the MCP
tools in server.py answer from it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Symbol:
    name: str
    name_path: str
    kind: str
    start_line: int
    end_line: int
    qualifier: str = ""
    sig: str = ""
    children: list["Symbol"] = field(default_factory=list)
    bases: list[str] = field(default_factory=list)  # base classes of a C++ class or struct, plain names
    # byte columns (fork addition): where the symbol starts on start_line, and where it ends on end_line
    # (-1: at the end of that line); the edit tools refuse a symbol that shares its lines with other code
    start_col: int = 0
    end_col: int = -1
    extra: dict[str, Any] = field(default_factory=dict)  # more attributes of the graph node (C#, see _CsWalk)


def _place(sym: Symbol, node: Any) -> Symbol:
    """sym with the byte columns of node (node gave its lines)."""
    sym.start_col = node.start_point[1]
    return _place_end(sym, node)


def _place_end(sym: Symbol, node: Any) -> Symbol:
    """sym with the end column of node (node gave its end line)."""
    row, col = node.end_point
    sym.end_col = -1 if col == 0 and row > node.start_point[0] else col
    return sym


def _template_top(node: Any) -> Any:
    """The outermost template_declaration around node (template <...> lines belong to the symbol), else node."""
    while node.parent is not None and node.parent.type == "template_declaration":
        node = node.parent
    return node


def flatten(symbols: list[Symbol]) -> list[Symbol]:
    """Every symbol of the tree in pre-order."""
    out: list[Symbol] = []
    stack = list(reversed(symbols))
    while stack:
        sym = stack.pop()
        out.append(sym)
        stack.extend(reversed(sym.children))
    return out


def match_name_path(name_path: str, pattern: str, substring: bool = False) -> bool:
    """Serena's name path rule: the parts of pattern (A/B/name) equal the last parts of name_path; a pattern that
    starts with "/" equals the whole name_path; substring lets the last part occur anywhere in the last name."""
    parts = [p for p in pattern.strip().strip("/").split("/") if p]
    if not parts:
        return False
    have = name_path.split("/")
    if len(have) < len(parts) or (pattern.strip().startswith("/") and len(have) != len(parts)):
        return False
    tail = have[len(have) - len(parts):]
    if tail[:-1] != parts[:-1]:
        return False
    return parts[-1] in tail[-1] if substring else parts[-1] == tail[-1]


def _text(node: Any) -> str:
    return node.text.decode("utf-8", "replace")


def _end_line(node: Any) -> int:
    """1-based last line of a node; a node that ends at column 0 (a preprocessor line with its newline) ends on the
    line before."""
    row, col = node.end_point
    if col == 0 and row > node.start_point[0]:
        return row
    return row + 1


_MAX_SIG = 200


def _head_end(node: Any, body: Any) -> int:
    """The end of the last child before body that is not a comment; a child that holds body (the def of a decorated
    definition) is looked into."""
    end = 0
    for c in node.children:
        if c.type == "comment" or c.start_byte >= body.start_byte:
            continue
        end = max(end, c.end_byte if c.end_byte <= body.start_byte else _head_end(c, body))
    return end


def _sig(source: bytes, node: Any, body: Any | None) -> str:
    end = body.start_byte if body is not None else node.end_byte
    if body is not None:
        # the header ends with its last child before the body that is not a comment (a Python comment above the
        # first statement leaked into the signature, also through a decorated definition)
        head = _head_end(node, body)
        if head:
            end = min(end, head)
    text = source[node.start_byte:end].decode("utf-8", "replace")
    text = " ".join(text.split()).rstrip(";").rstrip()
    return text[:_MAX_SIG]


# ---------------------------------------------------------------------------
# C and C++
# ---------------------------------------------------------------------------

_CPP_SCOPES = {
    "class_specifier": "class",
    "struct_specifier": "struct",
    "union_specifier": "union",
    "enum_specifier": "enum",
}
# Nodes whose children are walked as if they stood in the enclosing scope.
_CPP_TRANSPARENT = {
    "translation_unit", "ERROR", "linkage_specification", "declaration_list", "template_declaration",
    "preproc_if", "preproc_ifdef", "preproc_else", "preproc_elif", "preproc_elifdef",
}
_DECLARATOR_STEPS = {
    "pointer_declarator", "reference_declarator", "parenthesized_declarator", "attributed_declarator",
    "init_declarator", "array_declarator",
}


# An upper-case macro (with or without arguments) between `class`, `struct` or `union` and the real name, as in
# `class ENGINE_EXPORT_VTABLE Entity : public Placeable {` or `struct ALIGNED(16) S {`. tree-sitter takes the macro
# for the name and parses the whole class as a function, so prepare() blanks the macro before the parse.
_HEAD_MACROS = re.compile(
    rb"\b(?:class|struct|union)\s+((?:[A-Z_][A-Z0-9_]+(?:\s*\([^()]*\))?\s+)+)"
    rb"(?=(?!final\b)[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*\s*(?:final\b|:(?!:)|\{))")


# An export or import macro at the head of a declaration (ENGINE_CORE_API void f(); extern "C" GAME_EXPORT bool g()):
# only names built like one (*_API, *_EXPORT(S), *_IMPORT, *_DLL, DLLEXPORT, DLLIMPORT) and only when a word follows,
# so an upper-case type (DWORD f()) and a call (ENGINE_CORE_API(x)) stay.
_EXPORT_MACROS = re.compile(
    rb'^([ \t]*(?:extern[ \t]+"C"[ \t]+)?)([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*_(?:API|EXPORTS?|IMPORT|DLL)|DLLEXPORT|DLLIMPORT)'
    rb"(?=[ \t]+[A-Za-z_])", re.M)


# The rest of prepare() handles real C and C++ that the grammars in use reject (each found in a real code base):
# the brace of `extern "C" {` opens in one `#ifdef __cplusplus` and closes in another, so neither branch balances and
# the whole file fell back to its first branches (losing every #else branch); the brace and its `}` are blanked;
_EXTERN_C_GUARD = re.compile(
    rb"^[ \t]*#[ \t]*if(?:def[ \t]+__cplusplus\b|[ \t]*\(?[ \t]*defined[ \t]*\(?[ \t]*__cplusplus\b)[^\n]*\n"
    rb"((?:[ \t]*(?://[^\n]*|/\*[^\n]*?\*/)?[ \t]*\r?\n)*)"
    rb"[ \t]*(extern[ \t]+\"C\"\s*\{|\})(?=[^\n]*\n(?:[ \t]*\r?\n)*[ \t]*#[ \t]*endif)", re.M)
# a block comment inside a multi-line #define ends tree-sitter's macro text there, so the lines after it parse as code;
_DEFINE_SPAN = re.compile(rb"^[ \t]*#[ \t]*define\b(?:[^\n]*\\\r?\n)*[^\n]*", re.M)
_BLOCK_COMMENT = re.compile(rb"/\*.*?\*/", re.S)
_KEEP_CONTINUATION = re.compile(rb"\\(?=\r?\n)|[^\r\n]")
# an attribute macro wrapped in underscores, with or without arguments, anywhere in a declaration (RwInt32 a
# __RWUNUSED__, RwInt32 __RWUNUSED__ a, _IGNORED_ void* p, uintptr_t _NOINLINE_ f(), f(...) __RWFORMAT__(printf, 1, 2));
# the value macros (__FILE__ ...) stay, and so does any such name used as a value (_attribute_macro decides);
_UNDERSCORE_ATTRIBUTE = re.compile(
    rb"\b(?!__(?:FILE|LINE|FUNCTION|DATE|TIME|COUNTER|TIMESTAMP|VA_ARGS|VA_OPT|STDC|STDC_VERSION|STDC_HOSTED)__)"
    rb"(?:_[A-Z][A-Z0-9_]*_|__[A-Z][A-Z0-9_]*__)\b(?:[ \t]*\((?:[^()\n]|\([^()\n]*\))*\))?")
_NOT_A_TYPE = {b"return", b"case", b"throw", b"else", b"do", b"goto", b"sizeof", b"co_return", b"co_yield", b"new",
               b"delete", b"typedef", b"static", b"extern", b"inline", b"const", b"volatile", b"constexpr", b"virtual",
               b"friend", b"struct", b"class", b"enum", b"union", b"typename", b"template", b"using", b"register",
               b"unsigned", b"signed", b"auto", b"operator", b"public", b"private", b"protected", b"explicit"}
# a declaration head macro before the type (ENGINE_FORCEINLINE float F(), extern IMGUI_IMPL_API LRESULT G(),
# static TEAMINLINE T *\nH(), typedef WINGDIAPI void (*P)()): an upper-case word that a type and a name follow;
_DECL_HEAD_MACRO = re.compile(
    rb"^([ \t]*(?:(?:static|extern|inline|constexpr|virtual|friend|typedef)[ \t]+)*)([A-Z_][A-Z0-9_]*[A-Z0-9_])"
    rb"(?=[ \t]+(?:[A-Za-z_][\w:]*(?:<[^;{}\n]*>)?(?:[ \t*&]|\r?\n)+)+(?:[A-Za-z_~][\w:~]*[ \t]*\(|\([ \t]*\*))", re.M)
# a calling-convention macro between the type and the name (void PNGAPI\npng_f(), int __RWCDECL F(), RwV3d* RWASMCALL
# G(), typedef void (RWASMCALL * P)()); a word in the type place that is a keyword (static UINT F()) is no type;
_MID_CALL_MACRO = re.compile(
    rb"(?<=[\w*&])([ \t]+)([A-Z_][A-Z0-9_]*[A-Z0-9_])(?=(?:[ \t]|\r?\n)+[*&]?[ \t]*[A-Za-z_]\w*[ \t]*\()")
_POINTER_CALL_MACRO = re.compile(
    rb"(?<=\()([ \t]*)([A-Z_][A-Z0-9_]*[A-Z0-9_])(?=[ \t]*\*[ \t]*[A-Za-z_]\w*[ \t]*\)[ \t]*\()")
_MSVC_INLINE = re.compile(rb"\b_inline\b")
_DECLSPEC = re.compile(rb"\b__declspec[ \t]*\((?:[^()\n]|\([^()\n]*\))*\)")
# an #include line (an X-macro file inside an enum or an initializer), and the dead branch of #if 0;
_INCLUDE_LINE = re.compile(rb"^[ \t]*#[ \t]*include\b[^\r\n]*", re.M)
_IF_ZERO = re.compile(rb"^[ \t]*#[ \t]*if[ \t]*\(?[ \t]*0[ \t]*\)?[ \t]*(?:/[/*][^\n]*)?\r?$", re.M)
# a value macro joined to a string literal ("built " __DATE__, "%" PRIu64 "\n") becomes an empty string literal;
_STRING_JOINED_MACRO = re.compile(rb'(?<=")([ \t]*)(?!(?:u8|u|U|L)R?")([A-Za-z_]\w+)(?=[ \t]*")')
_STRING_TAIL_MACRO = re.compile(rb'(?<=")([ \t]+)([A-Z_][A-Za-z0-9_]+)(?=[ \t]*[),;])')
# a member path in offsetof (offsetof(RwMatrix, right.x)) becomes one name;
_OFFSETOF_PATH = re.compile(rb"\boffsetof[ \t]*\([^(),]*,([^()]*[.\[][^()]*)\)")
# #define Const const (a project spelling of const);
_CONST_MACRO = re.compile(rb"\bConst\b(?=[ \t]+[A-Za-z_])")
# an unnamed bit-field (uint8 : 1;, unsigned int : 4;), padding that the grammar takes for nothing: one type word or
# a run of built-in type words before the `:`, so a named one (uint8 a : 1;) stays;
_UNNAMED_BITFIELD = re.compile(
    rb"^([ \t]*)((?:(?:(?:unsigned|signed|short|long|int|char|bool)[ \t]+)+"
    rb"|(?!(?:case|default|public|private|protected|return|goto)\b)[A-Za-z_][\w:]*[ \t]*)"
    rb":[ \t]*(?:\d+|[A-Z_][A-Z0-9_]*)[ \t]*;)", re.M)
# a C++20 default initializer of a bit-field (bool b : 1 = false; uint8 c : 7 { 0 };), which the grammar does not
# know; a pointer parameter pack (C(Ts*... ts)), which it takes only without the `*`; `inline friend`, which it takes
# only without the `inline`;
_BITFIELD_INIT = re.compile(rb"(?<=:)([ \t]*\d+[ \t]*)(=(?!=)[^;\n]*|\{[^{};\n]*\})(?=[ \t]*;)")
_POINTER_PACK = re.compile(rb"(?<=[\w>&*])\*+(?=\.\.\.)")
_INLINE_FRIEND = re.compile(rb"\b(?:inline|constexpr)(?=[ \t]+friend\b)")
# the `= 0` of a pure virtual destructor (virtual ~C() = 0;), which the grammar takes only on other members;
_PURE_DESTRUCTOR = re.compile(rb"(~[ \t]*[A-Za-z_]\w*[ \t]*\([ \t]*(?:void)?[ \t]*\)[ \t]*)(=[ \t]*0)(?=[ \t]*;)")
# a braced default argument (const Vector& pos = {}, Proj p = {}), which becomes `0`;
_BRACED_DEFAULT = re.compile(rb"(?<==)([ \t]*)(\{[^{};()\n]*\})(?=[ \t]*(?:[,)]|//|/\*|\r?\n))")
# an operator name as a macro argument (RH_ScopedInstall(operator new, 0x1), (operator=, 0x2)) and a call of the
# global operator new or delete (static_cast<T*>(operator new(n)), operator delete(p);) become one identifier
# (operator_new, operator_), so a declared operator keeps its name;
_OPERATOR_ARGUMENT = re.compile(
    rb"(?<=[(,])([ \t]*operator)\b([ \t]*(?:(?:new|delete)\b(?:[ \t]*\[[ \t]*\])?|\(\)|\[\]|->\*?|[-+*/%^&|~!=<>]+))"
    rb"(?=[ \t]*[,)])")
_OPERATOR_CALL = re.compile(
    rb"(?:^|(?<=[(\[,=;{}?!&|])|(?<=\breturn))([ \t]*operator)([ \t]+(?:new|delete)\b(?:[ \t]*\[[ \t]*\])?)"
    rb"(?=[ \t]*\()", re.M)
# an array of pointers made by new (new F*[n], new const char*[n]), which the grammar takes only without the `*`,
# and a qualifier after new (new const char*[n]), which it takes nowhere;
_NEW_POINTER_ARRAY = re.compile(
    rb"(?<=\bnew\b)((?:[ \t]+const)?[ \t]+[A-Za-z_][\w:]*(?:<[^;(){}\n]*>)?[ \t]*)(\*+)(?=[ \t]*\[)")
_NEW_QUALIFIER = re.compile(rb"(?<=\bnew\b)([ \t]+)((?:const|volatile)\b)")
# a pointer to member in a declaration (int32 Settings::*field;), which becomes a plain pointer;
_MEMBER_POINTER_DECL = re.compile(rb"(?<=[\w>])([ \t]+)((?:[A-Za-z_]\w*[ \t]*::[ \t]*)+)(?=\*)")
# an assignment inside the parentheses of an expression ((a = b) == c, !(p = F()), (... || (r = G(Ts)))), which the
# C++ grammar takes nowhere but in a condition or an argument: `=` becomes `|`, `op=` becomes `op` (see
# _paren_assignments); the hint finds the files that may hold one, so the others skip the scan;
_PAREN_ASSIGN_HINT = re.compile(rb"[(!&|,;?:=}{][ \t\r\n]*\([^()\n;]*?[\w\])][ \t]*(?:[-+*/%&|^]|<<|>>)?=(?!=)")
_EXPRESSION_WORDS = {b"return", b"co_return", b"co_yield", b"throw", b"case", b"else", b"do", b"sizeof"}
# and a type as a whole argument of a macro call (VALIDATE_SIZE(bool, 1), RWPLUGINOFFSET(T*, p, o)) becomes `0`.
_MACRO_CALL = re.compile(rb"\b([A-Z][A-Z0-9_]*)[ \t]*\(")
_TYPE_ARGUMENT = re.compile(
    rb"\s*(?:(?:(?:const|volatile|unsigned|signed|short|long|bool|char|int|float|double|void|wchar_t|char8_t|char16_t"
    rb"|char32_t)\b\s*)+\**|[A-Za-z_][\w:]*(?:<[^()]*>)?\s*\*+)\s*")
_TYPE_ARGUMENT_HINT = re.compile(
    rb"\b[A-Z][A-Z0-9_]*[ \t]*\([^();]*?(?:(?<=[(,])[ \t]*(?:const|volatile|unsigned|signed|short|long|bool|char|int"
    rb"|float|double|void)\b|\*[ \t]*[,)])")
# MSVC inline assembly, a braced block or one line (GCC's __asm__ and asm(...) are grammar and stay);
_ASM_BLOCK = re.compile(rb"\b_?_asm\b[ \t]*(?:\r?\n[ \t]*)?\{[^{}]*\}")
_ASM_LINE = re.compile(rb"\b_?_asm\b(?![ \t]*(?:\(|volatile\b|__volatile__\b|goto\b|inline\b))[^\r\n}]*")
# calling conventions between the type and the name (int __stdcall F(), DWORD WINAPI Proc(), int (WINAPI *P)());
_CALL_KEYWORDS = re.compile(rb"\b(?:__stdcall|__cdecl|__fastcall|__thiscall|__vectorcall|__clrcall|_stdcall|_cdecl"
                            rb"|_fastcall)\b")
_CALL_MACROS = re.compile(rb"\b(?:WINAPI|WINAPIV|APIENTRY|CALLBACK|NTAPI|STDMETHODCALLTYPE|STDAPICALLTYPE)\b"
                          rb"(?=[ \t]*[*A-Za-z_])")
# the base type of an anonymous enum (enum : uint32_t { ... });
_ANONYMOUS_ENUM_BASE = re.compile(rb"\benum\b([ \t]*:[ \t]*[\w:]+(?:[ \t]+[\w:]+)*)(?=\s*\{)")
# a member call through a qualified name (this->Train::Train(a), b.A::g()): the grammar takes no qualified field,
# so `->` and `.` become `+`, which keeps a valid expression around the qualified call A::g();
_QUALIFIED_MEMBER_CALL = re.compile(rb"(->|\.)(?=[ \t]*(?:[A-Za-z_]\w*[ \t]*::[ \t]*)+~?[A-Za-z_]\w*[ \t]*\()")
# a pointer to member (void (C::*)(int)) becomes a plain function pointer, which the grammar knows;
_MEMBER_POINTER = re.compile(rb"(?<=\()([ \t]*)((?:[A-Za-z_]\w*[ \t]*::[ \t]*)+)(?=\*)")
# and a function pointer type passed to a macro (RH_ScopedOverloadedInstall(F, "", 0x1, void(*)(int))) becomes `0`.
_ABSTRACT_FUNCTION = re.compile(rb"\([ \t]*\*[ \t]*\)[ \t]*\(")
_MACRO_NAME = re.compile(rb"[A-Z][A-Z0-9]*_\w*|[A-Z][A-Z0-9_]{2,}")
_TRAILING_QUALIFIERS = re.compile(rb"(?:\s*(?:const|volatile|noexcept)\b|\s*&&?)*\s*")
_NOT_LINE_END = re.compile(rb"[^\r\n]")


def _blank_span(text: bytes, after: bytes) -> bytes:
    """text as spaces with its line ends kept, and so is a backslash that ends a line (a #define goes on past it);
    after: the bytes that follow text in the source, to see whether its last byte ends a line."""
    return _KEEP_CONTINUATION.sub(lambda k: k.group(0) if k.group(0) == b"\\" else b" ", text + after[:2])[:len(text)]


def _matching_close(raw: bytes | bytearray, at: int) -> int:
    """Index of the `)` that closes the `(` at `at`, or -1 when a statement or block ends first."""
    depth = 0
    for i in range(at, min(len(raw), at + 4000)):
        c = raw[i]
        if c == 0x28:
            depth += 1
        elif c == 0x29:
            depth -= 1
            if depth == 0:
                return i
        elif c in b";{}":
            return -1
    return -1


def _open_of_argument(raw: bytes | bytearray, at: int) -> int:
    """Index of the `(` of the argument list that holds position `at`, scanning back over balanced brackets and
    string literals, or -1 when a statement or block starts first."""
    depth = 0
    i = at
    stop = max(-1, at - 4000)
    while i > stop:
        c = raw[i]
        if c in b"\"'":
            j = i - 1
            while j > stop and not (raw[j] == c and raw[j - 1] != 0x5C):
                j -= 1
            i = j - 1
            continue
        if c in b")]":
            depth += 1
        elif c in b"([":
            if depth == 0:
                return i if c == 0x28 else -1
            depth -= 1
        elif c in b";{}":
            return -1
        i -= 1
    return -1


def _blank_type_arguments(raw: bytearray) -> None:
    """Each function pointer type that is a whole argument of a macro-like call becomes `0` and spaces, in place."""
    for m in reversed(list(_ABSTRACT_FUNCTION.finditer(raw))):
        close = _matching_close(raw, m.end() - 1)
        if close < 0:
            continue
        end = _TRAILING_QUALIFIERS.match(raw, close + 1).end()
        if end >= len(raw) or raw[end] not in b",)":
            continue
        i, depth = m.start() - 1, 0
        while i >= 0:  # back over the return type to the `,` or `(` before the argument
            c = raw[i]
            if c == 0x3E:
                depth += 1
            elif c == 0x3C:
                depth -= 1
                if depth < 0:
                    break
            elif c in b",(" and depth == 0:
                break
            elif c in b";{})\"'":
                break
            i -= 1
        if i < 0 or raw[i] not in b",(" or depth != 0:
            continue
        opener = i if raw[i] == 0x28 else _open_of_argument(raw, i - 1)
        if opener < 0:
            continue
        name = re.search(rb"(\w+)\s*$", raw[max(0, opener - 200):opener])
        if not name or not _MACRO_NAME.fullmatch(name.group(1)):
            continue
        start = i + 1
        while raw[start] in b" \t\r\n":
            start += 1
        stop = end
        while raw[stop - 1] in b" \t\r\n":
            stop -= 1
        raw[start:stop] = b"0" + _blank_span(bytes(raw[start + 1:stop]), bytes(raw[stop:stop + 2]))


def _word_before(raw: bytes | bytearray, at: int) -> tuple[int, bytes]:
    """The last byte before position `at` that is not white space (-1 at the start) and, when it ends a word, that
    word."""
    i = at - 1
    while i >= 0 and raw[i] in b" \t\r\n":
        i -= 1
    if i < 0:
        return -1, b""
    j = i
    while j >= 0 and (raw[j] == 0x5F or chr(raw[j]).isalnum()):
        j -= 1
    return raw[i], bytes(raw[j + 1:i + 1])


def _closes_string(raw: bytes, at: int) -> bool:
    """Whether the `"` at position `at` ends a string literal that opens on its line (and does not open one);
    character literals and escapes are skipped, and a quote after `//` is in a comment."""
    i = raw.rfind(b"\n", 0, at) + 1
    inside = False
    while i < at:
        c = raw[i]
        if inside:
            if c == 0x5C:
                i += 2
                continue
            if c == 0x22:
                inside = False
        elif c == 0x22:
            inside = True
        elif c == 0x2F and raw[i + 1] == 0x2F:
            return False
        elif c == 0x27 and not (i > 0 and chr(raw[i - 1]) in "0123456789abcdefABCDEF" and chr(raw[i + 1]).isalnum()):
            j = i + 1
            while j < at and raw[j] != 0x27:
                j += 2 if raw[j] == 0x5C else 1
            i = j + 1
            continue
        i += 1
    return inside


def _on_directive_line(raw: bytes, at: int) -> bool:
    start = raw.rfind(b"\n", 0, at) + 1
    return raw[start:at].lstrip(b" \t").startswith(b"#")


def _attribute_macro(m: re.Match) -> bytes:
    """An underscore-wrapped attribute macro blanked where it stands as an attribute: after a type word, a `*`, `&`,
    `)` or `]` and before a name, a declarator, a `,`, `)`, `;`, `=`, `[` or `{`; or at the head of a parameter
    before its type. A name used as a value, or on a preprocessor line, stays."""
    raw, start, end = m.string, m.start(), m.end()
    if _on_directive_line(raw, start):
        return m.group(0)
    before, word = _word_before(raw, start)
    k = end
    while k < len(raw) and raw[k] in b" \t":
        k += 1
    after = raw[k] if k < len(raw) else 0x0A
    if before in b"(,":
        ok = k > end and (after == 0x5F or chr(after).isalpha())
    elif word:
        ok = word not in _NOT_A_TYPE or word in (b"const", b"volatile", b"unsigned", b"signed")
    else:
        ok = before in b"*&)]"
    if ok and word not in (b"return", b"case", b"throw", b"else"):
        ok = after == 0x5F or chr(after).isalnum() or after in b"*&,);=[{:\r\n"
    else:
        ok = False
    return _blank_span(m.group(0), raw[end:end + 2]) if ok else m.group(0)


def _mid_call_macro(m: re.Match) -> bytes:
    """A calling-convention macro between a type and a name, blanked; a keyword in the type place, or nothing before
    it on its line, leaves it as it is."""
    raw, start = m.string, m.start()
    line_start = raw.rfind(b"\n", 0, start) + 1
    head = raw[line_start:start].strip()
    if not head or head.startswith(b"#"):
        return m.group(0)
    _, word = _word_before(raw, start)
    if word in _NOT_A_TYPE and word not in (b"const", b"volatile", b"unsigned", b"signed"):
        return m.group(0)
    return m.group(1) + b" " * len(m.group(2))


def _without_dead_code(raw: bytes) -> bytes:
    """The branch of every `#if 0` blanked with its conditional lines (an #else or #elif after it stays code: #elif
    becomes `#if  `), since dead code is often half a statement that breaks the parse around it."""
    out = []
    stack: list[str] = []  # per open conditional: "zero" in the dead branch, "zero_else" after it, "live"
    continued = False
    for line in raw.split(b"\n"):
        dead = "zero" in stack
        if continued:
            continued = line.rstrip(b"\r").endswith(b"\\")
            out.append(_NOT_CR.sub(b" ", line) if dead or hide_continuation else line)
            continue
        m = _DIRECTIVE.match(line)
        word = m.group(1) if m else b""
        hide = dead
        if word in (b"if", b"ifdef", b"ifndef"):
            if not dead and word == b"if" and _IF_ZERO.match(line):
                stack.append("zero")
                hide = True
            else:
                stack.append("live")
        elif word in (b"else", b"elif", b"elifdef", b"elifndef") and stack:
            if stack[-1] == "zero" and "zero" not in stack[:-1]:
                if word == b"else":
                    stack[-1] = "zero_else"
                    hide = True
                else:
                    stack[-1] = "live"
                    at = line.index(word)
                    line = line[:at] + word[2:] + b" " * 2 + line[at + len(word):]  # elif -> if, elifdef -> ifdef
                    hide = False
        elif word == b"endif" and stack:
            hide = dead or stack[-1] in ("zero", "zero_else")
            stack.pop()
        hide_continuation = hide
        if word:
            continued = line.rstrip(b"\r").endswith(b"\\")
        out.append(_NOT_CR.sub(b" ", line) if hide else line)
    return b"\n".join(out)


def _paren_assignments(raw: bytes | bytearray) -> list[tuple[int, int]]:
    """(position, byte) of each `=` that stands directly inside the parentheses of an expression, with what it
    becomes: `|` for an assignment, a space for the `=` of a compound one (a += b -> a +  b). An expression
    parenthesis opens after an operator, a `(`, `[`, `{`, `}`, `;`, `,`, `?`, `:` or return; one after a name, a
    keyword, `)`, `]` or `>` is a call, a parameter list, a condition or a cast and keeps its `=`. Comments, string
    and character literals and preprocessor lines are skipped."""
    out: list[tuple[int, int]] = []
    stack: list[bool] = []
    n = len(raw)
    i = 0
    line_start = True
    while i < n:
        c = raw[i]
        if c == 0x0A:
            line_start = True
            i += 1
            continue
        if line_start:
            if c in b" \t\r":
                i += 1
                continue
            line_start = False
            if c == 0x23:  # a preprocessor line, with its continuations
                while i < n:
                    j = raw.find(b"\n", i)
                    if j < 0:
                        i = n
                        break
                    if raw[i:j].rstrip(b"\r").endswith(b"\\"):
                        i = j + 1
                        continue
                    i = j
                    break
                continue
        nxt = raw[i + 1] if i + 1 < n else 0
        if c == 0x2F and nxt == 0x2F:
            j = raw.find(b"\n", i)
            i = n if j < 0 else j
            continue
        if c == 0x2F and nxt == 0x2A:
            j = raw.find(b"*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c == 0x22 and i > 0 and raw[i - 1] == 0x52:  # R"delim( ... )delim"
            k = raw.find(b"(", i)
            if 0 < k - i <= 17:
                end = raw.find(b")" + bytes(raw[i + 1:k]) + b"\"", k)
                i = n if end < 0 else end + k - i + 1
                continue
        if c == 0x22 or (c == 0x27 and not (i > 0 and chr(raw[i - 1]).isalnum() and chr(nxt).isalnum()
                                             and chr(raw[i - 1]) in "0123456789abcdefABCDEF")):
            j = i + 1
            while j < n and raw[j] != c and raw[j] != 0x0A:
                j += 2 if raw[j] == 0x5C else 1
            i = j + 1
            continue
        if c == 0x28:
            before, word = _word_before(raw, i)
            if word:
                stack.append(word in _EXPRESSION_WORDS)
            else:
                stack.append(before != -1 and before in b"(!&|=<?:,+-*/%^~;[{}")
        elif c in b"[{":
            stack.append(False)
        elif c in b")]}":
            if stack:
                stack.pop()
        elif c == 0x3D and stack and stack[-1]:
            if nxt == 0x3D:
                i += 2
                continue
            prev = raw[i - 1]
            if prev in b"<>":
                if i >= 2 and raw[i - 2] == prev:
                    out.append((i, 0x20))  # <<= and >>=
            elif prev in b"!=":
                pass
            elif prev in b"+-*/%&|^":
                out.append((i, 0x20))
            else:
                out.append((i, 0x7C))
        i += 1
    return out


def _blank_macro_type_arguments(raw: bytearray) -> None:
    """Each type that is a whole argument of a macro call (VALIDATE_SIZE(bool, 1), RWPLUGINOFFSET(T*, p, o)) becomes
    `0` and spaces, in place. A call whose name follows a type word is a declaration (void FOO(int)) and stays."""
    for m in reversed(list(_MACRO_CALL.finditer(raw))):
        if not _MACRO_NAME.fullmatch(m.group(1)):
            continue
        before, word = _word_before(raw, m.start())
        if word and word not in _EXPRESSION_WORDS:
            continue
        if before != -1 and before in b"*&":
            k = m.start() - 1
            while k >= 0 and raw[k] in b" \t*&":
                k -= 1
            _, word = _word_before(raw, k + 1)
            if word and word not in _EXPRESSION_WORDS:
                continue
        open_at = m.end() - 1
        close = _matching_close(raw, open_at)
        if close < 0:
            continue
        cuts, depth, j = [open_at], 0, open_at + 1
        while j < close:
            c = raw[j]
            if c in b"([{":
                depth += 1
            elif c in b")]}":
                depth -= 1
            elif c in b"\"'":
                q = j + 1
                while q < close and raw[q] != c:
                    q += 2 if raw[q] == 0x5C else 1
                j = q
            elif c == 0x2C and depth == 0:
                cuts.append(j)
            j += 1
        cuts.append(close)
        for a, b in reversed(list(zip(cuts, cuts[1:]))):
            arg = bytes(raw[a + 1:b])
            if not arg.strip() or not _TYPE_ARGUMENT.fullmatch(arg):
                continue
            s = a + 1 + (len(arg) - len(arg.lstrip()))
            e = b - (len(arg) - len(arg.rstrip()))
            raw[s:e] = b"0" + _blank_span(bytes(raw[s + 1:e]), bytes(raw[e:e + 2]))


def prepare(source: bytes, language: str) -> bytes:
    """The bytes to parse: for C and C++, the constructs the grammar rejects (class head macros, export macros at the
    head of a declaration, the cases listed above) replaced by spaces or by an equivalent of the same length (line
    ends kept), so every byte offset and line of the parse still points into the original source. Other languages
    are returned unchanged."""
    if language not in ("c", "cpp"):
        return source

    def blank(m: re.Match) -> bytes:
        head = m.group(0)
        cut = m.start(1) - m.start(0)
        return head[:cut] + re.sub(rb"[^\n]", b" ", head[cut:])

    def blank_export(m: re.Match) -> bytes:
        return m.group(1) + b" " * len(m.group(2))

    def blank_group(group: int):
        def sub(m: re.Match) -> bytes:
            whole, cut = m.group(0), m.start(group) - m.start(0)
            after = m.string[m.end(group):m.end(group) + 2]
            return whole[:cut] + _blank_span(m.group(group), after) + whole[cut + len(m.group(group)):]
        return sub

    def blank_all(m: re.Match) -> bytes:
        return _blank_span(m.group(0), m.string[m.end():m.end() + 2])

    def comments_in_define(m: re.Match) -> bytes:
        # only a define that goes on over lines; the comment becomes `0` and spaces, not spaces alone: a define
        # whose value is blank takes the next line as its value
        span = m.group(0)
        if b"/*" not in span or not re.search(rb"\\\r?\n", span):
            return span
        return _BLOCK_COMMENT.sub(lambda c: b"0" + _blank_span(c.group(0)[1:], c.string[c.end():c.end() + 2]), span)

    def zero_group(group: int):
        def sub(m: re.Match) -> bytes:
            whole, cut = m.group(0), m.start(group) - m.start(0)
            text = m.group(group)
            return whole[:cut] + b"0" + b" " * (len(text) - 1) + whole[cut + len(text):]
        return sub

    def as_name(group: int):
        def sub(m: re.Match) -> bytes:  # operator new[] -> operator_new__
            whole, cut = m.group(0), m.start(group) - m.start(0)
            text = re.sub(rb"[^\w\n]", b"_", m.group(group))
            return whole[:cut] + text + whole[cut + len(text):]
        return sub

    def empty_string(m: re.Match) -> bytes:
        if not _closes_string(m.string, m.start() - 1):  # a word inside a literal ("nop") stays
            return m.group(0)
        return m.group(1) + b'""' + b" " * (len(m.group(2)) - 2)

    def offsetof_path(m: re.Match) -> bytes:
        whole, cut = m.group(0), m.start(1) - m.start(0)
        return whole[:cut] + re.sub(rb"[.\[\]]", b"_", m.group(1)) + whole[cut + len(m.group(1)):]

    defines = _DEFINE_SPAN.sub(comments_in_define, source)
    raw = _INCLUDE_LINE.sub(blank_all, defines)
    if _IF_ZERO.search(raw):
        raw = _without_dead_code(raw)
    raw = _EXTERN_C_GUARD.sub(blank_group(2), raw)
    raw = _EXPORT_MACROS.sub(blank_export, _HEAD_MACROS.sub(blank, raw))
    raw = _DECLSPEC.sub(blank_all, raw)
    raw = _UNDERSCORE_ATTRIBUTE.sub(_attribute_macro, raw)
    raw = _ASM_BLOCK.sub(blank_all, raw)
    raw = _ASM_LINE.sub(blank_all, raw)
    raw = _CALL_MACROS.sub(blank_all, _CALL_KEYWORDS.sub(blank_all, raw))
    raw = _MSVC_INLINE.sub(blank_all, raw)
    raw = _DECL_HEAD_MACRO.sub(blank_group(2), raw)
    raw = _MID_CALL_MACRO.sub(_mid_call_macro, raw)
    raw = _POINTER_CALL_MACRO.sub(blank_group(2), raw)
    raw = _STRING_TAIL_MACRO.sub(empty_string, _STRING_JOINED_MACRO.sub(empty_string, raw))
    raw = _OFFSETOF_PATH.sub(offsetof_path, raw)
    raw = _CONST_MACRO.sub(lambda m: b"const", raw)
    raw = _UNNAMED_BITFIELD.sub(blank_group(2), raw)
    if language == "cpp":
        raw = _BITFIELD_INIT.sub(blank_group(2), raw)
        raw = _POINTER_PACK.sub(blank_all, raw)
        raw = _INLINE_FRIEND.sub(blank_all, raw)
        raw = _PURE_DESTRUCTOR.sub(blank_group(2), raw)
        raw = _ANONYMOUS_ENUM_BASE.sub(blank_group(1), raw)
        raw = _QUALIFIED_MEMBER_CALL.sub(lambda m: b"+" + b" " * (len(m.group(1)) - 1), raw)
        raw = _MEMBER_POINTER.sub(blank_group(2), raw)
        raw = _MEMBER_POINTER_DECL.sub(blank_group(2), raw)
        raw = _BRACED_DEFAULT.sub(zero_group(2), raw)
        raw = _OPERATOR_ARGUMENT.sub(as_name(2), raw)
        raw = _OPERATOR_CALL.sub(as_name(2), raw)
        raw = _NEW_QUALIFIER.sub(blank_group(2), _NEW_POINTER_ARRAY.sub(blank_group(2), raw))
    buf = bytearray(raw)
    if language == "cpp" and _PAREN_ASSIGN_HINT.search(raw):
        for at, byte in _paren_assignments(raw):
            buf[at] = byte
    if _ABSTRACT_FUNCTION.search(raw):
        _blank_type_arguments(buf)
    if _TYPE_ARGUMENT_HINT.search(buf):
        _blank_macro_type_arguments(buf)
    # a #define is the parser's opaque text: every repair above is undone inside it (#define WINAPI __stdcall stays a
    # macro named WINAPI, and no value goes blank), only its comments stay replaced
    for m in _DEFINE_SPAN.finditer(defines):
        buf[m.start():m.end()] = m.group(0)
    return bytes(buf)


_DIRECTIVE = re.compile(rb"[ \t]*#[ \t]*([a-z]+)")
_HAS_ELSE = re.compile(rb"^[ \t]*#[ \t]*(?:else|elif)", re.M)
_NOT_CR = re.compile(rb"[^\r]")


_CONDITIONALS = {b"if", b"ifdef", b"ifndef", b"elif", b"elifdef", b"elifndef", b"else", b"endif"}


def first_branches(source: bytes) -> bytes:
    """C or C++ source as one configuration a compiler could see: only the first branch of every #if, #ifdef and
    #ifndef kept, and the conditional lines themselves (with their backslash continuations) blanked as well, since
    tree-sitter takes no directive inside an expression. Blanked bytes become spaces (line ends kept), so offsets
    and lines stay; braces then balance even where each branch opens its own."""
    out = []
    stack: list[bool] = []  # one entry per open conditional: True once its first branch has ended
    continued = False  # the line before was a conditional line ending in a backslash
    for line in source.split(b"\n"):
        if continued:
            continued = line.rstrip(b"\r").endswith(b"\\")
            out.append(_NOT_CR.sub(b" ", line))
            continue
        m = _DIRECTIVE.match(line)
        word = m.group(1) if m else b""
        hidden = any(stack)
        if word in _CONDITIONALS:
            if word in (b"if", b"ifdef", b"ifndef"):
                stack.append(False)
            elif word == b"endif":
                if stack:
                    stack.pop()
            elif stack:
                stack[-1] = True
            hidden = True
            continued = line.rstrip(b"\r").endswith(b"\\")
        out.append(_NOT_CR.sub(b" ", line) if hidden else line)
    return b"\n".join(out)


_CONDITIONAL_LINE = re.compile(rb"^[ \t]*#[ \t]*(?:if|ifdef|ifndef|elif|else|endif)\b", re.M)


def all_branches(source: bytes) -> bytes:
    """C or C++ source with every conditional line (#if ... #endif, with its backslash continuations) blanked and
    the code of every branch kept: an `else` inside an #ifdef whose block follows the #endif reads as one statement."""
    out = []
    continued = False
    for line in source.split(b"\n"):
        if continued:
            continued = line.rstrip(b"\r").endswith(b"\\")
            out.append(_NOT_CR.sub(b" ", line))
            continue
        m = _DIRECTIVE.match(line)
        if m and m.group(1) in _CONDITIONALS:
            continued = line.rstrip(b"\r").endswith(b"\\")
            line = _NOT_CR.sub(b" ", line)
        out.append(line)
    return b"\n".join(out)


def parse(parser: Any, source: bytes, language: str) -> Any:
    """The tree of a file: source after prepare(), repaired where the parse breaks (_repaired). A C or C++ file whose
    parse still has errors is parsed again with the conditional lines blanked and every branch kept (all_branches)
    and, when it holds #else or #elif, with only the first branch of every conditional (first_branches), since
    tree-sitter reads every branch and two branches that each open a brace break the whole function around them;
    the parse with the fewest errors wins, the earlier one on a tie. A clean parse keeps every branch, so names in
    #else branches stay visible."""
    raw = prepare(source, language)
    tree = parser.parse(raw)
    if language not in ("c", "cpp") or not tree.root_node.has_error:
        return tree
    raw, tree = _repaired(parser, raw, tree)
    if not tree.root_node.has_error:
        return tree
    best, best_count = tree, len(error_lines(tree, 1000))
    alternatives = []
    if _CONDITIONAL_LINE.search(raw):
        alternatives.append(all_branches)
    if _HAS_ELSE.search(raw):
        alternatives.append(first_branches)
    for make in alternatives:
        alt = make(raw)
        _, alt_tree = _repaired(parser, alt, parser.parse(alt))
        count = len(error_lines(alt_tree, 1000)) if alt_tree.root_node.has_error else 0
        if count < best_count:
            best, best_count = alt_tree, count
        if not count:
            break
    return best


_MACRO_STATEMENT = re.compile(rb"[ \t]*([A-Z][A-Z0-9_]*)[ \t]*\(")
_STATEMENT_TAIL = re.compile(rb"[ \t]*;?[ \t]*(?://[^\n]*|/\*[^\n]*?\*/[ \t]*)?\r?(?:\n|$)")


def _broken_spots(tree: Any) -> list[Any]:
    """The innermost ERROR nodes and the MISSING nodes of a tree."""
    out = []
    stack = [tree.root_node]
    while stack:
        n = stack.pop()
        inner = [c for c in n.children if c.has_error or c.is_missing or c.type == "ERROR"]
        if n.is_missing or (n.type == "ERROR" and not inner):
            out.append(n)
            continue
        stack.extend(inner)
    return out


def _macro_statement_at(raw: bytes, line_start: int) -> tuple[int, int] | None:
    """(start, end) of a macro call that is the whole statement of the line at line_start (VALIDATE_SIZE(S, 1);,
    RW_TEST_MAIN(Body) without `;`), its arguments over more lines allowed; None for any other line."""
    m = _MACRO_STATEMENT.match(raw, line_start)
    if not m or not _MACRO_NAME.fullmatch(m.group(1)):
        return None
    close = _matching_close(raw, m.end() - 1)
    if close < 0:
        return None
    tail = _STATEMENT_TAIL.match(raw, close + 1)
    if not tail:
        return None
    end = close + 1
    semi = raw.find(b";", end, tail.end())
    if semi >= 0 and raw[end:semi].strip() == b"":
        end = semi + 1
    return m.start(1), end


def _repaired(parser: Any, raw: bytes, tree: Any) -> tuple[bytes, Any]:
    """Source and tree again with what the parse rejected blanked, in up to three rounds: a `;` right after a closing
    brace (`};` after a function body or a namespace, which C++ allows and the grammar does not; the parse marks it
    as an error node, or at the end of a file puts a missing name in front of it), and a macro call standing as a
    whole statement on the line where the parse broke or on the line before it (a macro in a class body, or one at
    the end of a file without `;`). Unchanged when there is none."""
    for _ in range(3):
        if not tree.root_node.has_error:
            break
        spans: set[tuple[int, int]] = set()
        for n in _broken_spots(tree):
            at = n.start_byte
            if at < len(raw) and raw[at] == 0x3B and (n.is_missing or n.end_byte - at == 1):
                i = at - 1
                while i >= 0 and raw[i] in b" \t\r\n":
                    i -= 1
                if i >= 0 and raw[i] == 0x7D:
                    spans.add((at, at + 1))
                    continue
            line_start = raw.rfind(b"\n", 0, min(at, len(raw))) + 1
            starts = [line_start]
            prev = line_start - 1
            while prev > 0:
                prev_start = raw.rfind(b"\n", 0, prev) + 1
                if raw[prev_start:prev].strip():
                    starts.append(prev_start)
                    break
                prev = prev_start - 1
            for s in starts:
                found = _macro_statement_at(raw, s)
                if found:
                    spans.add(found)
                    break
        if not spans:
            break
        buf = bytearray(raw)
        for s, e in spans:
            buf[s:e] = _blank_span(bytes(buf[s:e]), bytes(buf[e:e + 2]))
        raw = bytes(buf)
        tree = parser.parse(raw)
    return raw, tree


def error_lines(tree: Any, limit: int = 10) -> list[int]:
    """1-based start lines of the innermost ERROR nodes (those holding no other error) and of the MISSING nodes of a
    tree, at most limit, in source order: where the parse broke, so symbols near them may be missing or misplaced. An
    outer ERROR node can wrap half a file; its innermost ones sit at the token that broke."""
    out: list[int] = []
    stack = [tree.root_node]
    while stack and len(out) < limit:
        n = stack.pop()
        inner = [c for c in n.children if c.has_error or c.is_missing or c.type == "ERROR"]
        if n.is_missing or (n.type == "ERROR" and not inner):
            line = n.start_point[0] + 1
            if line not in out:
                out.append(line)
            continue
        stack.extend(reversed(inner))
    return out


def _inner_declarator(node: Any) -> Any | None:
    nxt = node.child_by_field_name("declarator")
    if nxt is None:
        nxt = next((c for c in node.named_children if c.type.endswith("declarator")
                    or c.type in ("identifier", "field_identifier", "qualified_identifier", "destructor_name",
                                  "operator_name", "template_function")), None)
    return nxt


def _function_declarator(node: Any) -> Any | None:
    """The function_declarator in the declarator chain of a definition or declaration, if any."""
    d = node.child_by_field_name("declarator")
    while d is not None:
        if d.type == "function_declarator":
            return d
        if d.type not in _DECLARATOR_STEPS:
            return None
        d = _inner_declarator(d)
    return None


def _plain_name(node: Any) -> str:
    if node.type == "operator_name":
        text = " ".join(_text(node).split())
        if text.startswith("operator ") and not text[9:10].isalpha():
            text = "operator" + text[9:]
        return text
    if node.type in ("template_function", "template_type"):
        inner = node.child_by_field_name("name")
        return _text(inner) if inner is not None else _text(node)
    return _text(node)


def _declarator_name(declarator: Any) -> tuple[str, list[str]]:
    """(name, scope parts) of a function declarator: engine::core::Player::ProcessInput -> ProcessInput, [engine, core, Player]."""
    d = declarator.child_by_field_name("declarator")
    if d is None:
        return "", []
    scope: list[str] = []
    while d is not None and d.type == "qualified_identifier":
        s = d.child_by_field_name("scope")
        if s is not None:
            scope.append(_plain_name(s))
        d = d.child_by_field_name("name")
    if d is None:
        return "", scope
    if d.type in ("identifier", "field_identifier", "destructor_name", "operator_name", "template_function",
                  "type_identifier"):
        return _plain_name(d), scope
    return "", scope


def _field_names(node: Any) -> list[str]:
    names = []
    for d in node.children_by_field_name("declarator"):
        while d is not None and d.type in _DECLARATOR_STEPS:
            d = _inner_declarator(d)
        if d is not None and d.type in ("field_identifier", "identifier"):
            names.append(_text(d))
    return names


def _bases(node: Any) -> list[str]:
    """Plain names of the base classes in a class or struct head: `: public engine::Base<int>, Other` -> [Base, Other]."""
    clause = next((c for c in node.named_children if c.type == "base_class_clause"), None)
    if clause is None:
        return []
    names = []
    for c in clause.named_children:
        while c is not None and c.type == "qualified_identifier":
            c = c.child_by_field_name("name")
        if c is not None and c.type in ("type_identifier", "template_type"):
            names.append(_plain_name(c))
    return names


def _cpp_visit(node: Any, source: bytes, prefix: list[str], out: list[Symbol], in_class: bool, members: bool) -> None:
    t = node.type
    if t in _CPP_TRANSPARENT or (t == "field_declaration_list" and in_class):
        for child in node.named_children:
            _cpp_visit(child, source, prefix, out, in_class, members)
        return

    if t == "namespace_definition":
        body = node.child_by_field_name("body")
        name_node = node.child_by_field_name("name")
        if name_node is None:
            if body is not None:
                _cpp_visit(body, source, prefix, out, False, members)
            return
        parts = [p for p in _text(name_node).replace(" ", "").split("::") if p]
        sym = _place(Symbol(parts[-1], "/".join(prefix + parts), "namespace", node.start_point[0] + 1,
                            _end_line(node), sig=_sig(source, node, body)), node)
        out.append(sym)
        if body is not None:
            for child in body.named_children:
                _cpp_visit(child, source, prefix + parts, sym.children, False, members)
        return

    if t in _CPP_SCOPES:
        name_node = node.child_by_field_name("name")
        body = node.child_by_field_name("body")
        if name_node is None or body is None:
            return
        name = _plain_name(name_node).split("::")[-1]
        top = _template_top(node)
        sym = _place(Symbol(name, "/".join(prefix + [name]), _CPP_SCOPES[t], top.start_point[0] + 1,
                            _end_line(node), sig=_sig(source, node, body), bases=_bases(node)), top)
        _place_end(sym, node)
        out.append(sym)
        if t == "enum_specifier":
            if members:
                for e in body.named_children:
                    e_name = e.child_by_field_name("name")
                    if e.type == "enumerator" and e_name is not None:
                        sym.children.append(_place(Symbol(_text(e_name), sym.name_path + "/" + _text(e_name),
                                                          "enumerator", e.start_point[0] + 1, _end_line(e)), e))
        else:
            for child in body.named_children:
                _cpp_visit(child, source, prefix + [name], sym.children, True, members)
        return

    if t == "friend_declaration":
        # a friend defined in the class body is a free function found through its class; a friend that is only
        # declared (a function or a class) names something that lives elsewhere and gives no symbol
        for child in node.named_children:
            if child.type == "function_definition":
                _cpp_visit(child, source, prefix, out, False, members)
        return

    if t == "function_definition":
        fd = _function_declarator(node)
        if fd is None:
            return
        name, scope = _declarator_name(fd)
        if not name:
            return
        kind = "method" if in_class and not scope else "function"
        top = _template_top(node)
        out.append(_place_end(_place(Symbol(name, "/".join(prefix + scope + [name]), kind, top.start_point[0] + 1,
                                            _end_line(node), qualifier="::".join(scope),
                                            sig=_sig(source, node, node.child_by_field_name("body"))), top), node))
        return

    if t in ("declaration", "field_declaration"):
        fd = _function_declarator(node)
        if fd is not None:
            name, scope = _declarator_name(fd)
            if name:
                kind = "method_decl" if in_class else "prototype"
                top = _template_top(node)
                out.append(_place_end(_place(Symbol(name, "/".join(prefix + scope + [name]), kind,
                                                    top.start_point[0] + 1, _end_line(node), qualifier="::".join(scope),
                                                    sig=_sig(source, node, None)), top), node))
            return
        type_node = node.child_by_field_name("type")
        if type_node is not None and type_node.type in _CPP_SCOPES:
            _cpp_visit(type_node, source, prefix, out, in_class, members)
        if in_class and members and t == "field_declaration":
            for name in _field_names(node):
                out.append(_place(Symbol(name, "/".join(prefix + [name]), "field", node.start_point[0] + 1,
                                         _end_line(node), sig=_sig(source, node, None)), node))
        return

    if t == "type_definition":
        type_node = node.child_by_field_name("type")
        if type_node is not None and type_node.type in _CPP_SCOPES:
            _cpp_visit(type_node, source, prefix, out, in_class, members)
        return

    if t in ("preproc_def", "preproc_function_def"):
        name_node = node.child_by_field_name("name")
        if name_node is not None:
            out.append(_place(Symbol(_text(name_node), "/".join(prefix + [_text(name_node)]), "macro",
                                     node.start_point[0] + 1, _end_line(node), sig=_sig(source, node, None)), node))
        return


def _walk(node: Any):
    """Every node of a subtree in source order (pre-order, explicit stack)."""
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children))


def node_at(tree: Any, line: int, node_type: str) -> Any | None:
    """The first node of node_type that starts on the 1-based line."""
    for n in _walk(tree.root_node):
        if n.type == node_type and n.start_point[0] + 1 == line:
            return n
    return None


def _callee_name(fn: Any) -> str:
    while fn is not None and fn.type == "qualified_identifier":
        fn = fn.child_by_field_name("name")
    if fn is None:
        return ""
    if fn.type == "field_expression":
        fn = fn.child_by_field_name("field")
        return _text(fn) if fn is not None else ""
    if fn.type == "template_function":
        return _plain_name(fn)
    if fn.type in ("identifier", "field_identifier"):
        return _text(fn)
    return ""


def calls(node: Any) -> list[tuple[str, int]]:
    """(called name, 1-based line) of every call in a C or C++ subtree, in source order."""
    return [(name, line) for name, line, _ in scoped_calls(node)]


def _callee_scope(fn: Any) -> str:
    """The last scope a qualified callee names: Body::ProcessInput -> Body, a::b::C::G -> C,
    Base<int>::H -> Base, ::I and unqualified callees -> ''."""
    scope = ""
    while fn is not None and fn.type == "qualified_identifier":
        s = fn.child_by_field_name("scope")
        if s is not None:
            scope = _plain_name(s)
        fn = fn.child_by_field_name("name")
    return scope


def scoped_calls(node: Any) -> list[tuple[str, int, str]]:
    """(called name, 1-based line, scope) of every call in a C or C++ subtree, in source order; scope is the class or
    namespace a qualified call names (Body::ProcessInput() -> Body), else ''."""
    out = []
    for n in _walk(node):
        if n.type == "call_expression":
            fn = n.child_by_field_name("function")
            name = _callee_name(fn)
            if name:
                out.append((name, n.start_point[0] + 1, _callee_scope(fn)))
    return out


_NAME_NODES = {"identifier", "field_identifier", "type_identifier", "namespace_identifier", "property_identifier"}
# the member side of a member access (C/C++ obj.f, Python obj.f, JS obj.f) by node type and field, and the call nodes
_MEMBER_PARENTS = {"field_expression": "field", "attribute": "attribute", "member_expression": "property"}
_CALL_PARENTS = {"call_expression", "call"}
# languages whose names can be used from each other's files (headers parse as C++; TypeScript imports JavaScript)
_FAMILIES = {"c": "c", "cpp": "c", "javascript": "js", "typescript": "js", "tsx": "js"}


def language_family(language: str) -> str:
    """The family of a graph language: the files a symbol of that language can be used from."""
    return _FAMILIES.get(language, language)


# Families whose names are module scoped (fork addition): another file uses a name of a module only
# through that module (an import, a require, a load by path), so in a file that never names the module a plain name is
# that file's own name. C and C++ share one name space across files and stay out of this rule.
_MODULE_SCOPED = {"python", "js"}


def _module_names(rel: str) -> list[str]:
    parts = rel.replace("\\", "/").split("/")
    stem = parts[-1].rsplit(".", 1)[0]
    if stem in ("index", "__init__") and len(parts) > 1:
        return [parts[-2]]  # a package or folder module is imported by its folder name
    return [stem]


def module_name(rel: str) -> str:
    """The name other files import file rel by: its stem, or its folder for an __init__ or index module."""
    return _module_names(rel)[0]


def foreign_module_site(language: str, home: str, rel: str, kind: str, member_of_type: bool, text: str) -> bool:
    """True when a name site in file rel (whose text is text) looks like it cannot use a symbol of file home: in a
    module scoped language, a file that never names home's module. A member's obj.name site, and a file inside the
    folder of an __init__ or index module (from . import name, './index'), are never foreign. This is a label for the
    reader, never a reason to leave a site out (relative imports, star re-exports, pytest fixtures,
    browser globals and path aliases use a name without naming its module)."""
    if language_family(language) not in _MODULE_SCOPED or rel == home:
        return False
    if member_of_type and kind == "member":
        return False
    parts = home.replace("\\", "/").split("/")
    if parts[-1].rsplit(".", 1)[0] in ("index", "__init__") and \
            rel.replace("\\", "/").startswith("/".join(parts[:-1]) + "/"):
        return False
    return not any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(n)}(?![A-Za-z0-9_])", text) for n in _module_names(home))


def site_lines(sites: list[tuple], foreign: set[tuple[str, int, int]], module: str) -> list[str]:
    """One "rel:line:col kind [in name path]: text" line per site (rel, line, col, kind, enclosing, text); a site in
    foreign carries a mark that its file never names the module."""
    mark = f"  [file never names module {module}]"
    return [f"{r}:{n}:{c} {k}{' in ' + e if e else ''}: {t}{mark if (r, n, c) in foreign else ''}"
            for r, n, c, k, e, t in sites]


def _site_kind(node: Any) -> str:
    parent = node.parent
    if parent is not None and parent.type == "template_function":
        node, parent = parent, parent.parent
    if parent is None:
        return "plain"
    if parent.type == "qualified_identifier":
        return "qualified"
    field = _MEMBER_PARENTS.get(parent.type)
    if field:
        side = parent.child_by_field_name(field)
        return "member" if side is not None and side.start_byte == node.start_byte else "plain"
    if parent.type in _CALL_PARENTS:
        fn = parent.child_by_field_name("function")
        return "call" if fn is not None and fn.start_byte == node.start_byte else "plain"
    return "plain"


def references(tree: Any, source: bytes, name: str) -> list[tuple[int, int, str]]:
    """(1-based line, 0-based character column, site kind) of every name token equal to name. Comments and string
    literals hold no name tokens in the tree, so they never match. Site kind: call, qualified (A::name), member
    (obj.name, ptr->name) or plain."""
    target = name.encode("utf-8")
    line_starts = [0]
    for i, byte in enumerate(source):
        if byte == 0x0A:
            line_starts.append(i + 1)
    out = []
    for n in _walk(tree.root_node):
        if n.type in _NAME_NODES and source[n.start_byte:n.end_byte] == target:
            row = n.start_point[0]
            column = len(source[line_starts[row]:n.start_byte].decode("utf-8", "replace"))
            out.append((row + 1, column, _site_kind(n)))
    return out


_DEFINITIONS = ("function", "method")


def calls_by_definition(tree: Any, symbols_: list[Symbol]) -> list[tuple[Symbol, list[tuple[str, int, str]]]]:
    """Every function or method definition with the calls inside it as (name, line, scope), each call given to the
    innermost definition whose lines hold it; calls outside any definition (file-scope initialisers) are left out. One
    sweep over the definitions in start order with a stack of open ones, since definitions nest or stand apart."""
    defs = sorted((s for s in flatten(symbols_) if s.kind in _DEFINITIONS), key=lambda s: (s.start_line, -s.end_line))
    found = sorted(scoped_calls(tree.root_node), key=lambda c: c[1])
    per: dict[int, list[tuple[str, int, str]]] = {}
    stack: list[Symbol] = []
    i = 0
    for name, line, scope in found:
        while i < len(defs) and defs[i].start_line <= line:
            while stack and stack[-1].end_line < defs[i].start_line:
                stack.pop()
            stack.append(defs[i])
            i += 1
        while stack and stack[-1].end_line < line:
            stack.pop()
        if stack:
            per.setdefault(id(stack[-1]), []).append((name, line, scope))
    return [(s, per[id(s)]) for s in defs if id(s) in per]


def enclosing(symbols_: list[Symbol], line: int) -> Symbol | None:
    """The innermost symbol whose lines hold the 1-based line."""
    best = None
    for sym in flatten(symbols_):
        if sym.start_line <= line <= sym.end_line:
            if best is None or sym.end_line - sym.start_line <= best.end_line - best.start_line:
                best = sym
    return best


# ---------------------------------------------------------------------------
# Text edits: lines are 1-based, columns 0-based characters; only a line feed ends a line (as in chunker.py). Each
# line keeps its own ending (a CRLF line stays CRLF, an LF line stays LF, also in a file that mixes
# them), new lines take the ending most lines of the file have, and the file keeps its final newline or its lack.
# ---------------------------------------------------------------------------


def _split(text: str) -> tuple[list[str], str, bool]:
    """(lines, each with its "\\r" when it ended with CRLF; the ending for new lines; final newline)."""
    crlf = text.count("\r\n")
    eol = "\r\n" if crlf > text.count("\n") - crlf else "\n"
    lines = text.split("\n")
    final = bool(lines) and lines[-1] == ""
    if final:
        lines.pop()
    return lines, eol, final


def _join(lines: list[str], eol: str, final: bool) -> str:
    text = "\n".join(lines)
    if final and lines:
        return text + "\n"
    return text[:-1] if text.endswith("\r") else text  # a last line without a newline keeps no lone CR


def _body_lines(body: str, eol: str = "\n") -> list[str]:
    lines = body.replace("\r\n", "\n").split("\n")
    if len(lines) > 1 and lines[-1] == "":
        lines.pop()
    return [line + "\r" for line in lines] if eol == "\r\n" else lines


def replace_lines(text: str, start: int, end: int, body: str) -> str:
    """Lines start..end replaced by body."""
    lines, eol, final = _split(text)
    lines[start - 1:end] = _body_lines(body, eol)
    return _join(lines, eol, final)


def insert_lines(text: str, line: int, body: str, after: bool) -> str:
    """body inserted before or after the 1-based line; inserting after the last line ends the file with a newline."""
    lines, eol, final = _split(text)
    at = line if after else line - 1
    if after and line >= len(lines):
        if not final and lines and eol == "\r\n" and not lines[-1].endswith("\r"):
            lines[-1] += "\r"  # the old last line gets the file's ending before the new lines
        final = True
    lines[at:at] = _body_lines(body, eol)
    return _join(lines, eol, final)


def rename_sites(text: str, sites: list[tuple[int, int]], old: str, new: str) -> str:
    """old replaced by new at every (line, column) site; a site that does not hold old raises ValueError."""
    lines, eol, final = _split(text)
    for line, column in sites:
        if not (1 <= line <= len(lines)) or lines[line - 1][column:column + len(old)] != old:
            raise ValueError(f"site {line}:{column} does not hold {old}")
    for line, column in sorted(set(sites), reverse=True):
        row = lines[line - 1]
        lines[line - 1] = row[:column] + new + row[column + len(old):]
    return _join(lines, eol, final)


def delete_lines(text: str, start: int, end: int) -> str:
    """Lines start..end removed; when blank lines stood on both sides of them, the longer of the two blank runs is
    what stays (two blank lines between Python functions stay two, one between C++ functions stays one); at the start
    or the end of the file the blank run left there goes."""
    lines, eol, final = _split(text)
    del lines[start - 1:end]
    at = start - 1
    before = after = 0
    while at - before > 0 and not lines[at - before - 1].strip():
        before += 1
    while at + after < len(lines) and not lines[at + after].strip():
        after += 1
    if at + after == len(lines):
        del lines[at - before:]  # the end of the file: no blank lines left after the last one
    elif at == 0:
        del lines[:after]  # the start of the file
    elif before and after:
        del lines[at:at + min(before, after)]
    if not lines:
        final = False
    return _join(lines, eol, final)


def _code_line(line: str) -> bool:
    s = line.strip()
    return bool(s) and not s.startswith("#")


def shared_lines(text: str, sym: Symbol) -> str:
    """Why replacing or removing the whole lines of sym would break other code: another declaration
    on its first or last line (typedef struct S {} S_t;, struct P {} g_p;, void f() {} void g() {}); "" when its lines
    are its own. A `;` or `,` after the symbol and a comment are not other code."""
    lines = [line.rstrip("\r") for line in text.split("\n")]
    if not (1 <= sym.start_line <= sym.end_line <= len(lines)):
        return f"lines {sym.start_line}-{sym.end_line} are outside the file"
    before = lines[sym.start_line - 1].encode("utf-8")[:sym.start_col].decode("utf-8", "replace").strip()
    if before:
        return f"line {sym.start_line} holds other code before {sym.name}: {before[:80]}"
    if sym.end_col >= 0:
        after = lines[sym.end_line - 1].encode("utf-8")[sym.end_col:].decode("utf-8", "replace").strip()
        after = after.lstrip(";,").strip()
        if after and not after.startswith(("//", "/*", "#")):
            return f"line {sym.end_line} holds other code after {sym.name}: {after[:80]}"
    return ""


def delete_refusal(text: str, sym: Symbol, language: str) -> str:
    """Why removing the whole lines of sym would break other code: shared_lines, or, in Python, the only statement of
    a block (the block would be left empty, a SyntaxError). "" when it can go."""
    shared = shared_lines(text, sym)
    if shared:
        return shared
    lines = [line.rstrip("\r") for line in text.split("\n")]
    if language_family(language) == "python":
        first = lines[sym.start_line - 1]
        indent = len(first) - len(first.lstrip())
        if indent:
            prev = next((n for n in range(sym.start_line - 1, 0, -1) if _code_line(lines[n - 1])), 0)
            nxt = next((n for n in range(sym.end_line + 1, len(lines) + 1) if _code_line(lines[n - 1])), 0)
            head = lines[prev - 1] if prev else ""
            opens = prev and len(head) - len(head.lstrip()) < indent and head.split("#")[0].rstrip().endswith(":")
            closes = not nxt or len(lines[nxt - 1]) - len(lines[nxt - 1].lstrip()) < indent
            if opens and closes:
                return (f"{sym.name} is the only statement of the block that starts at line {prev}; the block would be "
                        f"left empty")
    return ""


def pick_symbol(flat: list[Symbol], pattern: str, line: int = 0) -> Symbol:
    """The one symbol of a file whose name path matches pattern (and that starts at line, when line is given);
    ValueError naming the matches when there is none or more than one."""
    found = [s for s in flat if match_name_path(s.name_path, pattern)]
    if not found:
        raise ValueError(f"no symbol matches {pattern}")
    listed = "; ".join(f"{s.name_path} {s.kind} {s.start_line}-{s.end_line}" for s in found[:20])
    if line:
        at = [s for s in found if s.start_line == line]
        if len(at) == 1:
            return at[0]
        if not at:
            raise ValueError(f"{len(found)} symbols match {pattern}, none of them starts at line {line}: {listed}")
        found = at
    if len(found) > 1:
        raise ValueError(f"{len(found)} symbols match {pattern}: {listed}; pass a longer name path or the start line")
    return found[0]


def uses_outside(sites: list[tuple], rel: str, sym: Symbol, twins: dict[str, list[Symbol]]) -> list[tuple]:
    """The sites (file, line, column, ...) that use a symbol from outside it: a site inside its own lines in file rel
    is its own (its name, a recursive call), and so is the first site inside each twin (another declaration or
    definition with the same name path, by file), the twin's declared name; every other site is a use."""
    own_names = set()
    for f, syms in twins.items():
        for t in syms:
            if f == rel and t.start_line == sym.start_line and t.end_line == sym.end_line:
                continue
            inside = sorted(s[:3] for s in sites if s[0] == f and t.start_line <= s[1] <= t.end_line)
            if inside:
                own_names.add(inside[0])
    return [s for s in sites
            if not (s[0] == rel and sym.start_line <= s[1] <= sym.end_line) and s[:3] not in own_names]


# ---------------------------------------------------------------------------
# PROC/FUNC script (.sc, .sch): no grammar, routines by line (sc_chunk.routine_ranges)
# ---------------------------------------------------------------------------


def _sc_chunk():
    try:
        from . import sc_chunk  # inside the vecgrep package
    except ImportError:  # loaded by path (tests): load the sibling file the same way
        import importlib.util
        import sys
        from pathlib import Path

        name = "codenav_sc_chunk_sibling"
        sc_chunk = sys.modules.get(name)
        if sc_chunk is None:
            spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("sc_chunk.py"))
            sc_chunk = importlib.util.module_from_spec(spec)
            sys.modules[name] = sc_chunk
            spec.loader.exec_module(sc_chunk)
    return sc_chunk


_SC_HEAD = re.compile(r"^\s*(?:DEBUGONLY\s+)?(PROC|FUNC|SCRIPT|STRUCT|ENUM)\b(.*)$")
_SC_CALLED = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_SC_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def sc_symbols(lines: list[str]) -> list[Symbol]:
    """PROC, FUNC, SCRIPT, STRUCT and ENUM blocks of a script file as top-level symbols."""
    out = []
    for start, end in _sc_chunk().routine_ranges(lines):
        head = _SC_HEAD.match(lines[start - 1])
        if not head:
            continue
        keyword, rest = head.group(1), head.group(2)
        if keyword in ("PROC", "FUNC"):
            called = _SC_CALLED.search(rest)
            name = called.group(1) if called else ""
        elif keyword == "SCRIPT":
            name = "SCRIPT"
        else:
            ident = _SC_IDENT.search(rest)
            name = ident.group(0) if ident else ""
        if name:
            sig = " ".join(lines[start - 1].split())[:_MAX_SIG]
            out.append(Symbol(name, name, keyword.lower(), start, end, sig=sig))
    return out


def sc_calls(lines: list[str], start: int, end: int, known: set[str] | None) -> list[tuple[str, int]]:
    """(name, line) of every `NAME(` on lines start+1..end whose NAME is a known routine (every NAME when known is
    None, for the graph, which keeps only names it can resolve); the head line is skipped."""
    out = []
    for number in range(start + 1, end + 1):
        line = lines[number - 1]
        cut = line.find("//")
        if cut >= 0:
            line = line[:cut]
        for m in _SC_CALLED.finditer(line):
            if known is None or m.group(1) in known:
                out.append((m.group(1), number))
    return out


# ---------------------------------------------------------------------------
# Other tree-sitter languages: the declaration table of graph.py
# ---------------------------------------------------------------------------


def _generic_name(node: Any) -> str:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _text(name_node)
    for child in node.children:
        if child.type == "identifier":
            return _text(child)
    return ""


def _generic_visit(node: Any, source: bytes, decl_types: dict[str, str], prefix: list[str], out: list[Symbol],
                   parent_kind: str) -> None:
    for child in node.named_children:
        kind = decl_types.get(child.type)
        if not kind:
            _generic_visit(child, source, decl_types, prefix, out, parent_kind)
            continue
        span = child
        if kind == "decorated":
            inner = next((c for c in child.named_children if decl_types.get(c.type) not in (None, "decorated")), None)
            if inner is None:
                continue
            child, kind = inner, decl_types[inner.type]
        name = _generic_name(child)
        if not name:
            _generic_visit(child, source, decl_types, prefix, out, parent_kind)
            continue
        if kind == "function" and parent_kind == "class":
            kind = "method"
        body = child.child_by_field_name("body")
        sym = _place(Symbol(name, "/".join(prefix + [name]), kind, span.start_point[0] + 1, _end_line(span),
                            sig=_sig(source, span, body)), span)
        out.append(sym)
        _generic_visit(child, source, decl_types, prefix + [name], sym.children, kind)


# ---------------------------------------------------------------------------
# C# (fork addition): symbols with what a call needs to find them, and the calls
# ---------------------------------------------------------------------------
# A name path leaves the namespace out (Repository/AddNewItem), but the namespace is part of who a class is: one
# server code base had about 90 classes named Repository. So a node carries its namespace, and a file gives its using lines.

_CS_NAMESPACES = {"namespace_declaration", "file_scoped_namespace_declaration"}
# no type or method is declared inside these (a local function belongs to its method)
_CS_CLOSED = {"block", "arrow_expression_clause", "equals_value_clause", "argument_list", "attribute_list",
              "accessor_list"}
_CS_TYPES = {"class", "struct", "interface"}
# nodes that declare one variable, with its name and (when written) its type in fields
_CS_VARIABLES = {"parameter", "parameter_list", "declaration_pattern", "recursive_pattern", "var_pattern",
                 "declaration_expression", "catch_declaration", "from_clause"}
_CS_SEEN = _CS_VARIABLES | {"variable_declaration", "local_function_statement", "for_each_statement",
                            "invocation_expression", "object_creation_expression", "constructor_initializer"}
_CS_COMMENT_OR_STRING = re.compile(r'//[^\n]*|/\*.*?\*/|"[^"\n]*"', re.S)
_CS_BRACKETS = re.compile(r"\([^()]*\)|<[^<>]*>|\[[^\[\]]*\]")
_CS_BASE = re.compile(r"(?:global::)?[\w.]+")


@dataclass
class CsFile:
    """What the graph takes from one C# file. A call is (name, how, what, number of arguments); how it is written:
    plain f(); this, base: this.f(), base.f(); typed: on an object of the written type `what`; path: on the dotted name
    `what` that is no variable of the file (a class, or a member declared elsewhere); object: on an object of unknown
    type; new: the constructor of the type `what` ("this" and "base" for the constructor initializers)."""
    symbols: list[Symbol] = field(default_factory=list)
    usings: list[str] = field(default_factory=list)
    statics: list[str] = field(default_factory=list)  # using static
    aliases: dict[str, str] = field(default_factory=dict)  # using X = A.B
    calls: list[tuple[Symbol, list[tuple[str, str, str, int]]]] = field(default_factory=list)


def _cs_name(node: Any) -> str:
    """A type as dotted plain names (Q.Foo<int>? -> Q.Foo); "" for var or no type, "[]" for an array, tuple or
    pointer, which is no class of its own."""
    if node is None or node.type == "implicit_type":
        return ""
    if node.type in ("identifier", "predefined_type"):
        return _text(node)
    if node.type == "nullable_type":
        return _cs_name(node.child_by_field_name("type"))
    if node.type == "generic_name":
        return _cs_name(node.child_by_field_name("name"))
    if node.type == "qualified_name":
        return f"{_cs_name(node.child_by_field_name('qualifier'))}.{_cs_name(node.child_by_field_name('name'))}"
    if node.type == "alias_qualified_name":
        return f"{_cs_name(node.child_by_field_name('alias'))}::{_cs_name(node.child_by_field_name('name'))}"
    return "[]"


def _cs_path(node: Any) -> str:
    """An expression made of names alone as a dotted path (this.a, A.B, a?.b, a!.b), else ""."""
    if node is None:
        return ""
    if node.type in ("identifier", "generic_name", "predefined_type", "alias_qualified_name"):
        return _cs_name(node)
    if node.type in ("this_expression", "base_expression"):
        return _text(node)
    if node.type == "postfix_unary_expression" and node.named_child_count == 1:
        return _cs_path(node.named_children[0])
    left = right = None
    if node.type == "member_access_expression":
        left, right = node.child_by_field_name("expression"), node.child_by_field_name("name")
    elif node.type == "conditional_access_expression":
        left = node.child_by_field_name("condition")
        binding = next((c for c in node.named_children if c.type == "member_binding_expression"), None)
        right = binding.child_by_field_name("name") if binding is not None else None
    head, tail = _cs_path(left), _cs_name(right)
    return f"{head}.{tail}" if head and tail else ""


def _cs_value_type(node: Any) -> str:
    """The type an expression names itself: new Foo(), (Foo)x, x as Foo, a string literal; else ""."""
    while node is not None and node.type == "parenthesized_expression" and node.named_child_count == 1:
        node = node.named_children[0]
    if node is None:
        return ""
    if node.type in ("object_creation_expression", "cast_expression"):
        return _cs_name(node.child_by_field_name("type"))
    if node.type == "as_expression":
        return _cs_name(node.child_by_field_name("right"))
    return "string" if "string" in node.type else ""


def _cs_initializer(declarator: Any) -> Any | None:
    value = next((c for c in declarator.named_children if c.type == "equals_value_clause"), None)
    return value.named_children[0] if value is not None and value.named_child_count else None


def _cs_declared(declaration: Any):
    """(name node, type name, "" when it is not known) of every variable of a variable_declaration."""
    written = _cs_name(declaration.child_by_field_name("type"))
    for d in declaration.named_children:
        if d.type != "variable_declarator":
            continue
        for c in d.named_children:
            if c.type == "tuple_pattern":
                for n in c.children_by_field_name("name"):
                    yield n, ""
        name = d.child_by_field_name("name")
        if name is not None:
            yield name, written or _cs_value_type(_cs_initializer(d))


def _cs_add(table: dict[str, str], name_node: Any, type_name: str) -> None:
    """name -> type; a name declared again with another type is of unknown type ("")."""
    if name_node is not None:
        name = _text(name_node)
        table[name] = type_name if table.get(name, type_name) == type_name else ""


def _cs_fields(type_node: Any) -> dict[str, str]:
    """{name: type} of the fields, properties and record parameters of a type, as far as this file declares them."""
    table: dict[str, str] = {}
    body = type_node.child_by_field_name("body")
    parameters = type_node.child_by_field_name("parameters")
    for n in (parameters.named_children if parameters is not None else []):
        _cs_add(table, n.child_by_field_name("name"), _cs_name(n.child_by_field_name("type")))
    for n in (body.named_children if body is not None else []):
        if n.type == "property_declaration":
            _cs_add(table, n.child_by_field_name("name"), _cs_name(n.child_by_field_name("type")))
        elif n.type == "field_declaration":
            for d in n.named_children:
                if d.type == "variable_declaration":
                    for name, type_name in _cs_declared(d):
                        _cs_add(table, name, type_name)
    return table


def _cs_nodes(method: Any) -> list[Any]:
    """The nodes of a method that _cs_variables and _cs_calls look at, in source order (one walk for both)."""
    out = []
    stack = [method]
    while stack:
        n = stack.pop()
        if n.type in _CS_SEEN:
            out.append(n)
        stack.extend(reversed(n.named_children))
    return out


def _cs_variables(nodes: list[Any]) -> tuple[dict[str, str], set[str]]:
    """({parameter or local variable: type}, names of the local functions) of the nodes of a method."""
    table: dict[str, str] = {}
    local: set[str] = set()
    for n in nodes:
        if n.type == "variable_declaration":
            for name, type_name in _cs_declared(n):
                _cs_add(table, name, type_name)
        elif n.type == "local_function_statement":
            name = n.child_by_field_name("name")
            if name is not None:
                local.add(_text(name))
        elif n.type == "for_each_statement":
            left = n.child_by_field_name("left")
            if left is not None and left.type == "identifier":
                _cs_add(table, left, _cs_name(n.child_by_field_name("type")))
        elif n.type in _CS_VARIABLES:
            _cs_add(table, n.child_by_field_name("name"), _cs_name(n.child_by_field_name("type")))
    return table, local


def _cs_receiver(node: Any, variables: dict[str, str], fields: dict[str, str]) -> tuple[str, str]:
    """(how, what) of the expression a method is called on, as in CsFile."""
    known = _cs_value_type(node)
    if known:
        return "typed", known
    path = _cs_path(node)
    if path in ("this", "base"):
        return path, ""
    head, _, rest = path.partition(".")
    table = fields if head not in variables else variables
    if head == "this":
        head, _, rest = rest.partition(".")
        table = fields
        if head not in table:
            return "object", ""
    if not head or head == "base" or (head in table and (rest or not table[head])):
        return "object", ""
    return ("typed", table[head]) if head in table else ("path", path)


def _cs_argument_count(node: Any) -> int:
    arguments = next((c for c in node.named_children if c.type == "argument_list"), None)
    return sum(1 for c in arguments.named_children if c.type == "argument") if arguments is not None else 0


def _cs_calls(method: Any, fields: dict[str, str]) -> list[tuple[str, str, str, int]]:
    """The calls of a method, those of its lambdas and local functions with them. A call of a local function or of a
    delegate held in a variable is no call of a method. `new(...)` counts where its type is written next to it: in a
    declaration and as the `=>` body of a method."""
    nodes = _cs_nodes(method)
    variables, local = _cs_variables(nodes)
    out: list[tuple[str, str, str, int]] = []

    def create(type_name: str, node: Any) -> None:
        if type_name and type_name != "[]":
            out.append((type_name.rpartition(".")[2], "new", type_name, _cs_argument_count(node)))

    body = method.child_by_field_name("body")
    if body is not None and body.type == "arrow_expression_clause" and body.named_child_count and \
            body.named_children[0].type == "implicit_object_creation_expression":
        create(_cs_name(method.child_by_field_name("type")), body.named_children[0])
    for n in nodes:
        if n.type == "object_creation_expression":
            create(_cs_name(n.child_by_field_name("type")), n)
        elif n.type == "variable_declaration":
            for d in n.named_children:
                value = _cs_initializer(d) if d.type == "variable_declarator" else None
                if value is not None and value.type == "implicit_object_creation_expression":
                    create(_cs_name(n.child_by_field_name("type")), value)
        elif n.type == "constructor_initializer":
            word = next((c.type for c in n.children if c.type in ("this", "base")), "")
            if word:
                out.append(("", "new", word, _cs_argument_count(n)))
        elif n.type == "invocation_expression":
            fn, count = n.child_by_field_name("function"), _cs_argument_count(n)
            if fn is None:
                continue
            if fn.type in ("identifier", "generic_name"):
                name = _cs_name(fn)
                if name not in local and name not in variables:
                    out.append((name, "plain", "", count))
                continue
            left = right = None
            if fn.type == "member_access_expression":
                left, right = fn.child_by_field_name("expression"), fn.child_by_field_name("name")
            elif fn.type == "conditional_access_expression":
                left = fn.child_by_field_name("condition")
                binding = next((c for c in fn.named_children if c.type == "member_binding_expression"), None)
                right = binding.child_by_field_name("name") if binding is not None else None
            if left is not None and right is not None:
                out.append((_cs_name(right), *_cs_receiver(left, variables, fields), count))
    return list(dict.fromkeys(out))


def _cs_bases(source: bytes, node: Any, name_node: Any, body: Any | None) -> list[str]:
    """The base class and interfaces of a type head, dotted plain names, read from its text: the grammar does not know
    a primary constructor (class Admin(int id) : User(id)) and loses the bases after it."""
    end = body.start_byte if body is not None else node.end_byte
    head = _CS_COMMENT_OR_STRING.sub(" ", source[name_node.end_byte:end].decode("utf-8", "replace"))
    count = 1
    while count:
        head, count = _CS_BRACKETS.subn("", head)
    bases = re.split(r"\bwhere\b|;", head)[0].partition(":")[2]
    return [b for b in ("".join(part.split()) for part in bases.split(",")) if _CS_BASE.fullmatch(b)]


class _CsWalk:
    """The declarations of a C# file, and with calls=True their calls. Symbol.extra holds, when there is something to
    say: namespace; for a method or constructor params (fewest and most arguments, -1: no limit), extends (the plain
    type name an extension method is called on, "*" for a type parameter) and static."""

    def __init__(self, source: bytes, decl_types: dict[str, str], calls: bool) -> None:
        self.source, self.decl_types, self.with_calls = source, decl_types, calls
        self.file = CsFile()

    def visit(self, node: Any, prefix: list[str], out: list[Symbol], space: str, fields: dict[str, str]) -> None:
        for child in node.named_children:
            if child.type in _CS_NAMESPACES:
                name = _cs_name(child.child_by_field_name("name"))
                inner = f"{space}.{name}" if space else name
                self.visit(child, prefix, out, inner, fields)
                if child.type.startswith("file_scoped"):
                    space = inner  # it holds for the rest of the file
                continue
            if child.type == "using_directive":
                self._using(child)
                continue
            if child.type in _CS_CLOSED:
                continue
            kind = self.decl_types.get(child.type)
            name_node = child.child_by_field_name("name") if kind else None
            if name_node is None:
                self.visit(child, prefix, out, space, fields)
                continue
            name, body = _text(name_node), child.child_by_field_name("body")
            sym = _place(Symbol(name, "/".join(prefix + [name]), kind, child.start_point[0] + 1, _end_line(child),
                                sig=_sig(self.source, child, body)), child)
            if space:
                sym.extra["namespace"] = space
            out.append(sym)
            if kind in _CS_TYPES:
                sym.bases = _cs_bases(self.source, child, name_node, body)
                own = {**fields, **_cs_fields(child)} if self.with_calls else fields
                self.visit(child, prefix + [name], sym.children, space, own)
                continue
            self._signature(child, sym)
            if self.with_calls:
                found = _cs_calls(child, fields)
                if found:
                    self.file.calls.append((sym, found))

    def _using(self, node: Any) -> None:
        target = _cs_name(node.child_by_field_name("name"))
        alias = node.child_by_field_name("alias")
        if not target or target == "[]":
            return
        if alias is not None and alias.named_child_count:
            self.file.aliases[_text(alias.named_children[0])] = target
        elif any(c.type == "static" for c in node.children):
            self.file.statics.append(target)
        else:
            self.file.usings.append(target)

    @staticmethod
    def _signature(node: Any, sym: Symbol) -> None:
        listed = node.child_by_field_name("parameters")
        if listed is None or listed.has_error:
            return  # any number of arguments
        parameters = [p for p in listed.named_children if p.type == "parameter"]
        least = sum(1 for p in parameters if not any(c.type == "equals_value_clause" for c in p.children))
        # a params array stands in the list itself, not in a parameter node
        sym.extra["params"] = [least, -1 if listed.child_by_field_name("name") is not None else len(parameters)]
        if parameters and any(c.type == "parameter_modifier" and _text(c) == "this" for c in parameters[0].children):
            extended = _cs_name(parameters[0].child_by_field_name("type")).rpartition(".")[2]
            generic = node.child_by_field_name("type_parameters")
            own = [_generic_name(p) for p in generic.named_children] if generic is not None else []
            sym.extra["extends"] = "*" if extended in own else extended
        elif any(c.type == "modifier" and _text(c) == "static" for c in node.children):
            sym.extra["static"] = True


def cs_file(tree: Any, source: bytes, decl_types: dict[str, str], calls: bool = True) -> CsFile:
    """The symbols, using lines and calls of a C# file."""
    walk = _CsWalk(source, decl_types, calls)
    walk.visit(tree.root_node, [], walk.file.symbols, "", {})
    return walk.file


def symbols(tree: Any, source: bytes, language: str, members: bool = True,
            decl_types: dict[str, str] | None = None) -> list[Symbol]:
    """The symbol tree of one file. C, C++ and C# have their own walk; "sc" needs no tree; any other language uses
    decl_types (node type -> kind, graph.py's table). members=False leaves out fields and enumerators."""
    out: list[Symbol] = []
    if language == "sc":
        return sc_symbols(source.decode("utf-8", "replace").split("\n"))
    if language in ("c", "cpp"):
        _cpp_visit(tree.root_node, source, [], out, False, members)
    elif language == "c_sharp" and decl_types:
        return cs_file(tree, source, decl_types, calls=False).symbols
    elif decl_types:
        _generic_visit(tree.root_node, source, decl_types, [], out, "")
    return out

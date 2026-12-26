"""Parsing of real C and C++ that the tree-sitter grammars reject, PROC/FUNC scripts, and the accept guard."""
from vecgrep import codenav, sc_chunk
from vecgrep.accept_guard import selftest
from vecgrep.neon import get_parser, split_identifiers


def names(source, language="cpp"):
    raw = source.encode()
    tree = codenav.parse(get_parser(language), raw, language)
    return {s.name_path for s in codenav.flatten(codenav.symbols(tree, raw, language))}


def test_class_head_macro_does_not_hide_the_class():
    assert "Entity/Tick" in names("class ENGINE_EXPORT Entity : public Placeable {\npublic:\n    void Tick();\n};\n")


def test_export_macro_and_calling_convention():
    found = names("ENGINE_CORE_API void Start();\nint __stdcall Stop(int code) { return code; }\n")
    assert {"Start", "Stop"} <= found


def test_branches_that_each_open_a_brace():
    source = "#ifdef A\nvoid F(int a) {\n#else\nvoid F() {\n#endif\n    G();\n}\n\nvoid After() {}\n"
    assert {"F", "After"} <= names(source)


def test_prepare_keeps_every_offset():
    source = b"class ENGINE_EXPORT E {};\n#if 0\nint dead(\n#endif\nint live();\n"
    ready = codenav.prepare(source, "cpp")
    assert len(ready) == len(source) and ready.count(b"\n") == source.count(b"\n")


def test_name_path_match():
    assert codenav.match_name_path("engine/core/Player/Run", "Player/Run")
    assert not codenav.match_name_path("engine/core/Player/Run", "/Player/Run")
    assert codenav.match_name_path("Player/RunFast", "Player/Run", substring=True)


def test_script_routines():
    lines = ["PROC SETUP(INT iCount)", "  RUN(iCount)", "ENDPROC", "", "FUNC BOOL IS_READY()", "  RETURN TRUE",
             "ENDFUNC"]
    assert [s.name for s in codenav.sc_symbols(lines)] == ["SETUP", "IS_READY"]
    assert {n for a, b in sc_chunk.sc_ranges(lines) for n in range(a, b + 1)} == {1, 2, 3, 4, 5, 6, 7}


def test_identifier_split():
    assert split_identifiers("AddContentFolder") == "add content folder"


def test_accept_guard_selftest():
    assert selftest() == 0

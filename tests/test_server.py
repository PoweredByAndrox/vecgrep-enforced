"""The MCP tools end to end on a small indexed project."""


def test_ignored_folder_is_not_indexed(project):
    call, _ = project
    assert "find_uses: 0 lines" in call("find_uses", texts=["ignored_function"])


def test_find_uses_is_exact(project):
    call, _ = project
    out = call("find_uses", texts=["ClampStep"])
    assert all(f"src/engine.cpp:{n}:" in out for n in (5, 10, 11))
    assert "find_uses: 3 lines in 1 files" in out
    assert "1\tsrc/engine.h" in call("find_uses", texts=["class Player"], count=True)
    assert "find_uses: 0 lines" in call("find_uses", texts=["ClampStep"], glob="tools/*")


def test_file_scope_lines_are_searchable(project):
    """Macros and constants outside every function used to have no chunk, so no search could find them."""
    call, _ = project
    assert "src/engine.cpp:3:" in call("find_uses", texts=["TICK_RATE"])
    assert "tools/retry.py:3:" in call("find_uses", texts=["DEFAULT_ATTEMPTS = 3"])


def test_search_code_and_hybrid_search(project):
    call, _ = project
    for tool in ("search_code", "hybrid_search"):
        first = [line for line in call(tool, query="backoff delay before the next attempt").splitlines()
                 if line.startswith("[1]")]
        assert first and "retry.py" in first[0], tool


def test_find_references_skips_comments_and_strings(project):
    call, _ = project
    assert "ClampStep: 2 uses" in call("find_references", name_path="ClampStep")
    assert "backoff_delay: 2 uses" in call("find_references", name_path="backoff_delay")


def test_outline_and_find_symbol(project):
    call, _ = project
    outline = call("outline", file="src/engine.h")
    assert "class: class Player : public Actor" in outline and "field: int health = 100" in outline
    found = call("find_symbol", name_path="Player/Update", include_body=True)
    assert "Actor::Update(dt);" in found and "src/engine.cpp" in found


def test_symbol_context_and_call_path(project):
    call, _ = project
    context = call("symbol_context", name_path="ClampStep")
    assert "Callers (1)" in context and "Actor/Update" in context
    assert "2 calls" in call("call_path", source="Player/Update", target="ClampStep")


def test_find_implementations(project):
    call, _ = project
    out = call("find_implementations", name_path="Actor", relative_path="src/engine.h")
    assert "Derived classes (1)" in out and "Player" in out


def test_task_brief_names_the_file(project):
    call, _ = project
    out = call("task_brief", task="change the wait time in backoff_delay")
    assert "tools/retry.py" in out and "backoff_delay" in out


def test_rename_is_a_dry_run_until_applied(project):
    call, root = project
    target = root / "tools/retry.py"
    before = target.read_bytes()
    args = dict(name_path="backoff_delay", relative_path="tools/retry.py", new_name="wait_seconds")
    assert "dry run" in call("rename_symbol", **args)
    assert target.read_bytes() == before
    assert "edited 2 sites" in call("rename_symbol", apply=True, **args)
    text = target.read_text()
    assert "def wait_seconds(attempt)" in text and "return wait_seconds(attempt)" in text
    assert 'return "backoff_delay"' in text  # the string literal is no use of the name


def test_safe_delete_refuses_a_used_symbol(project):
    call, root = project
    assert "not deleted" in call("safe_delete_symbol", name_path="backoff_delay", relative_path="tools/retry.py")
    assert "deleted never_called" in call("safe_delete_symbol", name_path="never_called", relative_path="tools/retry.py")
    assert "never_called" not in (root / "tools/retry.py").read_text()


def test_replace_symbol_body_keeps_crlf(project):
    call, root = project
    target = root / "tools/crlf.py"
    target.write_bytes(b"def a():\r\n    return 1\r\n\r\n\r\ndef b():\r\n    return 2\r\n")
    out = call("replace_symbol_body", name_path="a", relative_path="tools/crlf.py",
               body="def a():\n    x = 3\n    return x\n")
    assert out.startswith("replaced a")
    assert target.read_bytes() == b"def a():\r\n    x = 3\r\n    return x\r\n\r\n\r\ndef b():\r\n    return 2\r\n"


def test_reindex_keeps_unchanged_chunks(project):
    """An edit used to delete the chunks it left unchanged, because old and new rows had the same id."""
    call, root = project
    target = root / "tools/retry.py"
    target.write_text(target.read_text().replace("DEFAULT_ATTEMPTS = 3", "DEFAULT_ATTEMPTS = 50"))
    assert call("index_codebase").startswith("Indexed 1 file(s)")
    assert "tools/retry.py" in call("find_uses", texts=["def run_with_retry"])
    assert "DEFAULT_ATTEMPTS = 50" in call("find_uses", texts=["DEFAULT_ATTEMPTS = "])


def test_a_hit_in_an_edited_file_is_current(project):
    """No watcher runs here: search_code itself notices that the file on disk is newer than the index."""
    call, root = project
    target = root / "tools/retry.py"
    target.write_text(target.read_text().replace("return 2 ** attempt", "return 77 * attempt"))
    assert "return 77 * attempt" in call("search_code", query="backoff delay before the next attempt")

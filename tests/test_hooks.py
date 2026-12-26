"""Table tests of the hooks, against a configuration of their own."""
import importlib.util
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parent.parent / "hooks"
spec = importlib.util.spec_from_file_location("search_guard", HOOKS / "vecgrep_search_guard.py")
guard = importlib.util.module_from_spec(spec)
sys.modules["search_guard"] = guard
spec.loader.exec_module(guard)

SANDBOX = "mcp__plugin_context-mode_context-mode__"


@pytest.fixture
def place(tmp_path):
    root, data = tmp_path / "app", tmp_path / "data"
    (root / "src").mkdir(parents=True)
    data.mkdir()
    (root / "src/a.cpp").write_text("int Foo();\n")
    (data / "rows.tsv").write_text("Foo\t1\n")
    guard.CFG = guard.Config({"roots": [str(root)], "port": 0})
    return root.as_posix(), data.as_posix()


def refused(tool, tool_input, cwd):
    return guard.decide({"tool_name": tool, "tool_input": tool_input, "cwd": cwd})


REFUSED_SHELL = {
    "grep": "grep -n Foo src/a.cpp",
    "wrapped grep": "env X=1 grep Foo src",
    "ripgrep": "rg Foo",
    "grep after cat": "cat src/a.cpp | grep Foo",
    "grep after a listing": "ls src | grep a",
    "git grep": "git grep Foo",
    "git pickaxe": "git log -S Foo",
    "git show into grep": "git show HEAD:src/a.cpp | grep Foo",
    "xargs grep": "echo src/a.cpp | xargs grep Foo",
    "find": "find src -name '*.cpp'",
    "recursive ls": "ls -R src",
    "sed regex": "sed -n '/Foo/p' src/a.cpp",
    "awk regex": "awk '/Foo/' src/a.cpp",
    "awk index": "awk 'index($0, \"Foo\")' src/a.cpp",
    "nested shell": "bash -c 'grep Foo src/a.cpp'",
    "command substitution": "echo $(grep Foo src/a.cpp)",
    "python -c": "python -c \"print('Foo' in open('src/a.cpp').read())\"",
    "python heredoc": "python - <<'E'\ns = open('src/a.cpp').read()\nprint(s.find('Foo'))\nE",
    "script written and run": "cat > /tmp/x.py <<'E'\ns = open('src/a.cpp').read()\nprint('Foo' in s)\nE\npython /tmp/x.py",
    "python walk": "python -c \"import os; print([f for r, d, fs in os.walk('.') for f in fs if f.endswith('.cpp')])\"",
    "cat into python": "cat src/a.cpp | python -c 'import sys; print(sys.stdin.read())'",
    "perl -n": "perl -ne 'print if /Foo/' src/a.cpp",
    "node -e": "node -e \"const s=require('fs').readFileSync('src/a.cpp','utf8');console.log(s.includes('Foo'))\"",
    "index store": "python -c \"import lancedb; lancedb.connect('x')\"",
}
ALLOWED_SHELL = {
    "grep filters a program": "make test | grep FAIL",
    "sed line range": "sed -n 10,20p src/a.cpp",
    "sed replacement": "sed -i 's/Foo/Bar/' src/a.cpp",
    "line range in python": "python - <<'E'\nprint('\\n'.join(open('src/a.cpp').read().split('\\n')[2:9]))\nE",
    "line end count": "python -c \"b=open('src/a.cpp','rb').read(); print(b.count(b'\\r\\n'))\"",
    "mechanical edit": "python - <<'E'\np='src/a.cpp'\ns=open(p).read()\nassert 'Foo' in s\n"
                       "open(p,'w').write(s.replace('Foo','Bar'))\nE",
    "note that mentions grep": "cat >> notes.md <<'E'\ngrep the old way\nE",
    "names from git": "git diff --name-only | grep cpp",
    "tests": "python -m pytest -q",
    "git status": "git status --short",
}


@pytest.mark.parametrize("name", REFUSED_SHELL)
def test_shell_searches_are_refused(place, name):
    assert refused("Bash", {"command": REFUSED_SHELL[name]}, place[0])


@pytest.mark.parametrize("name", ALLOWED_SHELL)
def test_other_commands_are_allowed(place, name):
    assert refused("Bash", {"command": ALLOWED_SHELL[name]}, place[0]) is None


def test_search_tools(place):
    root, data = place
    assert refused("Grep", {"pattern": "x"}, root) and refused("Grep", {"pattern": "x"}, data)
    assert refused("Glob", {"pattern": "**/*.cpp"}, root)
    assert refused("Glob", {"pattern": "*.cpp"}, root) is None
    assert refused("Read", {"file_path": root + "/src/a.cpp"}, root) is None


def test_powershell(place):
    root, _ = place
    for command in ("Select-String -Path src/a.cpp -Pattern Foo", "Get-ChildItem src -Recurse",
                    "Get-Content src/a.cpp | Where-Object { $_ -match 'Foo' }",
                    "@'\ns=open('src/a.cpp').read()\nprint('Foo' in s)\n'@ | python -"):
        assert refused("PowerShell", {"command": command}, root), command
    assert refused("PowerShell", {"command": "Get-Process | Where-Object { $_.Name -match 'code' }"}, root) is None


def test_data_outside_the_index_is_free(place):
    root, data = place
    assert refused("Bash", {"command": f"find {data} -name '*.tsv'"}, root) is None
    script = f"python -c \"print('Foo' in open('{data}/rows.tsv').read())\""
    assert refused("Bash", {"command": script}, root) is None


def test_scripts_are_read_with_their_imports(place):
    root, data = place
    Path(data, "where.py").write_text(f"CPP = '{root}/src/a.cpp'\n")
    Path(data, "scan.py").write_text("import where\ntext = open(where.CPP).read()\nprint(text.find('Foo'))\n")
    assert refused("Bash", {"command": f"python {data}/scan.py"}, root)
    guard.CFG.trusted = [guard.plain(data)]
    assert refused("Bash", {"command": f"python {data}/scan.py"}, root) is None


def test_sandbox_tools(place):
    root, _ = place
    assert refused(SANDBOX + "ctx_execute", {"language": "shell", "code": "grep -rn Foo src"}, root)
    assert refused(SANDBOX + "ctx_batch_execute", {"commands": [{"command": "rg Foo src"}]}, root)
    assert refused(SANDBOX + "ctx_execute", {"language": "python", "code": "print(1 + 1)"}, root) is None


def test_not_strict_frees_folders_outside_the_roots(place):
    root, data = place
    guard.CFG.strict = False
    assert refused("Grep", {"pattern": "x"}, root) and refused("Bash", {"command": "grep -r Foo ."}, root)
    assert refused("Grep", {"pattern": "x"}, data) is None
    assert refused("Bash", {"command": "grep -r Foo ."}, data) is None
    assert refused("Bash", {"command": f"grep -r Foo {root}/src"}, data)


def run(hook, payload, config):
    env = {**os.environ, "VECGREP_GUARD_CONFIG": str(config)}
    return subprocess.run([sys.executable, "-I", str(HOOKS / hook)], input=payload, capture_output=True, env=env)


def test_search_guard_process(place, tmp_path):
    root, _ = place
    config = tmp_path / "guard.json"
    event = json.dumps({"tool_name": "Grep", "tool_input": {"pattern": "x"}, "cwd": root}).encode()

    config.write_text(json.dumps({"roots": [root], "port": 0}))
    decision = json.loads(run("vecgrep_search_guard.py", event, config).stdout)["hookSpecificOutput"]
    assert decision["permissionDecision"] == "deny" and "mcp__vecgrep__find_uses" in decision["permissionDecisionReason"]

    # fail open: a dead server, no configuration, broken input
    config.write_text(json.dumps({"roots": [root], "port": 9}))
    dead = run("vecgrep_search_guard.py", event, config)
    assert dead.returncode == 0 and not dead.stdout and b"does not answer" in dead.stderr
    assert not run("vecgrep_search_guard.py", event, tmp_path / "missing.json").stdout
    assert not run("vecgrep_search_guard.py", b"{oops", config).stdout


def test_root_guard_process(place, tmp_path):
    root, _ = place
    config = tmp_path / "guard.json"
    config.write_text(json.dumps({"roots": [root]}))

    def code(tool, **args):
        event = json.dumps({"tool_name": "mcp__vecgrep__" + tool, "tool_input": args}).encode()
        return run("vecgrep_root_guard.py", event, config).returncode

    assert code("search_code", path=root) == 0
    assert code("search_code", path=root + "/") == 0
    assert code("fill_line_gaps", path=root + "/src/a.cpp") == 0
    assert code("get_index_status") == 0
    assert code("search_code", path=root + "/src") == 2
    assert code("index_codebase", path=root, force=False, watch=False) == 0
    assert code("index_codebase", path=root, force=True) == 2
    assert code("index_codebase", path=root, watch=True) == 2
    assert run("vecgrep_root_guard.py", b"{oops", config).returncode == 2


def test_server_ensure_starts_the_server(tmp_path):
    """The start command runs detached; a stand-in listener answers on the port and exits by itself."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    listener = tmp_path / "listen.py"
    listener.write_text(f"import socket\ns = socket.create_server(('127.0.0.1', {port}))\ns.settimeout(20)\n"
                        "for _ in range(2):\n    s.accept()[0].close()\n")
    if os.name == "nt":
        command = tmp_path / "serve.cmd"
        command.write_text(f'@"{sys.executable}" "{listener}"\n')
    else:
        command = tmp_path / "serve.sh"
        command.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{listener}"\n')
        command.chmod(0o755)
    config = tmp_path / "guard.json"
    config.write_text(json.dumps({"port": port, "server_command": str(command), "server_wait_seconds": 30}))
    done = run("vecgrep_server_ensure.py", b"", config)
    assert done.returncode == 0 and not done.stderr
    socket.create_connection(("127.0.0.1", port), timeout=5).close()

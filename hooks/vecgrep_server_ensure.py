"""Claude Code SessionStart hook: make sure the shared VecGrep HTTP server listens.

Fast path: one TCP connect. If nothing listens, the start command of guard.json ("server_command", for example the path of
examples/serve.cmd or examples/serve.sh) is started detached, and the hook waits for the port. On Windows the process is
created through WMI: a process started from a Claude Code session dies with that session, a WMI-created one does not.

Prints nothing on success; problems go to stderr, and the session always starts. Standard library only.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


def config_path() -> Path:
    named = os.environ.get("VECGREP_GUARD_CONFIG", "")
    return Path(named) if named else Path.home() / ".vecgrep" / "guard.json"


def listening(port: int) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
        return True
    except OSError:
        return False


def start(command: str) -> None:
    if os.name != "nt":
        subprocess.Popen([command], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        return
    line = f'cmd.exe /c "{command}"'.replace("'", "''")
    script = (
        "$s = New-CimInstance -CimClass (Get-CimClass Win32_ProcessStartup) -Property @{ShowWindow=[uint16]0} -ClientOnly;"
        "$r = Invoke-CimMethod Win32_Process -MethodName Create -Arguments "
        f"@{{CommandLine='{line}'; ProcessStartupInformation=$s}}; exit $r.ReturnValue"
    )
    done = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True,
                          timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if done.returncode:
        raise OSError(f"Win32_Process.Create returned {done.returncode}")


def main() -> int:
    try:
        config = json.loads(config_path().read_text(encoding="utf-8-sig"))
        port, command = int(config.get("port", 8795)), str(config.get("server_command") or "")
        if not port or not command or listening(port):
            return 0
        start(os.path.expanduser(command))
        deadline = time.monotonic() + float(config.get("server_wait_seconds", 60))
        while time.monotonic() < deadline:
            if listening(port):
                return 0
            time.sleep(1.0)
        print(f"vecgrep_server_ensure: nothing listens on {port} after starting {command}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - the session must start in any case
        print(f"vecgrep_server_ensure: {exc!r}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

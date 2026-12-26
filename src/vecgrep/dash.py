"""Live console view of the shared VecGrep server (fork addition): the command vecgrep-dash.

One window, split in two: indexing on the left (queue, progress bars, roots, disk space), requests on the right (running
and recent tool calls, totals per tool). "vecgrep-dash --once" prints one frame and exits.

It only polls /stats of the server (vecgrep.live.snapshot, held in memory): no file is read, so watching costs the disk
nothing, and closing the window does not touch the server. On Windows a named mutex keeps one window open.
"""
import json
import os
import sys
import time
import urllib.request

from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

URL = "http://127.0.0.1:" + os.environ.get("VECGREP_STATS_PORT", "8794") + "/stats"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLS, ROWS = 156, 42
SPIN = "|/-\\"  # the console font has no braille or check-mark glyphs
PHASES = {"scan": "checking against disk", "index": "indexing", "compact": "compacting"}
JOB_PHASES = {"walk": "walking the tree", "link": "linking calls", "write": "writing graph.json"}
JOB_STATES = {"index_graph": "graph build", "index_codebase": "full index"}


def fetch():
    try:
        with OPENER.open(URL, timeout=2) as reply:
            return json.load(reply)
    except (OSError, ValueError):
        return None


def size(n):
    if n is None:
        return "counting…"
    for limit, unit in ((2**30, "GB"), (2**20, "MB"), (2**10, "KB")):
        if abs(n) >= limit:
            return f"{n / limit:.1f} {unit}"
    return f"{n} B"


def span(seconds):
    seconds = int(max(0, seconds))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"


def tail(text, width):
    return text if len(text) <= width else "…" + text[-(width - 1):]


def spinner():
    return SPIN[int(time.time() * 8) % len(SPIN)]


PANE = COLS // 2  # width of one half of the window, set on every frame


def bar(done, total, width=None, color="green"):
    width = max(8, PANE - 36 if width is None else PANE - width)  # bars stretch with the window
    if total <= 0:  # nothing to measure against: a block runs along the bar
        pos = int(time.time() * 10) % width
        return Text("░" * pos + "███"[:width - pos], style=color) + Text("░" * max(0, width - pos - 3), style="dim")
    part = min(1.0, done / total)
    filled = int(part * width)
    return Text("█" * filled, style=color) + Text("░" * (width - filled), style="dim") + Text(f" {part * 100:3.0f}%", style="bold")


def header(data):
    line = Text.assemble((" VecGrep ", "bold white on dark_green"), "  ")
    if data is None:
        return line + Text("● server not answering, waiting…", style="bold red")
    return line + Text.assemble(("● running", "bold green"), f"   PID {data['pid']}   uptime {span(data['now'] - data['boot'])}   ",
                                (time.strftime("%H:%M:%S"), "dim"), ("   in the browser: " + URL[:-len("stats")], "cyan"))


def root_name(path):
    """The last part of a path: only for a server that sends no root names."""
    return path.replace("/", "\\").rstrip("\\").split("\\")[-1]


def label(item):
    return item.get("name") or root_name(item["root"])


def same_root(a, b):
    return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


def job_info(job, now):
    """The line under a job's bar: files done of total (index_codebase adds files changed and chunks), the time spent
    and the time left; once the files are done, the phase the job is in."""
    spent = now - job["started"]
    if job["phase"]:
        return f"{JOB_PHASES.get(job['phase'], PHASES.get(job['phase'], job['phase']))}, {span(spent)} elapsed"
    info = f"{job['done']} of {job['total']} files"
    if job["kind"] != "index_graph":
        info += f", changed {job['changed']}, chunks {job['chunks']}"
    info += f", {span(spent)} elapsed"
    if job["total"] and job["done"] and job["done"] < job["total"]:
        info += f", ~{span(spent * (job['total'] - job['done']) / job['done'])} left"
    return info


def root_state(root, jobs):
    """A running job names the state of its root; else the live sync phase; else idle."""
    job = next((j for j in jobs if same_root(j["root"], root["root"])), None)
    if job is not None:
        return Text(JOB_STATES.get(job["kind"], job["kind"]), style="bold magenta")
    if root["phase"]:
        return Text(PHASES.get(root["phase"], root["phase"]), style="cyan")
    return Text("idle", style="dim")


def view_index(data, height):
    roots, jobs, run, home = data["roots"], data["jobs"], data["pass"], data["home"]

    left = sum(r["pending"] + r["batch_left"] for r in roots)
    done = sum(r["wave_done"] for r in roots)
    queue = Table.grid(padding=(0, 2))
    queue.add_column(width=24)
    queue.add_column()
    if left:
        queue.add_row(Text(f"{spinner()} Queued: {left} file(s)", style="bold yellow"), bar(done, done + left, color="yellow"))
        for r in roots:
            if r["current"]:
                queue.add_row(Text(label(r), style="cyan"), Text(tail(r["current"], 46), style="dim"))
    else:
        queue.add_row(Text("√ Queue empty", style="bold green"), Text("every file change is indexed", style="dim"))
    for job in jobs:
        name = f"{spinner()} {job['kind']}: {label(job)}"
        queue.add_row(Text(name, style="bold magenta"), bar(job["done"], job["total"], color="magenta"))
        queue.add_row("", Text(job_info(job, data["now"]), style="dim"))
        if job["current"] and not job["phase"]:
            queue.add_row("", Text(tail(job["current"], 46), style="dim"))
    if run["total"]:
        queue.add_row(Text(f"{spinner()} Check {run['done'] + 1}/{run['total']}", style="bold cyan"), bar(run["done"], run["total"], color="cyan"))
    elif home["total"]:
        queue.add_row(Text(f"{spinner()} Auto-compaction {home['done']}/{home['total']}", style="bold cyan"), bar(home["done"], home["total"], color="cyan"))
    elif run["next_at"]:
        queue.add_row(Text("Next check", style="dim"), Text(f"in {span(run['next_at'] - data['now'])}", style="dim"))

    table = Table(expand=True, box=None, header_style="bold", pad_edge=False)
    table.add_column("Root", no_wrap=True)
    for name in ("Files", "Queue", "Indexed", "Errors", "Size"):
        table.add_column(name, justify="right", no_wrap=True)
    table.add_column("State", no_wrap=True)
    for r in roots:
        queued = r["pending"] + r["batch_left"]
        table.add_row(label(r), f"{r['files']:,}".replace(",", " "), Text(str(queued), style="bold yellow" if queued else "dim"),
                      str(r["written"]), Text(str(r["errors"]), style="bold red" if r["errors"] else "dim"),
                      size(home["roots"].get(r["root"])) if home["roots"] else "…", root_state(r, jobs))

    disk = Table.grid(padding=(0, 2))
    disk.add_column(width=24)
    disk.add_column()
    used = data["disk_total"] - data["disk_free"]
    disk.add_row(Text("Indexes (~/.vecgrep)", style="bold"), Text(size(home["bytes"]), style="bold"))
    disk.add_row("Disk", bar(used, data["disk_total"], width=70, color="blue") + Text(f"  free {size(data['disk_free'])} of {size(data['disk_total'])}"))
    disk.add_row("Freed by compaction", f"{size(home['freed'])} since the server started")
    for f in home["folders"][:max(0, min(5, height - len(roots) - 22))]:
        disk.add_row(Text(f["name"], style="dim"), Text(f"{size(f['bytes']):>10}  {f['root'] or 'no root'}", style="dim"))

    return Group(Panel(queue, title="Indexing: queue and progress", border_style="yellow" if left or jobs else "green"),
                 Panel(table, title="Roots", border_style="cyan"), Panel(disk, title="Space", border_style="blue"))


def view_queries(data, height):
    tools, calls, active = data["tools"], data["calls"], data["active"]
    count = sum(t["calls"] for t in tools.values())
    errors = sum(t["errors"] for t in tools.values())
    seconds = sum(t["seconds"] for t in tools.values())
    summary = Text.assemble(("Requests ", "dim"), (str(count), "bold"), ("   errors ", "dim"), (str(errors), "bold red" if errors else "bold"),
                            ("   average ", "dim"), (f"{seconds / count:.2f} s" if count else "—", "bold"),
                            ("   running ", "dim"), (str(len(active)), "bold yellow" if active else "bold"),
                            ("   read by the server ", "dim"), (size(data["io_read"]), "bold"),
                            ("   written ", "dim"), (size(data["io_wrote"]), "bold"))

    now = Table(expand=True, box=None, show_header=False, pad_edge=False)
    now.add_column(no_wrap=True)
    now.add_column(no_wrap=True)
    now.add_column(no_wrap=True)
    now.add_column(justify="right", no_wrap=True)
    now.add_column(no_wrap=True, ratio=1)
    for a in active[:4]:
        now.add_row(Text(spinner(), style="yellow"), a["tool"], a["root"], span(data["now"] - a["started"]), Text(a["query"], style="dim"))
    if not active:
        now = Text("no running requests", style="dim")

    per = Table(expand=True, box=None, header_style="bold", pad_edge=False)
    per.add_column("Tool", no_wrap=True)
    for name in ("Calls", "Errors", "Avg", "Max", "Read", "Written"):
        per.add_column(name, justify="right", no_wrap=True)
    for name, t in sorted(tools.items(), key=lambda kv: -kv[1]["calls"]):
        per.add_row(name, str(t["calls"]), Text(str(t["errors"]), style="bold red" if t["errors"] else "dim"), f"{t['seconds'] / t['calls']:.2f} s",
                    f"{t['max']:.2f} s", size(t["read"]), size(t["wrote"]))
    if not tools:
        per.add_row(Text("no calls yet", style="dim"))

    recent = Table(expand=True, box=None, header_style="bold", pad_edge=False)
    # Columns without a width fit their content; the query column (ratio) gets the rest of the window.
    recent.add_column("Time", no_wrap=True)
    recent.add_column("", no_wrap=True)
    recent.add_column("Tool", no_wrap=True)
    recent.add_column("Root", no_wrap=True)
    recent.add_column("Sec", justify="right", no_wrap=True)
    recent.add_column("Read", justify="right", no_wrap=True)
    recent.add_column("Query", no_wrap=True, ratio=1)  # a ratio column takes only what is left, a long query squeezes nothing
    room = max(3, height - len(tools) - min(len(active), 4) - 17)
    for c in reversed(calls[-room:]):
        secs = c["seconds"]
        recent.add_row(time.strftime("%H:%M:%S", time.localtime(c["at"])), Text("√", style="green") if c["ok"] else Text("x", style="bold red"),
                       c["tool"], c["root"], Text(f"{secs:.2f}", style="bold red" if secs > 5 else "yellow" if secs > 1 else ""), size(c["read"]),
                       Text(c["query"], style="dim"))

    return Group(Panel(Group(summary, now), title="Requests: now", border_style="yellow" if active else "green"),
                 Panel(per, title="Per tool", border_style="cyan"), Panel(recent, title="Recent requests", border_style="blue"))


def view(data, width, height):
    """The whole window: one status line, then indexing and requests side by side."""
    global PANE
    PANE = width // 2
    page = Layout()
    page.split_column(Layout(header(data), name="top", size=1), Layout(name="body"))
    if data is None:
        page["body"].update(Text(""))
        return page
    page["body"].split_row(Layout(view_index(data, height), name="index"), Layout(view_queries(data, height), name="queries"))
    return page


def main():
    if "--once" in sys.argv:
        sys.stdout.reconfigure(encoding="utf-8")
        Console(width=COLS, height=ROWS).print(view(fetch(), COLS, ROWS))
        return 0
    if os.name == "nt":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        mutex = kernel.CreateMutexW(None, False, "Local\\VecGrepDash")  # noqa: F841 - held until this process exits
        if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS: the window is already open
            return 0
        kernel.SetConsoleTitleW("VecGrep")
        os.system(f"mode con: cols={COLS} lines={ROWS}")
    console = Console()
    with Live(view(fetch(), console.width, console.height), console=console, screen=True, auto_refresh=False) as live:
        while True:
            live.update(view(fetch(), console.width, console.height), refresh=True)
            time.sleep(0.5)
    return 0


def cli():
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    cli()

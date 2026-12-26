"""Live index sync for the shared VecGrep server.

With only a refresh pass every 300 s, a search made right after an edit returned the old
text of the file, and an agent working on that file would act on lines that no longer exist. This module keeps the
index in step with the disk:

* One watchdog observer per index root queues every created, modified, moved and deleted file the moment it happens.
* A worker thread indexes the queued files (chunk, embed on the GPU, replace the rows) DEBOUNCE seconds after the last
  event of a file, because editors and tools save in several steps.
* Every search first indexes what is still queued for its root (before_search), so no search runs on an index older
  than the edits made before it was asked.
* Every hit is checked against the disk before it is returned (fresh): a file whose size or mtime differs from the
  indexed copy is indexed again and the search runs again, so a returned snippet always matches the file. A hit that
  still cannot be brought up to date is marked in the result text instead of being returned as if it were current.
* A reconcile pass every VECGREP_REFRESH_SECONDS compares the whole tree with the index and queues what the watcher
  missed (a full watcher buffer during a build or a checkout drops events), then compacts the tables.
* The knowledge graph follows the same changes (GraphStore.update_files): written at most every GRAPH_DELAY seconds,
  and before every graph query.

All writes to a root hold that root's index lock (vecgrep.server._get_index_lock). Rows written here are found by the
keyword search without rebuilding the BM25 index (LanceDB also searches rows added after the index was built), and the vector search is exact up to neon.EXACT_ROW_LIMIT rows, so new rows are searched at once; the
compaction of the reconcile pass folds them into the indexes.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from vecgrep import neon

DEBOUNCE = 1.0          # seconds after the last event of a file before the worker indexes it
GRAPH_DELAY = 10.0      # seconds between two graph writes of one root (graph queries flush at once)
FLUSH_TIMEOUT = 20.0    # longest wait of one search for queued files of its root
BATCH_FILES = 16        # files per lock hold of the worker, so a search can get in between
POLL = 0.25

_COND = threading.Condition()
_ROOTS: dict[str, "_Root"] = {}


_EVENTS: deque[dict] = deque(maxlen=400)    # recent log lines, for the web view


def _say(message: str) -> None:
    _EVENTS.append({"at": time.time(), "text": message})
    print(f"{time.strftime('%H:%M:%S')} live {message}", file=sys.stderr, flush=True)


say = _say


def process_io() -> tuple[int, int]:
    """(read bytes, written bytes) of this process so far (GetProcessIoCounters); (0, 0) off Windows.
    Fork addition, for the tool trace in vecgrep.server._threaded_tool."""
    if os.name != "nt":
        return 0, 0
    import ctypes

    class _Io(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("ro", "wo", "oo", "rb", "wb", "ob")]

    io = _Io()
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    if not kernel.GetProcessIoCounters(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.byref(io)):
        return 0, 0
    return io.rb, io.wb


def _server():
    from vecgrep import server  # late import: vecgrep.server imports this module

    return server


# ---------------------------------------------------------------------------
# Live statistics for the web and console dashboards (fork addition)
# ---------------------------------------------------------------------------
# Held in memory and served on 127.0.0.1 only, so watching them costs the disk nothing.

STATS_PORT = int(os.environ.get("VECGREP_STATS_PORT", "8794"))
_STATS_LOCK = threading.Lock()
_BOOT = time.time()
_CALLS: deque[dict] = deque(maxlen=300)     # finished tool calls, newest last
_DETAILS: dict[int, dict] = {}              # arguments and answer text of the calls in _CALLS (web view)
_RESULT_LIMIT = 64 * 1024                   # characters of one answer kept for the web view
_TLS = threading.local()                    # per-call step timings of the tool thread
_PAGE = Path(__file__).with_name("dash.html")
_ACTIVE: dict[int, dict] = {}               # tool calls running now
_TOOLS: dict[str, dict] = {}                # totals per tool
_JOBS: dict[str, dict] = {}                 # index_codebase and index_graph runs
_PASS: dict = {"root": "", "done": 0, "total": 0, "next_at": 0.0}
_HOME: dict = {"done": 0, "total": 0, "current": "", "folders": [], "roots": {}, "bytes": None, "freed": 0,
               "at": 0.0, "seconds": 0.0}
_next_call = 0


def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(path))


def unique_names(paths: list[str]) -> dict[str, str]:
    """Fork change: the shortest trailing part of each path that no other path ends with,
    so two roots named src show as web\\src and api\\src. Spellings of one path share one name."""
    groups: dict[str, tuple[str, ...]] = {}  # normalized path -> its parts, compared without case
    shown: dict[str, tuple[str, ...]] = {}   # normalized path -> the parts of its first spelling, for display
    for p in paths:
        key = _norm(p)
        if key not in groups:
            groups[key] = Path(key).parts
            shown[key] = Path(p).parts
    names: dict[str, str] = {}
    for key, parts in groups.items():
        n = 1
        while n < len(parts) and any(other != key and o[-n:] == parts[-n:] for other, o in groups.items()):
            n += 1
        names[key] = os.path.join(*shown[key][-n:])
    return {p: names[_norm(p)] for p in paths}


def _short(path: str) -> str:
    """The name of a call's root among the roots the server knows (called with _STATS_LOCK held)."""
    if not path:
        return ""
    return unique_names(list(_ROOTS) + list(_JOBS) + [path])[path]


def call_begin(name: str, kwargs: dict) -> int:
    global _next_call
    texts = kwargs.get("texts")
    query = kwargs.get("query") or kwargs.get("node_id") or (" | ".join(texts) if texts else "")
    _TLS.steps = {}
    with _STATS_LOCK:
        _next_call += 1
        _ACTIVE[_next_call] = {"id": _next_call, "tool": name, "root": _short(str(kwargs.get("path", ""))),
                               "query": str(query)[:200], "started": time.time(), "args": dict(kwargs)}
        return _next_call


@contextmanager
def timed(step: str):
    """Add the time of a block (or, as a decorator, of a function) to a step of the running tool call.
    perf_counter: time.monotonic moves in 16 ms steps on Windows, and embedding a query takes less."""
    started = time.perf_counter()
    try:
        yield
    finally:
        steps = getattr(_TLS, "steps", None)
        if steps is not None:
            steps[step] = steps.get(step, 0.0) + time.perf_counter() - started


def _count_hits(text: str) -> int:
    census = re.search(r"^find_uses: (\d+) lines", text, re.M)
    return int(census.group(1)) if census else len(re.findall(r"^\[\d+\] ", text, re.M))


def call_end(call: int, seconds: float, read: int, wrote: int, ok: bool, result: object = None) -> None:
    text = result if isinstance(result, str) else ""
    steps = dict(getattr(_TLS, "steps", None) or {})
    with _STATS_LOCK:
        entry = _ACTIVE.pop(call, None)
        if entry is None:
            return
        _DETAILS[call] = {"args": entry.pop("args"), "result": text[:_RESULT_LIMIT], "truncated": len(text) > _RESULT_LIMIT}
        entry.update(seconds=seconds, read=read, wrote=wrote, ok=ok, at=time.time(), chars=len(text),
                     hits=_count_hits(text), steps=steps)
        if len(_CALLS) == _CALLS.maxlen:
            _DETAILS.pop(_CALLS[0]["id"], None)
        _CALLS.append(entry)
        t = _TOOLS.setdefault(entry["tool"], {"calls": 0, "errors": 0, "seconds": 0.0, "max": 0.0, "read": 0, "wrote": 0})
        t["calls"] += 1
        t["errors"] += 0 if ok else 1
        t["seconds"] += seconds
        t["max"] = max(t["max"], seconds)
        t["read"] += read
        t["wrote"] += wrote


def job_start(root: str, total: int, kind: str) -> None:
    with _STATS_LOCK:
        _JOBS[root] = {"root": root, "kind": kind, "total": total, "done": 0, "changed": 0, "chunks": 0, "current": "",
                       "phase": "", "started": time.time()}


def job_step(root: str, current: str, changed: int, chunks: int) -> None:
    with _STATS_LOCK:
        job = _JOBS.get(root)
        if job is not None:
            job.update(done=job["done"] + 1, current=current, changed=changed, chunks=chunks)


def job_phase(root: str, phase: str) -> None:
    with _STATS_LOCK:
        if root in _JOBS:
            _JOBS[root]["phase"] = phase


def job_end(root: str) -> None:
    with _STATS_LOCK:
        _JOBS.pop(root, None)


def call_detail(call: int) -> dict | None:
    with _STATS_LOCK:
        entry = next((c for c in _CALLS if c["id"] == call), None)
        return None if entry is None else {**entry, **_DETAILS.get(call, {})}


def snapshot(full: bool = False) -> dict:
    with _COND:
        roots = [{"root": s.root, "files": len(s.known or {}), "empty": len(s.empty), "pending": len(s.pending),
                  "batch_left": s.batch_left, "wave_done": s.wave_done, "phase": s.phase, "current": s.current,
                  "written": s.files_written, "dropped": s.files_dropped, "errors": s.errors,
                  "last_write": s.last_write, "last_pass": s.last_pass, "last_pass_at": s.last_pass_at}
                 for s in _ROOTS.values()]
    usage = shutil.disk_usage(Path.home())
    io = process_io()
    with _STATS_LOCK:
        now = time.time()
        names = unique_names([r["root"] for r in roots] + list(_JOBS))  # fork addition: unique root names
        for r in roots:
            r["name"] = names[r["root"]]
        return {"now": now, "boot": _BOOT, "pid": os.getpid(), "roots": roots, "pass": dict(_PASS), "home": dict(_HOME),
                "jobs": [dict(j, name=names[j["root"]]) for j in _JOBS.values()],
                "calls": list(_CALLS) if full else list(_CALLS)[-64:],
                "active": [dict(a) for a in _ACTIVE.values()], "tools": {k: dict(v) for k, v in _TOOLS.items()},
                "events": list(_EVENTS) if full else [],
                "disk_free": usage.free, "disk_total": usage.total, "io_read": io[0], "io_wrote": io[1]}


class _StatsHandler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value: object, code: int = 200) -> None:
        self._send(code, json.dumps(value, default=str).encode("utf-8"), "application/json")

    def do_GET(self) -> None:  # noqa: N802 - name fixed by http.server
        # Answers hold source text, so another site must not reach them through a name pointed at 127.0.0.1.
        if self.headers.get("Host", "").rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
            self._json({"error": "local addresses only"}, 403)
            return
        path, _, query = self.path.partition("?")
        try:
            if path == "/stats":
                self._json(snapshot("full=1" in query))
            elif path.startswith("/call/") and path[6:].isdigit():
                detail = call_detail(int(path[6:]))
                self._json(detail if detail else {"error": "this request is no longer kept"}, 200 if detail else 404)
            elif path == "/":
                self._send(200, _PAGE.read_bytes(), "text/html; charset=utf-8")
            else:
                self._json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionError):
            pass  # the browser went away

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - polled twice a second, not worth a log line
        pass


def _serve_stats() -> None:
    try:
        ThreadingHTTPServer(("127.0.0.1", STATS_PORT), _StatsHandler).serve_forever()
    except Exception as exc:  # noqa: BLE001 - the statistics are optional; the search keeps working
        _say(f"stats server on {STATS_PORT} failed: {exc!r}")


class _Root:
    def __init__(self, root: str) -> None:
        self.root = root
        self.pending: dict[str, float] = {}           # path -> time of its last event
        self.busy = 0                                   # batches being written right now
        self.known: dict[str, tuple[float, int]] | None = None   # indexed path -> (mtime, size)
        # Files that give no chunks (empty and the like) have no rows and no file stat; their (mtime, size) is kept
        # here so the reconcile pass does not queue them again on every pass.
        # Fork change: the list is kept on disk (empty.json next to lancedb), so a server restart
        # does not read these files again.
        self.empty: dict[str, tuple[float, int]] = _load_empty(root)
        self.empty_dirty = False
        self.phase = ""                                 # what the reconcile pass does now (for the statistics)
        self.current = ""                               # file being indexed now
        self.batch_left = 0                             # files of the running batch not done yet
        self.wave_done = 0                              # files done since the queue was last empty
        self.last_pass = ""
        self.last_pass_at = 0.0
        self.graph_changed: set[str] = set()
        self.graph_gone: set[str] = set()
        self.graph_since = 0.0
        self.gitignore = None  # vecgrep.ignore.GitIgnore of the root
        self.observer: Observer | None = None
        self.files_written = 0
        self.files_dropped = 0
        self.errors = 0
        self.last_write = ""


# ---------------------------------------------------------------------------
# Event intake
# ---------------------------------------------------------------------------


def _relevant(state: _Root, path: str) -> bool:
    """Cheap filter in the watcher thread: inside the root, not in a skipped folder, not gitignored, and either a
    supported file type or a name without suffix (a folder)."""
    S = _server()
    try:
        rel = Path(path).relative_to(state.root)
    except ValueError:
        return False
    if not rel.parts or any(part in S.ALWAYS_SKIP_DIRS for part in rel.parts):
        return False
    suffix = rel.suffix.lower()
    if suffix and suffix not in S.SUPPORTED_EXTENSIONS:
        return False
    return not S._is_ignored_by_gitignore(str(rel), state.gitignore)


def _queue(state: _Root, path: str, at: float | None = None) -> None:
    if not _relevant(state, path):
        return
    with _COND:
        state.pending[path] = time.monotonic() if at is None else at
        _COND.notify_all()


class _Handler(FileSystemEventHandler):
    def __init__(self, state: _Root) -> None:
        self.state = state

    def on_created(self, event: FileSystemEvent) -> None:
        _queue(self.state, event.src_path)

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:  # a folder's modified event only says that something inside changed
            _queue(self.state, event.src_path)

    def on_deleted(self, event: FileSystemEvent) -> None:
        _queue(self.state, event.src_path)

    def on_moved(self, event: FileSystemEvent) -> None:
        _queue(self.state, event.src_path)
        _queue(self.state, event.dest_path)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _empty_file(root: str) -> Path:
    S = _server()
    return Path(S.VECGREP_HOME) / S._project_hash(root) / "empty.json"


def _load_empty(root: str) -> dict[str, tuple[float, int]]:
    import json
    try:
        data = json.loads(_empty_file(root).read_text(encoding="utf-8"))
        return {p: (float(v[0]), int(v[1])) for p, v in data.items()}
    except (OSError, ValueError, TypeError, IndexError):
        return {}


def _save_empty(state: _Root) -> None:
    import json
    target = _empty_file(state.root)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({p: list(v) for p, v in state.empty.items()}), encoding="utf-8")
        os.replace(tmp, target)
        state.empty_dirty = False
    except OSError as exc:
        _say(f"{state.root}: saving empty.json failed: {exc!r}")


def _load_known(state: _Root, store) -> None:
    if state.known is None:
        state.known = {p: (s["mtime"], s["size"]) for p, s in store.get_file_stats().items()}


def _drop(state: _Root, store, fp_str: str, gone: list[str]) -> None:
    if state.empty.pop(fp_str, None) is not None:
        state.empty_dirty = True
    if fp_str in state.known:
        store.delete_file_chunks(fp_str)
        del state.known[fp_str]
        state.files_dropped += 1
    gone.append(fp_str)


def _index_file(state: _Root, store, provider, fp: Path, changed: list[str], gone: list[str]) -> None:
    S = _server()
    fp_str = str(fp)
    try:
        st = fp.stat()
    except OSError:
        _drop(state, store, fp_str, gone)
        return
    try:
        rel = str(fp.relative_to(state.root))
    except ValueError:
        rel = fp_str
    if S._should_skip_file(fp) or S._is_ignored_by_gitignore(rel, state.gitignore, False):
        _drop(state, store, fp_str, gone)
        return
    current = (st.st_mtime, st.st_size)
    if state.known.get(fp_str) == current or state.empty.get(fp_str) == current:
        return
    # Fork addition: every source file read again from disk is logged with the reason.
    _say(f"reread {fp_str}: disk {current}, indexed {state.known.get(fp_str) or state.empty.get(fp_str)}")
    file_hash = S._sha256_file(fp)
    chunks = S.chunk_file(fp_str)
    if not chunks:
        if fp_str in state.known:
            store.delete_file_chunks(fp_str)
            del state.known[fp_str]
            state.files_dropped += 1
        state.empty[fp_str] = current
        state.empty_dirty = True
        changed.append(fp_str)  # the graph keeps a file node for it
        return
    if state.empty.pop(fp_str, None) is not None:
        state.empty_dirty = True
    rows = [{"file_path": fp_str, "start_line": c.start_line, "end_line": c.end_line, "content": c.content,
             "file_hash": file_hash, "chunk_hash": S._sha256_str(c.content), "mtime": st.st_mtime,
             "size": st.st_size} for c in chunks]
    texts = [c.content for c in chunks]
    step = provider.batch_size
    vecs = np.concatenate([provider.embed(texts[i:i + step]) for i in range(0, len(texts), step)])
    store.replace_file_chunks(fp_str, rows, vecs)
    state.known[fp_str] = (st.st_mtime, st.st_size)
    state.files_written += 1
    changed.append(fp_str)


def _walk(state: _Root, folder: Path) -> list[Path]:
    """Indexable files under folder, with the root's skip rules and gitignore (paths relative to the root)."""
    S = _server()
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        here = Path(dirpath)
        kept = []
        for d in dirnames:
            if d in S.ALWAYS_SKIP_DIRS:
                continue
            try:
                rel = str((here / d).relative_to(state.root))
            except ValueError:
                continue
            if not S._is_ignored_by_gitignore(rel, state.gitignore, True):
                kept.append(d)
        dirnames[:] = kept
        for name in filenames:
            fp = here / name
            if _relevant(state, str(fp)):
                files.append(fp)
    return files


def _apply(state: _Root, store, provider, path: str, changed: list[str], gone: list[str]) -> None:
    """Bring the index of one queued path in line with the disk: a file, a folder (created or moved in), or a path
    that no longer exists (a deleted file or folder)."""
    fp = Path(path)
    if fp.is_file():
        _index_file(state, store, provider, fp, changed, gone)
        return
    prefix = path.rstrip("\\/") + os.sep
    under = [p for p in state.known if p.startswith(prefix)]
    if fp.is_dir():
        present = _walk(state, fp)
        names = {str(p) for p in present}
        for p in under:
            if p not in names:
                _drop(state, store, p, gone)
        for p in present:
            _index_file(state, store, provider, p, changed, gone)
        return
    if path in state.known:
        _drop(state, store, path, gone)
    else:
        gone.append(path)
    for p in under:
        _drop(state, store, p, gone)


def _write(state: _Root, paths: list[str], lock_timeout: float) -> bool:
    """Index paths under the root lock. Returns False (and queues the paths again) when the lock stayed busy."""
    S = _server()
    lock = S._get_index_lock(state.root)
    if not lock.acquire(timeout=max(0.01, lock_timeout)):
        with _COND:
            for p in paths:
                state.pending.setdefault(p, 0.0)
        return False
    try:
        if not paths:
            return True
        changed: list[str] = []
        gone: list[str] = []
        started = time.monotonic()
        with S._get_store(state.root) as store:
            # Fork addition: a root that was never built holds an empty table of the
            # default width; the first build in _reconcile makes the right one and takes these files too.
            if store._get_meta("provider") is None and store._table.count_rows() == 0:
                return True
            _load_known(state, store)
            provider = S._provider_for_store(store)
            state.batch_left = len(paths)
            for p in paths:
                state.current = p
                try:
                    _apply(state, store, provider, p, changed, gone)
                except Exception as exc:  # noqa: BLE001 - one bad file must not stop the others; it is logged
                    state.errors += 1
                    _say(f"{state.root}: {p} failed: {exc!r}")
                state.batch_left -= 1
                state.wave_done += 1
            if changed or gone:
                store.touch_last_indexed()
        if state.empty_dirty:
            _save_empty(state)
        if changed or gone:
            with _COND:
                state.graph_changed.update(changed)
                state.graph_gone.update(g for g in gone if g not in changed)
                if not state.graph_since:
                    state.graph_since = time.monotonic()
            state.last_write = time.strftime("%H:%M:%S")
            _say(f"{state.root}: {len(changed)} file(s) indexed, {len(gone)} path(s) removed "
                 f"({time.monotonic() - started:.2f} s)")
        return True
    finally:
        state.current = ""
        state.batch_left = 0
        with _COND:
            if not state.pending and state.busy <= 1:
                state.wave_done = 0
        lock.release()


def _flush_graph(state: _Root, lock_timeout: float) -> None:
    S = _server()
    with _COND:
        if not state.graph_changed and not state.graph_gone:
            return
        changed, gone = set(state.graph_changed), set(state.graph_gone)
        state.graph_changed.clear()
        state.graph_gone.clear()
        state.graph_since = 0.0
    gs = S._get_graph_store(state.root)
    if not gs.exists():
        return
    lock = S._get_index_lock(state.root)
    if not lock.acquire(timeout=max(0.01, lock_timeout)):
        with _COND:
            state.graph_changed |= changed
            state.graph_gone |= gone
            state.graph_since = state.graph_since or time.monotonic()
        return
    try:
        files = [Path(p) for p in changed if Path(p).is_file()]
        gone |= {p for p in changed if not Path(p).exists()}
        started = time.monotonic()
        stats = gs.update_files(files, sorted(gone), Path(state.root))
        _say(f"{state.root}: graph {len(files)} file(s) parsed, {len(gone)} removed, "
             f"{stats['nodes']} nodes ({time.monotonic() - started:.2f} s)")
    except Exception as exc:  # noqa: BLE001 - logged; the next full index_graph rebuilds the graph
        state.errors += 1
        _say(f"{state.root}: graph update failed: {exc!r}")
    finally:
        lock.release()


def _take(state: _Root, now: float, all_due: bool, limit: int) -> list[str]:
    """Pop up to limit queued paths (only those past DEBOUNCE unless all_due). Caller holds _COND."""
    due = [p for p, t in state.pending.items() if all_due or now - t >= DEBOUNCE][:limit]
    for p in due:
        del state.pending[p]
    if due:
        state.busy += 1
    return due


def _worker() -> None:
    while True:
        try:
            work: list[tuple[_Root, list[str]]] = []
            with _COND:
                _COND.wait(timeout=POLL)
                now = time.monotonic()
                for state in _ROOTS.values():
                    paths = _take(state, now, False, BATCH_FILES)
                    if paths:
                        work.append((state, paths))
            for state, paths in work:
                try:
                    _write(state, paths, lock_timeout=600.0)
                finally:
                    with _COND:
                        state.busy -= 1
                        _COND.notify_all()
            now = time.monotonic()
            for state in list(_ROOTS.values()):
                if state.graph_since and now - state.graph_since >= GRAPH_DELAY:
                    _flush_graph(state, lock_timeout=600.0)
        except Exception as exc:  # noqa: BLE001 - the worker must keep running; logged
            _say(f"worker error: {exc!r}")
            time.sleep(1.0)


# ---------------------------------------------------------------------------
# Reconcile pass
# ---------------------------------------------------------------------------


def _reconcile(state: _Root) -> str:
    S = _server()
    root = Path(state.root)
    state.phase = "scan"
    state.gitignore = S._load_gitignore(root)
    lock = S._get_index_lock(state.root)
    # Fork addition: on a new machine or after a deleted index the root is built here,
    # vectors, keyword index and graph, so nobody has to call index_codebase and index_graph by hand.
    with lock:
        with S._get_store(state.root) as store:
            never_built = store._get_meta("provider") is None
    if never_built:
        state.phase = "index"
        _say(f"{state.root}: first build: {S._do_index(state.root)}")
        graph = S._get_graph_store(state.root)
        if not graph.exists():
            with lock:
                stats = graph.build(S._walk_files(root, state.gitignore), root)
            _say(f"{state.root}: first graph: {stats['nodes']} nodes, {stats['edges']} edges")
        state.phase = "scan"
    with lock:
        with S._get_store(state.root) as store:
            stats = store.get_file_stats()
        state.known = {p: (s["mtime"], s["size"]) for p, s in stats.items()}
        indexed = dict(state.known)
    on_disk: dict[str, tuple[float, int]] = {}
    for fp in S._walk_files(root, state.gitignore):
        try:
            st = fp.stat()
        except OSError:
            continue
        on_disk[str(fp)] = (st.st_mtime, st.st_size)
    stale = [p for p, v in on_disk.items() if indexed.get(p) != v and state.empty.get(p) != v]
    gone = [p for p in indexed if p not in on_disk]
    with _COND:
        for p in stale + gone:
            state.pending.setdefault(p, 0.0)
        _COND.notify_all()
    state.phase = "index"
    deadline = time.monotonic() + 1800.0
    while time.monotonic() < deadline:
        with _COND:
            if not state.pending and not state.busy:
                break
            _COND.wait(timeout=1.0)
    state.phase = "compact"
    with lock:
        with S._get_store(state.root) as store:
            for table in (store._table, store._meta_table, getattr(store, "_file_stats_table", None)):
                if table is not None:
                    neon.cleanup_versions(table)
            # Fork addition: a table past neon.EXACT_ROW_LIMIT gets its ANN index here once.
            built = neon.ensure_vector_index(store._table)
    return (f"{len(on_disk)} file(s) on disk, {len(stale)} changed, {len(gone)} gone"
            + (", vector index built" if built else ""))


def _tree_bytes(folder: Path) -> int:
    total = 0
    for dirpath, _, filenames in os.walk(folder):
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total


def _sweep_home() -> None:
    """Size every index folder under VECGREP_HOME and compact the ones no live root writes.

    Fork addition: the reconcile pass
    compacted only the live roots, so an index written by index_codebase for any other path kept every version it wrote
    until the next write of that path (223 GB once, see vecgrep.server._do_index). This pass logs, per folder, the
    root it belongs to and its bytes by part (data, _versions, _indices, _deletions, _transactions), then runs
    neon.cleanup_versions on every table of a folder that is not a live root. Folders are never deleted here.
    """
    S = _server()
    home = Path(S.VECGREP_HOME)
    if not home.is_dir():
        return
    names = {S._project_hash(r): r for r in _ROOTS}
    for r in S._load_watched_paths():
        names.setdefault(S._project_hash(r), r)
    started = time.monotonic()
    total = 0
    folders = sorted(p for p in home.iterdir() if p.is_dir())
    report: list[dict] = []
    with _STATS_LOCK:
        _HOME.update(done=0, total=len(folders), current="")
    for number, folder in enumerate(folders):
        with _STATS_LOCK:
            _HOME.update(done=number, current=folder.name)
        root = names.get(folder.name, "")
        db = folder / "lancedb"
        compacted = ""
        if db.is_dir() and root not in _ROOTS:
            try:
                import lancedb

                conn = lancedb.connect(str(db))
                before = _tree_bytes(db)
                for table in conn.list_tables().tables:
                    neon.cleanup_versions(conn.open_table(table))
                freed = before - _tree_bytes(db)
                compacted = f", compacted {freed / 2**20:.0f} MB"
                with _STATS_LOCK:
                    _HOME["freed"] += max(0, freed)
            except Exception as exc:  # noqa: BLE001 - one bad folder must not stop the sweep; logged
                compacted = f", compaction failed: {exc!r}"
        parts: dict[str, int] = {}
        if db.is_dir():
            for table_dir in db.iterdir():
                for part in (table_dir.iterdir() if table_dir.is_dir() else []):
                    key = part.name if part.is_dir() else "files"
                    parts[key] = parts.get(key, 0) + (_tree_bytes(part) if part.is_dir() else part.stat().st_size)
        size = _tree_bytes(folder)
        total += size
        shown = ", ".join(f"{k} {v / 2**20:.0f}" for k, v in sorted(parts.items(), key=lambda kv: -kv[1]))
        report.append({"name": folder.name, "root": root, "bytes": size})
        _say(f"home {folder.name} {root or '(no live or watched root)'}: {size / 2**20:.0f} MB ({shown}){compacted}")
    seconds = time.monotonic() - started
    with _STATS_LOCK:
        _HOME.update(done=len(folders), total=0, current="", bytes=total, at=time.time(), seconds=seconds,
                     roots={f["root"]: f["bytes"] for f in report if f["root"]},
                     folders=sorted(report, key=lambda f: -f["bytes"])[:24])
    _say(f"home total {total / 2**30:.2f} GB ({seconds:.0f} s)")


def _reconcile_loop(seconds: int) -> None:
    while True:
        states = list(_ROOTS.values())
        for number, state in enumerate(states):
            with _STATS_LOCK:
                _PASS.update(root=state.root, done=number, total=len(states), next_at=0.0)
            started = time.monotonic()
            io = process_io()
            try:
                result = _reconcile(state)
                done = process_io()
                state.last_pass = result
                state.last_pass_at = time.time()
                _say(f"reconcile {state.root}: {result} ({time.monotonic() - started:.0f} s, "
                     f"read {(done[0] - io[0]) / 2**20:.1f} MB, wrote {(done[1] - io[1]) / 2**20:.1f} MB)")
            except Exception as exc:  # noqa: BLE001 - one failing root must not stop the others; logged
                state.errors += 1
                _say(f"reconcile {state.root} failed: {exc!r}")
            finally:
                state.phase = ""
        with _STATS_LOCK:
            _PASS.update(root="", done=0, total=0)
        try:
            _server()._prune_content_cache()
            _sweep_home()
        except Exception as exc:  # noqa: BLE001 - logged; the next pass tries again
            _say(f"home sweep failed: {exc!r}")
        with _STATS_LOCK:
            _PASS["next_at"] = time.time() + seconds
        time.sleep(seconds)


# ---------------------------------------------------------------------------
# Public interface used by vecgrep.server
# ---------------------------------------------------------------------------


def start(roots: list[str], refresh_seconds: int) -> None:
    S = _server()
    for r in roots:
        root = str(Path(r).resolve())
        if root in _ROOTS or not Path(root).is_dir():
            continue
        state = _Root(root)
        state.gitignore = S._load_gitignore(Path(root))
        observer = Observer()
        observer.schedule(_Handler(state), root, recursive=True)
        observer.daemon = True
        observer.start()
        state.observer = observer
        _ROOTS[root] = state
        _say(f"watching {root}")
    threading.Thread(target=_serve_stats, daemon=True, name="vecgrep-stats").start()
    threading.Thread(target=_worker, daemon=True, name="vecgrep-live").start()
    if refresh_seconds > 0:
        threading.Thread(target=_reconcile_loop, args=(refresh_seconds,), daemon=True,
                         name="vecgrep-reconcile").start()


def watching(root: str) -> bool:
    return root in _ROOTS


def invalidate(root: str) -> None:
    """The stock indexer wrote the root (index_codebase); reload the indexed file list on the next write."""
    state = _ROOTS.get(root)
    if state is not None:
        state.known = None


@timed("wait")
def before_search(root: str, graph: bool = False) -> str:
    """Index everything still queued for root, waiting for a batch the worker is writing. Returns a note for the
    result text when files are still not indexed after FLUSH_TIMEOUT (empty when the index is current)."""
    state = _ROOTS.get(root)
    if state is None:
        return ""
    deadline = time.monotonic() + FLUSH_TIMEOUT
    while time.monotonic() < deadline:
        with _COND:
            paths = _take(state, time.monotonic(), True, BATCH_FILES * 4)
            if not paths and not state.busy:
                break
            if not paths:
                _COND.wait(timeout=0.1)
                continue
        try:
            if not _write(state, paths, lock_timeout=deadline - time.monotonic()):
                break
        finally:
            with _COND:
                state.busy -= 1
                _COND.notify_all()
    if graph:
        _flush_graph(state, lock_timeout=max(0.01, deadline - time.monotonic()))
    with _COND:
        left = sorted(state.pending)
    if not left:
        return ""
    shown = ", ".join(left[:5]) + (" ..." if len(left) > 5 else "")
    return (f"Note: {len(left)} changed path(s) under this root are not indexed yet (index catching up); search them "
            f"with Read directly: {shown}\n")


def _indexed_stats(root: str, paths: set[str]) -> dict[str, tuple[float, int]]:
    S = _server()
    if not paths:
        return {}
    quoted = ", ".join("'" + p.replace("'", "''") + "'" for p in paths)
    with S._get_store(root) as store:
        rows = store._file_stats_table.search().where(f"file_path IN ({quoted})").limit(None).to_list()
    return {r["file_path"]: (r["mtime"], r["size"]) for r in rows}


def stale_files(root: str, hits: list[dict]) -> set[str]:
    """Files of hits whose disk copy differs from the indexed copy (or that no longer exist)."""
    paths = {h["file_path"] for h in hits}
    indexed = _indexed_stats(root, paths)
    stale: set[str] = set()
    for p in paths:
        try:
            st = os.stat(p)
        except OSError:
            stale.add(p)
            continue
        if indexed.get(p) != (st.st_mtime, st.st_size):
            stale.add(p)
    return stale


@timed("retrieve")
def fresh(root: str, retrieve) -> tuple[list[dict], set[str]]:
    """Run retrieve(); if a hit's file changed on disk, index it again and run retrieve() once more.
    Returns the hits and the set of hit files that are still not current (to be marked in the result)."""
    hits = retrieve()
    stale = stale_files(root, hits)
    if not stale:
        return hits, set()
    state = _ROOTS.get(root) or _Root(root)
    if root not in _ROOTS:
        S = _server()
        state.gitignore = S._load_gitignore(Path(root))
    with _COND:
        state.busy += 1
    try:
        _write(state, sorted(stale), lock_timeout=FLUSH_TIMEOUT)
    finally:
        with _COND:
            state.busy -= 1
            _COND.notify_all()
    hits = retrieve()
    return hits, stale_files(root, hits)


STALE_MARK = "  [file changed after indexing: Read it before acting on these lines]"


def status(root: str) -> str:
    state = _ROOTS.get(root)
    if state is None:
        return "not watched (index follows the disk only through index_codebase)"
    with _COND:
        pending = len(state.pending)
    return (f"watching; {pending} path(s) queued; {state.files_written} file(s) indexed and {state.files_dropped} "
            f"removed since start; last write {state.last_write or 'none'}; {state.errors} error(s)")

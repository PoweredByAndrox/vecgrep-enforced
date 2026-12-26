"""FastMCP server exposing VecGrep tools."""

from __future__ import annotations

import atexit
import fnmatch
import gc
import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from mcp.server.fastmcp import FastMCP
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from vecgrep.chunker import chunk_file
from vecgrep.embedder import EmbeddingProvider, _detect_device, get_provider
from vecgrep.graph import GraphStore
from vecgrep.store import SESSION, VectorStore
from vecgrep import live
from vecgrep import neon
from vecgrep.ignore import GitIgnore
from vecgrep.embedder import MODEL_NAME, LocalProvider

_log = logging.getLogger(__name__)


def _stop_all_observers() -> None:
    """Stop all background watchdog threads on process exit."""
    for observer in list(_OBSERVER_REGISTRY.values()):
        try:
            observer.stop()
            observer.join(timeout=2)
        except Exception:
            pass
    _OBSERVER_REGISTRY.clear()

# ---------------------------------------------------------------------------
# MCP server setup
# ---------------------------------------------------------------------------

mcp = FastMCP("vecgrep")


def _threaded_tool(fn):
    """Register fn as an MCP tool whose sync body runs in a worker thread.

    FastMCP calls a sync tool directly on the asyncio loop, so one
    long search or index pass on the shared HTTP server stopped the accept loop for every other session (connects
    timed out while the port was still listening). The wrapper keeps the signature and docstring for the schema.
    """
    import functools

    import anyio

    def traced(*args, **kwargs):
        # Fork addition: one log line per tool call with its time and the disk bytes
        # the server process read and wrote meanwhile (process-wide, so concurrent work is counted too).
        import time

        before = live.process_io()
        started = time.perf_counter()
        call = live.call_begin(fn.__name__, kwargs)
        result = None
        try:
            result = fn(*args, **kwargs)
            return result
        finally:
            after = live.process_io()
            seconds = time.perf_counter() - started
            # Also shown live by the web and console dashboards.
            live.call_end(call, seconds, after[0] - before[0], after[1] - before[1],
                          isinstance(result, str) and not result.startswith("Error"), result)
            live.say(f"tool {fn.__name__} {kwargs.get('path', '')} {seconds:.2f} s, "
                     f"read {(after[0] - before[0]) / 2**20:.1f} MB, wrote {(after[1] - before[1]) / 2**20:.1f} MB")

    @functools.wraps(fn)
    async def runner(*args, **kwargs):
        return await anyio.to_thread.run_sync(functools.partial(traced, *args, **kwargs))

    return mcp.tool()(runner)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Fork addition: VECGREP_HOME moves the index store (another drive, or a throwaway folder for tests).
VECGREP_HOME = Path(os.environ.get("VECGREP_HOME") or Path.home() / ".vecgrep")
_WATCH_STATE_FILE = VECGREP_HOME / "watched.json"

ALWAYS_SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".env",
    "dist",
    "build",
    "target",
    ".next",
    ".nuxt",
    "coverage",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "eggs",
    ".eggs",
    "htmlcov",
}

ALWAYS_SKIP_PATTERNS = [
    "*.min.js",
    "*.bundle.js",
    "*.lock",
    "*.pyc",
    "*.class",
    "*.o",
    "*.so",
    "*.dylib",
    "*.dll",
    "*.exe",
    "*.DS_Store",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.svg",
    "*.ico",
    "*.pdf",
    "*.zip",
    "*.tar",
    "*.gz",
    "*.whl",
    "*.egg",
]

SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".rs", ".go",
    ".java", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp",
    ".rb", ".swift", ".kt", ".cs", ".md", ".txt", ".yaml",
    ".yml", ".toml", ".json", ".sh", ".bash", ".zsh",
    ".fish", ".html", ".css", ".scss", ".less", ".sql",
    ".graphql", ".proto", ".tf", ".hcl", ".dockerfile",
    ".vue", ".svelte",
    # Fork addition: shader, include, script and build sources.
    ".hlsl", ".hlsli", ".fx", ".fxh", ".inc", ".inl", ".asm", ".lua", ".ps1", ".psm1",
    ".bat", ".cmd", ".cmake", ".xml", ".meta",
    # Fork addition: PHP sources and Blade
    # templates (*.blade.php). Without it the whole Laravel backend of a root stayed outside every search.
    ".php",
    # Fork addition: the script
    # language sources (.sc) and headers (.sch) of a PROC/FUNC script language. No tree-sitter
    # grammar exists for them, so vecgrep.sc_chunk cuts them by routine.
    ".sc", ".sch",
    # Fork addition: Node ES and CommonJS modules and Sass sources.
    ".mjs", ".cjs", ".sass",
}

# Fork change: the ceiling comes from VECGREP_MAX_FILE_BYTES. The
# 512 KB default hides larger hand-written sources from every search.
MAX_FILE_BYTES = int(os.environ.get("VECGREP_MAX_FILE_BYTES", str(512 * 1024)))  # skip very large files


def _parse_ext_ceilings(value: str) -> dict[str, int]:
    """'.sc=8388608;.sch=8388608' -> {'.sc': 8388608, '.sch': 8388608}."""
    out: dict[str, int] = {}
    for entry in value.split(";"):
        ext, _, size = entry.partition("=")
        if ext.strip() and size.strip():
            out[ext.strip().lower()] = int(size.strip())
    return out


# Fork addition: per-type ceilings from VECGREP_MAX_FILE_BYTES_EXT. A type with very
# large hand-written files can get a higher ceiling while every other type keeps VECGREP_MAX_FILE_BYTES.
MAX_FILE_BYTES_EXT = _parse_ext_ceilings(os.environ.get("VECGREP_MAX_FILE_BYTES_EXT", ""))
EMBED_BATCH = 64

# ---------------------------------------------------------------------------
# Per-path indexing locks
# ---------------------------------------------------------------------------

_LOCK_REGISTRY: dict[str, threading.Lock] = {}
_LOCK_REGISTRY_LOCK = threading.Lock()
_MERKLE_LOCK = threading.Lock()


def _get_index_lock(path: str) -> threading.Lock:
    """Return (and create if needed) a per-path threading.Lock."""
    with _LOCK_REGISTRY_LOCK:
        if path not in _LOCK_REGISTRY:
            _LOCK_REGISTRY[path] = threading.Lock()
        return _LOCK_REGISTRY[path]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _project_hash(path: str) -> str:
    return hashlib.sha256(path.encode()).hexdigest()[:16]


def _get_store(path: str, dims: int = 384) -> VectorStore:
    index_dir = VECGREP_HOME / _project_hash(path)
    store = VectorStore(index_dir, dims=dims)
    store.root = path  # fork addition: path words of the terms column are taken relative to the root
    return store


# Fork addition: one GraphStore per root for the life of the server, so the graph
# file is parsed once instead of on every graph or hybrid search; it is parsed again only
# when graph.json changed on disk (GraphStore.reload_if_changed).
_GRAPH_STORES: dict[str, GraphStore] = {}


def _get_graph_store(path: str) -> GraphStore:
    with _LOCK_REGISTRY_LOCK:
        gs = _GRAPH_STORES.get(path)
        if gs is None:
            gs = _GRAPH_STORES[path] = GraphStore(VECGREP_HOME / _project_hash(path))
    gs.reload_if_changed()
    return gs


# Fork addition: one cached LocalProvider per model, so a model loads once per server
# process (the stock code built a new provider, and loaded the model again, on every search), and a search embeds
# the query with the model the index was built with.
_LOCAL_PROVIDERS: dict[str, LocalProvider] = {}
_LOCAL_PROVIDERS_LOCK = threading.Lock()


def _local_provider(model: str | None) -> LocalProvider:
    name = model if model and model != "unknown" else MODEL_NAME
    with _LOCAL_PROVIDERS_LOCK:
        if name not in _LOCAL_PROVIDERS:
            _LOCAL_PROVIDERS[name] = LocalProvider(name)
        return _LOCAL_PROVIDERS[name]


def _provider_for_store(store: VectorStore) -> EmbeddingProvider:
    meta = store.get_provider_meta()
    if meta["provider"] in ("local", "unknown"):
        return _local_provider(meta.get("model"))
    return get_provider(meta["provider"])


def _sha256_file(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _load_gitignore(root: Path) -> GitIgnore:
    # Fork addition: git's own rules ('!' re-includes, anchored and folder-only
    # patterns, nested .gitignore files), then .vecgrepignore; see vecgrep/ignore.py.
    return GitIgnore(root)


# ---------------------------------------------------------------------------
# Provider resolution
# ---------------------------------------------------------------------------


def _resolve_provider(path: str, requested: str | None, force: bool) -> EmbeddingProvider:
    """Determine which provider to use and enforce the per-project lock.

    Rules:
    - If no stored provider (fresh/pre-BYOK index), use *requested* or 'local'.
    - If stored provider matches *requested* (or *requested* is None), use stored.
    - If stored differs from *requested* and force=False → raise RuntimeError.
    - If stored differs and force=True → allow switch (caller must recreate table).
    """
    with _get_store(path) as store:
        # Read the raw meta key; None means the index was never built or predates BYOK
        raw_stored = store._get_meta("provider")
        stored_model = store._get_meta("model")

    # No explicitly stored provider → treat as unset (fresh or pre-BYOK index)
    if raw_stored is None or raw_stored == "unknown":
        if (requested or "local") == "local":
            return _local_provider(None)
        return get_provider(requested)

    stored_provider = raw_stored
    effective = requested or stored_provider

    if requested and stored_provider != requested and not force:
        raise RuntimeError(
            f"Index was built with provider '{stored_provider}'. "
            f"Switching to '{requested}' requires force=True to rebuild the index."
        )

    if effective == "local":
        # A forced rebuild takes the configured model; an incremental run keeps the model the index was built with.
        return _local_provider(None if force else stored_model)
    return get_provider(effective)


# ---------------------------------------------------------------------------
# Merkle Tree Change Detection
# ---------------------------------------------------------------------------


def _project_dir(root: str) -> Path:
    d = VECGREP_HOME / _project_hash(root)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _build_merkle_tree(root: Path, gitignore: list[str]) -> dict[str, str]:
    tree: dict[str, str] = {}

    def _hash_dir(dirpath: Path) -> str:
        child_hashes: list[str] = []
        try:
            entries = sorted(dirpath.iterdir())
        except PermissionError:
            return ""

        for entry in entries:
            try:
                rel = str(entry.relative_to(root))
            except ValueError:
                rel = str(entry)
            try:
                is_dir = entry.is_dir()
                is_file = entry.is_file()
            except OSError:
                continue
            if is_dir:
                if entry.name in ALWAYS_SKIP_DIRS or entry.name.startswith("."):
                    continue
                if _is_ignored_by_gitignore(rel, gitignore, True):
                    continue
                dh = _hash_dir(entry)
                if dh:
                    child_hashes.append(dh)
            elif is_file:
                if _is_ignored_by_gitignore(rel, gitignore, False) or _should_skip_file(entry):
                    continue
                try:
                    st = entry.stat()
                    h = hashlib.sha256(f"{st.st_mtime}:{st.st_size}".encode()).hexdigest()
                except OSError:
                    continue
                tree[str(entry)] = h
                child_hashes.append(h)

        if child_hashes:
            dir_hash = hashlib.sha256("".join(child_hashes).encode()).hexdigest()
        else:
            dir_hash = ""
        if dir_hash:
            tree[str(dirpath)] = dir_hash
        return dir_hash

    _hash_dir(root)
    return tree


def _save_merkle_tree(root: str, tree: dict[str, str]) -> None:
    path = _project_dir(root) / "merkle.json"
    path.write_text(json.dumps(tree))


def _load_merkle_tree(root: str) -> dict[str, str]:
    path = _project_dir(root) / "merkle.json"
    if path.exists():
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _find_changed_files(old_tree: dict[str, str], new_tree: dict[str, str]) -> list[Path]:
    changed: list[Path] = []
    for path_str, new_hash in new_tree.items():
        p = Path(path_str)
        if p.is_file() and old_tree.get(path_str) != new_hash:
            changed.append(p)
    return changed


def _merkle_sync(path_str: str) -> str:
    root = Path(path_str).resolve()
    gitignore = _load_gitignore(root)

    old_tree = _load_merkle_tree(str(root))
    new_tree = _build_merkle_tree(root, gitignore)

    root_str = str(root)
    if old_tree.get(root_str) == new_tree.get(root_str):
        _save_merkle_tree(root_str, new_tree)
        _ensure_watcher(root, gitignore)
        return "No changes detected"

    changed = _find_changed_files(old_tree, new_tree)
    if not changed:
        _save_merkle_tree(root_str, new_tree)
        _ensure_watcher(root, gitignore)
        return "No file changes detected"

    # Auto-read stored provider; do not pass provider param so it defaults to stored
    result = _do_index(path_str, force=False, watch=True, provider=None)
    return result


# ---------------------------------------------------------------------------
# Watch State Persistence
# ---------------------------------------------------------------------------


def _save_watched_paths() -> None:
    paths = list(_OBSERVER_REGISTRY.keys())
    _WATCH_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _WATCH_STATE_FILE.write_text(json.dumps(paths))


def _load_watched_paths() -> list[str]:
    if _WATCH_STATE_FILE.exists():
        try:
            return json.loads(_WATCH_STATE_FILE.read_text())
        except (json.JSONDecodeError, OSError):
            return []
    return []


# ---------------------------------------------------------------------------
# Background File Watcher
# ---------------------------------------------------------------------------

_OBSERVER_REGISTRY: dict[str, Observer] = {}
atexit.register(_stop_all_observers)


class LiveSyncHandler(FileSystemEventHandler):
    def __init__(self, root_path: str, gitignore_patterns: list[str]):
        self.root_path = root_path
        self.gitignore_patterns = gitignore_patterns
        self._debounce_timers: dict[str, threading.Timer] = {}
        self._debounce_delay = 2.0  # seconds

    def _process_file(self, file_path_str: str) -> None:
        file_path = Path(file_path_str)
        if not file_path.exists() or not file_path.is_file():
            return

        try:
            rel = str(file_path.relative_to(self.root_path))
        except ValueError:
            rel = str(file_path)

        if _is_ignored_by_gitignore(rel, self.gitignore_patterns) or _should_skip_file(file_path):
            return

        # Read stored provider — skip live sync for non-local providers (cost risk)
        with _get_store(self.root_path) as store:
            provider_name = store.get_provider_meta()["provider"]
        if provider_name not in ("local", "unknown"):
            _log.warning(
                "LiveSync skipped for %s: provider '%s' is not local",
                file_path_str, provider_name,
            )
            return

        emb_provider = get_provider("local")

        # Perform targeted index for this single file
        lock = _get_index_lock(self.root_path)
        if not lock.acquire(blocking=False):
            return  # Wait for full index to finish or let a future event pick it up

        try:
            with _get_store(self.root_path) as store:
                # Fast track: check if actually changed by stat
                # (watchdog can be trigger-happy with save sequences)
                stats = store.get_file_stats()
                fp_str = str(file_path)

                try:
                    stat_res = file_path.stat()
                    current_mtime = stat_res.st_mtime
                    current_size = stat_res.st_size
                except OSError:
                    return

                existing = stats.get(fp_str)
                if (
                    existing
                    and existing["mtime"] == current_mtime
                    and existing["size"] == current_size
                ):
                    return

                # It changed, process it
                file_hash = _sha256_file(file_path)
                chunks = chunk_file(fp_str)

                if not chunks:
                    store.delete_file_chunks(fp_str)
                    return

                rows = [
                    {
                        "file_path": fp_str,
                        "start_line": c.start_line,
                        "end_line": c.end_line,
                        "content": c.content,
                        "file_hash": file_hash,
                        "chunk_hash": _sha256_str(c.content),
                        "mtime": current_mtime,
                        "size": current_size,
                    }
                    for c in chunks
                ]
                texts = [c.content for c in chunks]

                batch_size = emb_provider.batch_size
                batch_vecs: list[np.ndarray] = []
                for i in range(0, len(texts), batch_size):
                    batch_vecs.append(emb_provider.embed(texts[i : i + batch_size]))
                vecs = np.concatenate(batch_vecs)

                store.replace_file_chunks(fp_str, rows, vecs)
                store.touch_last_indexed()

                # Update Merkle tree incrementally (global lock prevents concurrent
                # load-modify-save races across different file events)
                with _MERKLE_LOCK:
                    tree = _load_merkle_tree(self.root_path)
                    tree[fp_str] = hashlib.sha256(
                        f"{current_mtime}:{current_size}".encode()
                    ).hexdigest()
                    _save_merkle_tree(self.root_path, tree)
        except Exception:
            _log.exception("LiveSync error processing %s", file_path_str)
        finally:
            lock.release()

    def _schedule_processing(self, file_path: str) -> None:
        if file_path in self._debounce_timers:
            self._debounce_timers[file_path].cancel()

        def _run_and_cleanup() -> None:
            self._process_file(file_path)
            self._debounce_timers.pop(file_path, None)

        timer = threading.Timer(self._debounce_delay, _run_and_cleanup)
        self._debounce_timers[file_path] = timer
        timer.start()

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._schedule_processing(event.src_path)

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._schedule_processing(event.src_path)

    def on_deleted(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            root = self.root_path
            fp = event.src_path
            if fp in self._debounce_timers:
                self._debounce_timers[fp].cancel()

            def _run_and_cleanup() -> None:
                self._delete_file(root, fp)
                self._debounce_timers.pop(fp, None)

            timer = threading.Timer(self._debounce_delay, _run_and_cleanup)
            self._debounce_timers[fp] = timer
            timer.start()

    def _delete_file(self, root: str, file_path: str) -> None:
        lock = _get_index_lock(root)
        if lock.acquire(blocking=False):
            try:
                with _get_store(root) as store:
                    store.delete_file_chunks(file_path)
            finally:
                lock.release()

def _ensure_watcher(root: Path, gitignore: list[str]) -> None:
    root_str = str(root)
    if live.watching(root_str):
        return  # fork addition: vecgrep.live already follows this root
    with _LOCK_REGISTRY_LOCK:
        if root_str not in _OBSERVER_REGISTRY:
            observer = Observer()
            handler = LiveSyncHandler(root_str, gitignore)
            observer.schedule(handler, root_str, recursive=True)
            observer.start()
            _OBSERVER_REGISTRY[root_str] = observer
    _save_watched_paths()


# Fork addition: folders a .gitignore hides from git whose notes and tools must still be
# searchable. VECGREP_ALSO_INDEX holds "folder=glob,glob" entries separated by ';' (for example "notes=*.md,*.py"):
# under that top folder the named file types are indexed and everything else stays ignored.
def _parse_also_index(value: str) -> dict[str, list[str]]:
    rules: dict[str, list[str]] = {}
    for entry in value.split(";"):
        folder, _, globs = entry.partition("=")
        if folder.strip() and globs.strip():
            rules[folder.strip().lower()] = [g.strip().lower() for g in globs.split(",") if g.strip()]
    return rules


ALSO_INDEX = _parse_also_index(os.environ.get("VECGREP_ALSO_INDEX", ""))


def _also_indexed(rel_path: str) -> bool | None:
    """True or False when rel_path lies under an ALSO_INDEX folder (a folder itself is always kept), else None."""
    parts = Path(rel_path).parts
    if not parts or parts[0].lower() not in ALSO_INDEX:
        return None
    if len(parts) == 1 or not Path(rel_path).suffix:
        return True
    return any(fnmatch.fnmatch(parts[-1].lower(), g) for g in ALSO_INDEX[parts[0].lower()])


def _is_ignored_by_gitignore(rel_path: str, patterns: GitIgnore, is_dir: bool | None = None) -> bool:
    also = _also_indexed(rel_path) if ALSO_INDEX else None
    if also is not None:
        return not also
    return patterns.ignored(rel_path, is_dir)


def _should_skip_file(file_path: Path) -> bool:
    name = file_path.name
    for pattern in ALWAYS_SKIP_PATTERNS:
        if fnmatch.fnmatch(name, pattern):
            return True
    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return True
    try:
        if file_path.stat().st_size > MAX_FILE_BYTES_EXT.get(file_path.suffix.lower(), MAX_FILE_BYTES):
            return True
    except OSError:
        return True
    return False


def _walk_files(root: Path, gitignore_patterns: list[str]) -> list[Path]:
    """Collect all indexable files under root."""
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        # Prune directories in-place
        dirnames[:] = [
            d for d in dirnames
            if d not in ALWAYS_SKIP_DIRS
            and not _is_ignored_by_gitignore(
                str(Path(dirpath).relative_to(root) / d), gitignore_patterns, True
            )
        ]
        for fname in filenames:
            fp = Path(dirpath) / fname
            try:
                rel = str(fp.relative_to(root))
            except ValueError:
                rel = str(fp)
            if _is_ignored_by_gitignore(rel, gitignore_patterns, False):
                continue
            if _should_skip_file(fp):
                continue
            files.append(fp)
    return files


def _do_index(
    path: str,
    force: bool = False,
    watch: bool = False,
    provider: str | None = None,
) -> str:
    root = Path(path).resolve()
    if not root.exists():
        return f"Error: path does not exist: {path}"

    # Resolve provider before acquiring lock (may raise)
    try:
        emb_provider = _resolve_provider(str(root), provider, force)
    except (RuntimeError, ValueError) as exc:
        return f"Error: {exc}"

    # Guard: cloud providers must not be used with watch=True
    if watch and emb_provider.name != "local":
        return (
            f"Error: watch=True is not supported with provider '{emb_provider.name}'. "
            "Live sync with cloud embedding providers would incur unbounded API costs. "
            "Use watch=True only with the local provider."
        )

    lock = _get_index_lock(str(root))
    if not lock.acquire(blocking=False):
        return f"Error: indexing of {path} is already in progress"

    try:
        gitignore = _load_gitignore(root)
        all_files = _walk_files(root, gitignore)
        live.job_start(str(root), len(all_files), "index_codebase")  # fork addition: progress for the console view

        with _get_store(str(root), dims=emb_provider.dims) as store:
            # If force + provider changed dims, drop and recreate the table
            stored_meta = store.get_provider_meta()
            stored_dims = stored_meta["dims"]
            # Fork addition: _resolve_provider opened the store first with the default 384 dims, which
            # created an empty 384-wide table for a new root, and every 768-wide jina row then failed to cast. An
            # empty table of the wrong width is recreated like a forced rebuild.
            if (force or store._table.count_rows() == 0) and stored_dims != emb_provider.dims:
                store.drop_and_recreate_chunks(emb_provider.dims)

            existing_stats = {} if force else store.get_file_stats()

            # Orphan cleanup: remove chunks for files no longer on disk
            all_file_strs = {str(fp) for fp in all_files}
            orphan_paths = set(existing_stats) - all_file_strs
            for p in orphan_paths:
                store.delete_file_chunks(p)

            files_changed = 0
            files_skipped = 0
            files_skipped_chunking = 0
            total_new_chunks = 0

            for fp in all_files:
                fp_str = str(fp)
                live.job_step(str(root), fp_str, files_changed, total_new_chunks)

                try:
                    stat_res = fp.stat()
                    current_mtime = stat_res.st_mtime
                    current_size = stat_res.st_size
                except OSError:
                    files_skipped += 1
                    continue

                if not force:
                    existing = existing_stats.get(fp_str)
                    if (
                        existing
                        and existing["mtime"] == current_mtime
                        and existing["size"] == current_size
                    ):
                        files_skipped += 1
                        continue

                # File changed or is new, calculate hash for metadata
                file_hash = _sha256_file(fp)
                is_existing = fp_str in existing_stats

                chunks = chunk_file(fp_str)
                if not chunks:
                    files_skipped_chunking += 1
                    # If it existed before but now has no chunks, clear it
                    if is_existing:
                        store.delete_file_chunks(fp_str)
                    continue

                rows = [
                    {
                        "file_path": fp_str,
                        "start_line": c.start_line,
                        "end_line": c.end_line,
                        "content": c.content,
                        "file_hash": file_hash,
                        "chunk_hash": _sha256_str(c.content),
                        "mtime": current_mtime,
                        "size": current_size,
                    }
                    for c in chunks
                ]
                texts = [c.content for c in chunks]

                batch_size = emb_provider.batch_size
                batch_vecs: list[np.ndarray] = []
                for i in range(0, len(texts), batch_size):
                    batch_vecs.append(emb_provider.embed(texts[i : i + batch_size]))
                vecs = np.concatenate(batch_vecs)

                if is_existing:
                    store.replace_file_chunks(fp_str, rows, vecs)
                else:
                    store.add_chunks(rows, vecs)

                files_changed += 1
                total_new_chunks += len(chunks)

            store.touch_last_indexed()
            store.set_provider_meta(emb_provider.name, emb_provider.model, emb_provider.dims)
            live.job_phase(str(root), "building the indexes and compacting")

            # Build ANN index when files changed (enables sub-linear search on large repos)
            if files_changed > 0:
                store.build_index()
            # Fork addition: the BM25 index of the terms column follows every change.
            if files_changed > 0 or orphan_paths:
                store.rebuild_terms_index()
            # Fork addition: every write drops the table versions older than neon.VERSION_KEEP. Before
            # this only the reconcile pass of the VECGREP_REFRESH_ROOTS did it, so an index of any other root kept every
            # version it wrote (one machine held about 223 GB of old versions).
            if files_changed > 0 or orphan_paths:
                for table in (store._table, store._meta_table, getattr(store, "_file_stats_table", None)):
                    if table is not None:
                        neon.cleanup_versions(table)
        live.invalidate(str(root))  # fork addition: the live sync reloads the indexed file list

        # Save Merkle tree for future change detection
        merkle = _build_merkle_tree(root, gitignore)
        _save_merkle_tree(str(root), merkle)

        # Only start the background watcher when explicitly requested
        if watch:
            _ensure_watcher(root, gitignore)

        return (
            f"Indexed {files_changed} file(s), {total_new_chunks} chunk(s) added, "
            f"{len(orphan_paths)} orphan(s) removed "
            f"({files_skipped} file(s) skipped, unchanged)"
        )
    finally:
        live.job_end(str(root))
        lock.release()


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------


@_threaded_tool
def index_codebase(
    path: str,
    force: bool = False,
    watch: bool = False,
    provider: str | None = None,
) -> str:
    """
    Index a codebase directory for semantic search.

    Walks the directory, extracts semantic code chunks using AST analysis,
    embeds them locally with sentence-transformers, and stores in a vector index.
    Subsequent calls skip unchanged files (incremental updates).

    Args:
        path: Absolute path to the codebase root directory.
        force: If True, re-index all files even if unchanged.
        watch: If True, start a background watcher for live sync on file changes.
               Not supported with cloud providers (openai, voyage, gemini).
        provider: Embedding provider to use. One of: 'local' (default), 'openai',
                  'voyage', 'gemini'. Cloud providers require the corresponding
                  env var (VECGREP_OPENAI_KEY, VECGREP_VOYAGE_KEY, VECGREP_GEMINI_KEY)
                  and optional dependency (pip install 'vecgrep[openai]' etc.).
                  Once set, switching providers requires force=True to rebuild the index.

    Returns:
        Summary: files indexed, chunks added, files skipped.
    """
    try:
        return _do_index(path, force=force, watch=watch, provider=provider)
    except Exception as e:
        return f"Error: {e}"


# Fork addition: repair of the rows an old bug lost. replace_file_chunks deleted the
# chunks an edit left unchanged (vecgrep.store._row_id), and the chunker kept no text outside functions and classes. The
# code is fixed; this brings the rows of files that did not change since in line with chunk_file, and embeds only the
# chunks that are missing. Safe to stop and run again.
def _fill_line_gaps(path: str, after: str, max_files: int) -> str:
    root_str = str(Path(path).resolve())
    with _get_store(root_str) as store:
        stats = store.get_file_stats()
        provider = _provider_for_store(store)
        picks = sorted(p for p in stats if p > after)[:max_files]
        if not picks:
            with _get_index_lock(root_str):
                store.build_index()
                store.rebuild_terms_index()
                for table in (store._table, store._meta_table, store._file_stats_table):
                    neon.cleanup_versions(table)
            return json.dumps({"next": "", "files": 0, "added": 0, "removed": 0, "skipped": 0})
        quoted = ", ".join("'" + p.replace("'", "''") + "'" for p in picks)
        held = (store._table.search().where(f"file_path IN ({quoted})", prefilter=True)
                .select(["id", "file_path", "start_line", "end_line", "chunk_hash"]).limit(None).to_list())
    by_file: dict[str, list[dict]] = {}
    for row in held:
        by_file.setdefault(row["file_path"], []).append(row)

    rows: list[dict] = []
    stale: dict[str, list[str]] = {}
    versions: dict[str, tuple[float, int]] = {}
    skipped = 0
    for p in picks:
        stat = stats[p]
        version = (stat["mtime"], stat["size"])
        try:
            st = os.stat(p)
        except OSError:
            skipped += 1
            continue
        if (st.st_mtime, st.st_size) != version:
            skipped += 1  # the live sync owns a changed file, and it indexes with the fixed code
            continue
        chunks = chunk_file(p)
        if not chunks:
            skipped += 1
            continue
        versions[p] = version
        have: dict[tuple[int, int, str], str] = {}
        for row in by_file.get(p, []):
            key = (row["start_line"], row["end_line"], row["chunk_hash"])
            if key in have:
                stale.setdefault(p, []).append(row["id"])
            else:
                have[key] = row["id"]
        for c in chunks:
            chunk_hash = _sha256_str(c.content)
            if have.pop((c.start_line, c.end_line, chunk_hash), None) is None:
                rows.append({"file_path": p, "start_line": c.start_line, "end_line": c.end_line, "content": c.content,
                             "file_hash": stat["file_hash"], "chunk_hash": chunk_hash, "mtime": version[0],
                             "size": version[1]})
        if have:
            stale.setdefault(p, []).extend(have.values())

    vecs = None
    if rows:
        texts = [r["content"] for r in rows]
        step = provider.batch_size
        vecs = np.concatenate([provider.embed(texts[i : i + step]) for i in range(0, len(texts), step)])

    added = 0
    removed = 0
    with _get_index_lock(root_str):
        # A file that changed while its chunks were embedded belongs to the live sync.
        current: set[str] = set()
        for p, version in versions.items():
            try:
                st = os.stat(p)
            except OSError:
                continue
            if (st.st_mtime, st.st_size) == version:
                current.add(p)
        skipped += len(versions) - len(current)
        with _get_store(root_str) as store:
            keep = [i for i, r in enumerate(rows) if r["file_path"] in current]
            if keep:
                store.add_chunks([rows[i] for i in keep], vecs[keep], stats=False)
                added = len(keep)
            old_ids = [i for p in current for i in stale.get(p, [])]
            if old_ids:
                escaped = ", ".join("'" + i.replace("'", "''") + "'" for i in old_ids)
                store._table.delete(f"id IN ({escaped})")
                removed = len(old_ids)
    return json.dumps({"next": picks[-1], "files": len(current), "added": added, "removed": removed, "skipped": skipped})


@_threaded_tool
def fill_line_gaps(path: str, after: str = "", max_files: int = 64) -> str:
    """
    Repair of the index rows, for maintenance only. Not a search.

    Args:
        path: Absolute path to the indexed root.
        after: The file path the previous call named as next; empty to start.
        max_files: Files to handle in this call (at most 512).

    Returns:
        JSON with next, files, added, removed, skipped; an empty next means the root is finished.
    """
    try:
        return _fill_line_gaps(path, after, max(1, min(max_files, 512)))
    except Exception as e:
        return f"Error: {e}"


# Fork addition: the deepest result a search can page to. A wider census is the find_uses tool.
MAX_WINDOW = 1000
FIND_USES_ROW_LIMIT = 2_000_000

# Fork addition: find_uses scanned the whole text column on every call (about
# 108 MB for one large root). The text of the roots in use is kept in memory per table version, so a repeated census reads
# nothing; any write to the table changes its version and the next census loads the text again. Limited by
# VECGREP_FIND_USES_CACHE_MB (least recently used root goes first) and freed after FIND_USES_CACHE_IDLE seconds unused.
FIND_USES_CACHE_BYTES = int(os.environ.get("VECGREP_FIND_USES_CACHE_MB", "1024")) * 2**20
FIND_USES_CACHE_IDLE = 900.0
GRAPH_CACHE_IDLE = 600.0  # seconds without a search or an update until a graph leaves the memory
_CONTENT_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_CONTENT_CACHE_LOCK = threading.Lock()


def _content_table(root: str, store: VectorStore):
    version = store._table.version
    with _CONTENT_CACHE_LOCK:
        held = _CONTENT_CACHE.get(root)
        if held is not None and held["version"] == version:
            held["used"] = time.monotonic()
            _CONTENT_CACHE.move_to_end(root)
            return held["table"]
        table = store._table.search().select(["file_path", "start_line", "content"]).limit(FIND_USES_ROW_LIMIT).to_arrow()
        _CONTENT_CACHE.pop(root, None)
        if table.nbytes <= FIND_USES_CACHE_BYTES:
            _CONTENT_CACHE[root] = {"version": version, "table": table, "used": time.monotonic()}
            while sum(h["table"].nbytes for h in _CONTENT_CACHE.values()) > FIND_USES_CACHE_BYTES:
                _CONTENT_CACHE.popitem(last=False)
        return table


def _prune_content_cache() -> None:
    """Called by the reconcile pass: a root not searched for a while gives its memory back."""
    limit = time.monotonic() - FIND_USES_CACHE_IDLE
    with _CONTENT_CACHE_LOCK:
        for root in [r for r, h in _CONTENT_CACHE.items() if h["used"] < limit]:
            del _CONTENT_CACHE[root]
        held = sum(h["table"].nbytes for h in _CONTENT_CACHE.values())
    # Fork addition: text tables dropped above stay in Arrow's pool; give them back and log what is held.
    pool = pa.default_memory_pool()
    before = pool.bytes_allocated()
    pool.release_unused()
    dropped = [Path(r).name for r, gs in list(_GRAPH_STORES.items()) if gs.drop_if_idle(GRAPH_CACHE_IDLE)]
    if dropped:
        gc.collect()
    graphs = [Path(r).name for r, gs in list(_GRAPH_STORES.items()) if gs._G is not None]
    live._say(f"memory: find_uses {held / 2**20:.0f} MB, arrow {before / 2**20:.0f} MB (peak {(pool.max_memory() or 0) / 2**20:.0f}), "
              f"index caches {SESSION.size_bytes / 2**20:.0f} MB, graphs held {graphs}, given back {dropped}")


def _matching_rows(root: str, store: VectorStore, wanted: list[str], ignore_case: bool) -> list[dict]:
    """Rows whose text holds any of wanted (already lower case when ignore_case)."""
    table = _content_table(root, store)
    mask = None
    for text in wanted:
        hit = pc.match_substring(table["content"], text, ignore_case=ignore_case)
        mask = hit if mask is None else pc.or_(mask, hit)
    return table.filter(mask).to_pylist()


def _census_hits(root: str, store: VectorStore, wanted: list[str], ignore_case: bool,
                 glob: str) -> dict[tuple[str, int], str]:
    """(file relative to the root, line) -> stripped text of every indexed line that holds any of wanted (already lower
    case when ignore_case), under glob when given. Fork addition: shared by find_uses
    and task_brief."""
    hits: dict[tuple[str, int], str] = {}
    for row in _matching_rows(root, store, wanted, ignore_case):
        fp = row["file_path"]
        rel = os.path.relpath(fp, root) if os.path.isabs(fp) else fp
        rel = rel.replace("\\", "/")
        if glob and not fnmatch.fnmatch(rel, glob):
            continue
        for k, line in enumerate(row["content"].split("\n")):
            probe = line.lower() if ignore_case else line
            if any(t in probe for t in wanted):
                hits.setdefault((rel, row["start_line"] + k), line.strip())
    return hits


@_threaded_tool
def find_uses(path: str, texts: list[str], ignore_case: bool = False, glob: str = "", count: bool = False,
              max_lines: int = 400, offset: int = 0) -> str:
    """
    Every line of an index root that holds exact text: every use of a name before you change it, in place of grep.

    An exact census, so no shell grep is needed. Reads the live index (files changed on disk are indexed first, as
    for search_code) and never opens a source file. No ranking: every matching line, sorted by file and line.

    Args:
        path: Absolute path to one index root.
        texts: One or more exact texts; a line matches when it holds any of them.
        ignore_case: Match without case.
        glob: Keep only paths, relative to the root, that match this pattern, for example "Client/core/*" or "*.h".
        count: Hits per file instead of lines.
        max_lines: Page size (default 400, max 2000).
        offset: Lines (files with count) to skip, for the next page. The last line gives the total and the next
            offset, so you decide whether to read on.

    Returns:
        "rel/path:line: text" lines (or "count<TAB>rel/path" with count), then one summary line.
    """
    try:
        wanted = [t for t in (texts or []) if t]
        if not wanted:
            return "Error: texts must hold at least one non-empty text"
        if any(len(t) > 500 for t in wanted):
            return "Error: a text is too long (max 500 characters)"
        if ignore_case:
            wanted = [t.lower() for t in wanted]
        max_lines = max(1, min(max_lines, 2000))
        offset = max(0, offset)
        root = Path(path).resolve()
        note = live.before_search(str(root))
        with _get_store(str(root)) as store:
            if store._table.count_rows() == 0:
                return f"Error: empty index for {path}; a mistyped root is never a census of 0 lines"
            hits = _census_hits(str(root), store, wanted, ignore_case, glob)

        out =[note.rstrip("\n")] if note.strip() else []
        if count:
            per_file: dict[str, int] = {}
            for rel, _ in hits:
                per_file[rel] = per_file.get(rel, 0) + 1
            ordered = sorted(per_file.items(), key=lambda item: (-item[1], item[0]))
            total, unit = len(ordered), "files"
            out += [f"{n}\t{rel}" for rel, n in ordered[offset:offset + max_lines]]
        else:
            total, unit = len(hits), "lines"

            def _show(line: str) -> str:
                # A line up to 400 characters is shown whole. A longer line shows a window around every
                # match (80 before, 160 after), joined by " ... ", so no hit is cut off the end of the line.
                if len(line) <= 400:
                    return line
                probe = line.lower() if ignore_case else line
                spans: list[list[int]] = []
                for t in wanted:
                    start = probe.find(t)
                    while start != -1:
                        spans.append([max(0, start - 80), min(len(line), start + len(t) + 160)])
                        start = probe.find(t, start + max(1, len(t)))
                spans.sort()
                merged: list[list[int]] = []
                for a, b in spans:
                    if merged and a <= merged[-1][1]:
                        merged[-1][1] = max(merged[-1][1], b)
                    else:
                        merged.append([a, b])
                parts = [line[a:b] for a, b in merged[:12]]
                text = " ... ".join(parts)
                if merged and merged[0][0] > 0:
                    text = "... " + text
                if merged and merged[-1][1] < len(line):
                    text += " ..."
                if len(merged) > 12:
                    text += f" [{len(merged) - 12} more matches on this line]"
                return text

            out += [f"{rel}:{n}: {_show(line)}" for (rel, n), line in sorted(hits.items())[offset:offset + max_lines]]
        end = min(total, offset + max_lines)
        more = f", next page: offset={end}" if end < total else ", no more"
        files = len({rel for rel, _ in hits})
        out.append(f"find_uses: {len(hits)} lines in {files} files; shown {unit} {min(total, offset + 1)}-{end} of "
                   f"{total}{more}")
        return "\n".join(out)
    except Exception as e:
        return f"Error: {e}"


def _page_note(shown: int, offset: int, more: int) -> str:
    """First line tail of a paged answer: the caller decides from it whether to read the next page."""
    if more > 0:
        return f"; more results exist, next page: offset={offset + shown}"
    return "; no more results"


@_threaded_tool
def search_code(query: str, path: str, top_k: int = 8, min_score: float = 0.35, offset: int = 0) -> str:
    """
    Semantically search an indexed codebase for code relevant to a query.

    Embeds the query and performs cosine similarity search against indexed
    code chunks, returning the most semantically relevant snippets with
    file paths and line numbers.

    If the codebase is not yet indexed, it will be indexed automatically first.

    Args:
        query: Natural language description of what you're looking for.
               E.g. "how does authentication work", "database connection setup"
        path: Absolute path to the codebase root directory.
        top_k: Results on one page (default 8, max 20).
        offset: Results to skip, for the next page (default 0). The first line of the answer says whether more
            results exist and which offset reads them; keep top_k the same while paging. Read more pages only
            when the question needs them. For every use of a name use the find_uses tool.
        min_score: Minimum cosine similarity score to include a result (default 0.35).
                   Results below this threshold are filtered out as noise. Set to 0.0
                   to disable filtering.

    Returns:
        Formatted list of matching code chunks with file:line references and
        similarity scores.
    """
    try:
        if len(query) > 500:
            return "Error: query is too long (max 500 characters)"
        if not query.strip():
            return "Error: query must not be empty"

        top_k = max(1, min(top_k, 20))
        offset = max(0, offset)
        window = offset + top_k + 1
        if window > MAX_WINDOW:
            return f"Error: offset {offset} is past the limit of {MAX_WINDOW} results; use the find_uses tool"
        min_score = max(0.0, min(min_score, 1.0))
        root = Path(path).resolve()

        # Check if index has data
        with _get_store(str(root)) as store:
            needs_index = store._table.count_rows() == 0

        index_result: str | None = None
        if needs_index:
            index_result = _do_index(str(root), force=False)

        # Fork addition: files changed before this search are indexed first (vecgrep.live).
        note = live.before_search(str(root))

        # Read stored provider to embed the query with the same model
        with _get_store(str(root)) as store:
            if store._table.count_rows() == 0:
                msg = f"No indexable files found in {path}."
                if index_result:
                    msg += f"\n(Index attempt: {index_result})"
                return msg

            # Fork addition: the cached provider of the index's own model, and keyword plus exact
            # vector retrieval (vecgrep.neon.retrieve). min_score filters vector hits only; keyword hits carry BM25.
            emb_provider = _provider_for_store(store)
            with live.timed("embed"):
                query_vec = emb_provider.embed([query])[0]

        def _retrieve() -> list[dict]:
            with _get_store(str(root)) as s:
                return s.retrieve(query_vec, query, top_k=window, page=top_k)

        # Fork addition: a hit whose file changed on disk is indexed again and the search repeated.
        results, stale = live.fresh(str(root), _retrieve)

        results = [r for r in results if r.get("source") == "kw" or r["score"] >= min_score]

        if not results:
            return note + "No results found. Try re-indexing with index_codebase()."

        # Fork addition: paging. The order does not depend on the page read (neon.paged).
        total = len(results)
        results = results[offset:offset + top_k]
        if not results:
            return note + f"No results after offset {offset}: {total} results in all."

        tail = _page_note(len(results), offset, total - offset - len(results))
        lines = [note + f"Results {offset + 1}-{offset + len(results)} for: '{query}'{tail}\n"]
        for i, r in enumerate(results, offset + 1):
            try:
                rel = str(Path(r["file_path"]).relative_to(root))
            except ValueError:
                rel = r["file_path"]
            label = "keyword bm25" if r.get("source") == "kw" else "vector"
            mark = live.STALE_MARK if r["file_path"] in stale else ""
            lines.append(
                f"[{i}] {rel}:{r['start_line']}-{r['end_line']} ({label}: {r['score']:.2f}){mark}"
            )
            lines.append(r["content"])
            lines.append("")

        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


@_threaded_tool
def get_index_status(path: str) -> str:
    """
    Get the status of the vector index for a codebase.

    Args:
        path: Absolute path to the codebase root directory.

    Returns:
        Index statistics: file count, chunk count, last indexed time, disk usage.
    """
    try:
        root = Path(path).resolve()
        with _get_store(str(root)) as store:
            s = store.status()
            # Fork addition: what the index size is made of, per table: live data bytes,
            # fragments, kept versions and indexes, so a bloated index can be told from a large one.
            tables = []
            for name, table in (("chunks", store._table), ("file_stats", store._file_stats_table),
                                ("meta", store._meta_table)):
                try:
                    st = table.stats()
                    frag = st["fragment_stats"] if isinstance(st, dict) else st.fragment_stats
                    total = st["total_bytes"] if isinstance(st, dict) else st.total_bytes
                    nfrag = frag["num_fragments"] if isinstance(frag, dict) else frag.num_fragments
                    small = frag["num_small_fragments"] if isinstance(frag, dict) else frag.num_small_fragments
                    indices = ", ".join(f"{i.name}={i.index_type}" for i in table.list_indices()) or "none"
                    tables.append(f"    {name}: data {total / 2**20:.1f} MB, {nfrag} fragment(s) ({small} small), "
                                  f"{len(table.list_versions())} version(s), indexes {indices}")
                except Exception as exc:  # noqa: BLE001 - the detail is optional
                    tables.append(f"    {name}: {exc!r}")

        size_mb = s["index_size_bytes"] / (1024 * 1024)
        device = _detect_device()
        device_label = {"cuda": "CUDA (GPU)", "mps": "Metal (Apple Silicon)", "cpu": "CPU"}.get(
            device, device
        )
        return (
            f"Index status for: {root}\n"
            f"  Files indexed:  {s['total_files']}\n"
            f"  Total chunks:   {s['total_chunks']}\n"
            f"  Last indexed:   {s['last_indexed']}\n"
            f"  Index size:     {size_mb:.1f} MB\n"
            + "\n".join(tables) + "\n" +
            f"  Provider:      {s['provider']}\n"
            f"  Model:          {s['model']}\n"
            f"  Dimensions:     {s['dims']}\n"
            f"  Compute device: {device_label}\n"
            f"  Min score:      0.35 (default, override via search_code min_score param)\n"
            f"  Live sync:      {live.status(str(root))}"
        )
    except Exception as e:
        return f"Error: {e}"


@_threaded_tool
def stop_watching(path: str) -> str:
    """Stop watching a codebase for file changes."""
    root = Path(path).resolve()
    root_str = str(root)
    with _LOCK_REGISTRY_LOCK:
        observer = _OBSERVER_REGISTRY.pop(root_str, None)
    if observer:
        observer.stop()
        observer.join(timeout=2)
    _save_watched_paths()
    return f"Stopped watching: {root_str}"


# ---------------------------------------------------------------------------
# Graph MCP Tools
# ---------------------------------------------------------------------------


@_threaded_tool
def index_graph(path: str, force: bool = False) -> str:
    """
    Build (or rebuild) a knowledge graph for a codebase.

    Walks the directory using the same skip rules as index_codebase, extracts
    structural nodes (files, functions, classes) and edges (contains, calls,
    imports, inherits) using tree-sitter, and persists the graph to disk.

    This is independent of the vector index — you can run index_graph before
    or after index_codebase.

    Args:
        path: Absolute path to the codebase root directory.
        force: If True, rebuild the graph even if one already exists.

    Returns:
        Summary: node count, edge count, files processed.
    """
    try:
        root = Path(path).resolve()
        if not root.exists():
            return f"Error: path does not exist: {path}"

        gs = _get_graph_store(str(root))
        # Fork change: a graph built by an older extractor is rebuilt without
        # force (extractor 2 adds the C/C++ functions, methods, declarations and script routines).
        outdated = gs.outdated()
        if gs.exists() and not force and not outdated:
            s = gs.status()
            return (
                f"Graph already exists for {root} "
                f"({s['nodes']} nodes, {s['edges']} edges, built {s['last_built']}). "
                "Pass force=True to rebuild."
            )

        lock = _get_index_lock(str(root))
        if not lock.acquire(blocking=False):
            return f"Error: indexing of {path} is already in progress"

        try:
            # Fork change: the dashboard shows the walk, then files done of total, then
            # the link and write phases (the job used to stay at 0 of 0 files for the whole build).
            live.job_start(str(root), 0, "index_graph")
            live.job_phase(str(root), "walk")
            gitignore = _load_gitignore(root)
            files = _walk_files(root, gitignore)
            live.job_start(str(root), len(files), "index_graph")
            stats = gs.build(files, root, progress=lambda rel: live.job_step(str(root), rel, 0, 0),
                             phase=lambda name: live.job_phase(str(root), name))
        finally:
            live.job_end(str(root))
            lock.release()

        return (
            f"Graph built for {root}: "
            f"{stats['nodes']} nodes, {stats['edges']} edges, "
            f"{stats['files']} files processed" + (" (the old graph came from an older extractor)." if outdated else ".")
        )
    except Exception as e:
        return f"Error: {e}"


@_threaded_tool
def search_graph(query: str, path: str, limit: int = 20, offset: int = 0) -> str:
    """
    Search the knowledge graph for nodes matching a query.

    Performs keyword matching over node labels (function names, class names,
    file names) and returns the most relevant structural nodes with their
    source locations and relationship degree.

    The codebase graph must be built first with index_graph.

    Args:
        query: Keywords to search for (e.g. "VectorStore", "auth login").
        path: Absolute path to the codebase root directory.
        limit: Results on one page (default 20, max 100).
        offset: Results to skip, for the next page (default 0). The first line of the answer says whether more
            results exist and which offset reads them.

    Returns:
        Matching nodes with kind, source location, and connectivity degree.
    """
    try:
        if not query.strip():
            return "Error: query must not be empty"

        root = Path(path).resolve()
        note = live.before_search(str(root), graph=True)  # fork addition: graph follows edits
        gs = _get_graph_store(str(root))

        if not gs.exists():
            return (
                f"No graph index found for {root}. "
                "Run index_graph first to build the knowledge graph."
            )

        # Fork addition: paging.
        limit = max(1, min(limit, 100))
        offset = max(0, offset)
        results = gs.search(query, limit=offset + limit + 1)
        total = len(results)
        results = results[offset:offset + limit]
        if not results:
            return note + f"No graph nodes matched '{query}'."

        tail = _page_note(len(results), offset, total - offset - len(results))
        lines = [note + f"Graph search results {offset + 1}-{offset + len(results)} for '{query}'{tail}\n"]
        for i, r in enumerate(results, offset + 1):
            lines.append(
                f"[{i}] {r['kind'].upper()}  {r['label']}  "
                f"(score: {r['score']:.2f}, degree: {r['degree']})"
            )
            lines.append(f"    {r['source_file']}:{r['start_line']}-{r['end_line']}")
            lines.append(f"    id: {r['id']}")
            lines.append("")

        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


@_threaded_tool
def graph_neighbors(node_id: str, path: str, depth: int = 1) -> str:
    """
    Return structural neighbors of a graph node.

    Shows which functions call this node, which it calls, what it imports,
    what it contains, and what it inherits from — up to *depth* hops away.

    Use search_graph first to find the exact node ID.

    Args:
        node_id: Node ID or label substring (e.g. "vectorstore_search" or "search").
        path: Absolute path to the codebase root directory.
        depth: Number of hops to traverse (1 = direct edges only, default 1).

    Returns:
        Categorised list of neighboring nodes with their source locations.
    """
    try:
        root = Path(path).resolve()
        note = live.before_search(str(root), graph=True)  # fork addition: graph follows edits
        gs = _get_graph_store(str(root))

        if not gs.exists():
            return (
                f"No graph index found for {root}. "
                "Run index_graph first."
            )

        depth = max(1, min(depth, 4))
        result = gs.neighbors(node_id, depth=depth)

        if "error" in result:
            return note + result["error"]

        node = result["node"]
        lines = [note.rstrip("\n")] if note else []
        lines += [
            f"Node: {node.get('label', node_id)}  [{node.get('kind', '?')}]",
            f"  Source: {node.get('source_file', '?')}"
            f":{node.get('start_line', '?')}-{node.get('end_line', '?')}",
            f"  ID: {node.get('id', node_id)}",
            "",
        ]

        def _fmt_section(title: str, items: list[dict]) -> None:
            if not items:
                return
            lines.append(f"{title} ({len(items)}):")
            for item in items:
                lines.append(
                    f"  • {item.get('label', item['id'])}  [{item.get('kind', '?')}]  "
                    f"{item.get('source_file', '')}:{item.get('start_line', '')}"
                )
            lines.append("")

        _fmt_section("Callers (called by)", result["callers"])
        _fmt_section("Callees (calls)", result["callees"])
        _fmt_section("Imports", result["imports"])
        _fmt_section("Contains", result["contains"])
        _fmt_section("Contained by", result["contained_by"])
        _fmt_section("Inherits from", result["inherits"])

        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


# ---------------------------------------------------------------------------
# Code navigation (fork addition)
# ---------------------------------------------------------------------------
# The Serena tool set without clangd or a compile database. outline, find_symbol, symbol_context, find_references,
# find_declaration, find_implementations and call_path read graph.json (extractor 3) and parse the files they name
# with vecgrep.codenav, on the tree-sitter grammars VecGrep already has (PROC/FUNC script by its routine lines). Names are
# resolved by text, not by type: a call through an object of unknown type, a function pointer or a virtual call can
# be missing from the graph or can name a method of another class with the same name; the tools say where it matters.

import re

from vecgrep import codenav
from vecgrep.graph import _DECL_NODE_TYPES, _KIND_CLASS, NO_PROOF, calls_note
from vecgrep.graph import _LANGUAGE_MAP as _GRAPH_LANGUAGES

_NAV_FILES: "OrderedDict[str, tuple]" = OrderedDict()
_NAV_LOCK = threading.Lock()
_NAV_KEEP = 32
_BODY_LINES = 300
_CONTEXT_BODY_LINES = 150
_REFERENCE_FILES = 400
_TYPE_KINDS = ("class", "struct", "union", "enum", "interface")
_OLD_GRAPH = ("note: the graph of this root comes from an older extractor, so symbols or calls may be missing from it "
              "(calls of C# before version 13); run index_graph")


class _NavFile:
    """One parsed file: text, bytes, tree (None for script and files without a grammar), symbols with members."""

    def __init__(self, path: Path, rel: str) -> None:
        self.path, self.rel = path, rel
        self.raw = path.read_bytes()
        self.text = self.raw.decode("utf-8", "replace")
        self.lines = [line.rstrip("\r") for line in self.text.split("\n")]
        self.language = _GRAPH_LANGUAGES.get(path.suffix.lower(), "")
        self.tree = None
        if self.language == "sc":
            self.symbols = codenav.sc_symbols(self.lines)
        elif self.language:
            self.tree = codenav.parse(neon.get_parser(self.language), self.raw, self.language)
            self.symbols = codenav.symbols(self.tree, self.raw, self.language, members=True,
                                           decl_types=_DECL_NODE_TYPES.get(self.language))
        else:
            self.symbols = []
        self.flat = codenav.flatten(self.symbols)


def _nav_file(path: Path, rel: str) -> _NavFile:
    """The parsed file, parsed again only when its time or size changed; the last _NAV_KEEP files stay parsed."""
    st = path.stat()
    stamp = (st.st_mtime_ns, st.st_size)
    key = os.path.normcase(str(path))
    with _NAV_LOCK:
        held = _NAV_FILES.get(key)
        if held is not None and held[0] == stamp:
            _NAV_FILES.move_to_end(key)
            return held[1]
    nav = _NavFile(path, rel)
    with _NAV_LOCK:
        _NAV_FILES[key] = (stamp, nav)
        _NAV_FILES.move_to_end(key)
        while len(_NAV_FILES) > _NAV_KEEP:
            _NAV_FILES.popitem(last=False)
    return nav


def _in_root(root: Path, file: str) -> tuple[Path, str]:
    """(absolute path, path relative to the root with /) of a file or folder given absolute or relative to the root."""
    p = Path(file)
    p = (p if p.is_absolute() else root / p).resolve()
    try:
        rel = p.relative_to(root)
    except ValueError:
        raise ValueError(f"{file} is not inside the index root {root}") from None
    return p, rel.as_posix()


def _sym_line(s: codenav.Symbol, indent: str = "") -> str:
    return f"{indent}{s.start_line}-{s.end_line} {s.kind}: {s.sig or s.name}"


def _match(rel: str, name_path: str, kind: str, start: int, end: int, node_id: str | None,
           sym: codenav.Symbol | None = None) -> dict:
    return {"rel": rel, "name_path": name_path, "kind": kind, "start_line": start, "end_line": end, "id": node_id,
            "sym": sym}


def _node_match(r: dict) -> dict:
    return _match(r.get("source_file", "").replace("\\", "/"), r.get("name_path") or r.get("label", ""),
                  r.get("kind", ""), r.get("start_line", 0), r.get("end_line", 0), r.get("id"))


def _find(root: Path, pattern: str, relative_path: str, substring: bool) -> tuple[list[dict], str]:
    """Symbols matching a name path pattern, and a note. A relative_path that is a file is parsed in full (fields,
    enumerators and local classes included); otherwise the graph is searched, under relative_path when given."""
    gs = _get_graph_store(str(root))
    note = ""
    if gs.exists() and gs.outdated():
        note = _OLD_GRAPH
    if relative_path:
        abs_p, rel = _in_root(root, relative_path)
        if abs_p.is_file():
            nav = _nav_file(abs_p, rel)
            ids = {}
            if gs.exists():
                ids = {(r.get("name_path"), r.get("start_line")): r["id"]
                       for r in gs.symbol_nodes(pattern, substring, under=rel)}
            return [_match(rel, s.name_path, s.kind, s.start_line, s.end_line, ids.get((s.name_path, s.start_line)), s)
                    for s in nav.flat if codenav.match_name_path(s.name_path, pattern, substring)], note
        if not abs_p.is_dir():
            raise ValueError(f"no such file or folder: {rel}")
        under = rel
    else:
        under = ""
    if not gs.exists():
        raise ValueError(f"no graph for {root}: run index_graph, or pass relative_path = one file")
    return [_node_match(r) for r in gs.symbol_nodes(pattern, substring, under=under)], note


def _symbol_of(root: Path, m: dict) -> tuple[_NavFile | None, codenav.Symbol | None]:
    """The parsed file and symbol of a match (the symbol found by name path and start line, else by name path)."""
    abs_p = root / m["rel"]
    if not abs_p.is_file():
        return None, None
    nav = _nav_file(abs_p, m["rel"])
    if m.get("sym") is not None:
        return nav, m["sym"]
    same = [s for s in nav.flat if s.name_path == m["name_path"]]
    exact = [s for s in same if s.start_line == m["start_line"]]
    return nav, (exact or same or [None])[0]


def _body(nav: _NavFile, start: int, end: int, cap: int) -> list[str]:
    last = min(end, start + cap - 1, len(nav.lines))
    out = [f"{n}| {nav.lines[n - 1]}" for n in range(start, last + 1)]
    if last < end:
        out.append(f"... cut at {cap} lines; lines {last + 1}-{end} with Read offset={last + 1}")
    return out


def _members(s: codenav.Symbol, depth: int, indent: str = "    ") -> list[str]:
    out: list[str] = []

    def walk(level: list[codenav.Symbol], d: int, ind: str) -> None:
        for c in level:
            out.append(_sym_line(c, ind))
            if d > 1:
                walk(c.children, d - 1, ind + "  ")

    walk(s.children, depth, indent)
    return out


def _row(r: dict) -> str:
    return (f"{r.get('name_path') or r.get('label', '')}  {r.get('kind', '')}  "
            f"{r.get('source_file', '').replace(chr(92), '/')}:{r.get('start_line', 0)}")


def _page(items: list, offset: int, limit: int) -> tuple[list, str]:
    page = items[offset:offset + limit]
    end = offset + len(page)
    more = f", next page: offset={end}" if end < len(items) else ", no more"
    return page, f"shown {min(len(items), offset + 1)}-{end} of {len(items)}{more}"


def _lead(note: str, extra: str = "") -> list[str]:
    return [x.rstrip("\n") for x in (note, extra) if x and x.strip()]


@_threaded_tool
def outline(file: str, path: str, depth: int = 1, max_lines: int = 400, offset: int = 0) -> str:
    """
    The symbols of one file without their bodies: classes, functions, methods, declarations, fields, enums, macros,
    script routines, each as "start-end kind: signature", nested by indentation. Read this before reading a file.

    Compile-free, from the tree-sitter grammar of the file (C, C++,
    Python, JS/TS, Go, Rust, Java, C#, PHP, Ruby, Swift, Kotlin) or the routines of a PROC/FUNC script (.sc, .sch).

    Args:
        file: The file, relative to the root or absolute (inside the root).
        path: Absolute path to one index root.
        depth: Levels below the top level (0 = top level only, 1 = with members); a namespace is not a level.
        max_lines: Page size (default 400, max 2000).
        offset: Lines to skip, for the next page.

    Returns:
        A head line (language, line count, entries, paging), then one line per symbol.
    """
    try:
        root = Path(path).resolve()
        abs_p, rel = _in_root(root, file)
        if not abs_p.is_file():
            return f"Error: no such file: {rel}"
        nav = _nav_file(abs_p, rel)
        if not nav.language:
            return f"Error: {rel}: no grammar for '{abs_p.suffix}' files; read it with Read"
        lines: list[str] = []

        def walk(level: list[codenav.Symbol], d: int, ind: str) -> None:
            for s in level:
                lines.append(_sym_line(s, ind))
                if s.kind == "namespace":
                    walk(s.children, d, ind + "  ")
                elif d > 0:
                    walk(s.children, d - 1, ind + "  ")

        walk(nav.symbols, max(0, depth), "")
        page, tail = _page(lines, max(0, offset), max(1, min(max_lines, 2000)))
        head = f"outline {rel} ({nav.language}, {len(nav.lines)} lines): {len(lines)} entries; {tail}"
        broken = codenav.error_lines(nav.tree) if nav.tree is not None else []
        if broken:
            head += (f"\nparse errors near lines {', '.join(map(str, broken))}: symbols around them may be missing or "
                     f"misplaced; Read those lines")
        return "\n".join([head] + page)
    except Exception as e:
        return f"Error: {e}"


@_threaded_tool
def find_symbol(name_path: str, path: str, relative_path: str = "", include_body: bool = False, depth: int = 0,
                substring: bool = False, limit: int = 20, offset: int = 0) -> str:
    """
    Find classes, functions, methods, declarations, macros and script routines by name path, bodies on request.

    Serena's find_symbol without clangd. A name path joins the
    names from the outside in with "/": "ProcessInput", "Player/ProcessInput", "engine/core/Player/ProcessInput" (C++
    namespaces are part of it; `void Player::ProcessInput()` written outside the class has the name path of its
    declaration). A pattern matches the last parts of a name path; a leading "/" asks for the whole path.

    Args:
        name_path: The name path pattern.
        path: Absolute path to one index root.
        relative_path: Search only this folder or file (relative to the root). A file is parsed in full, so its
            fields, enumerators and local classes are found too; without a file the graph is searched.
        include_body: Add the source lines of each symbol (cut at 300 lines; the rest with Read).
        depth: Also list the members of each symbol to this depth (1 = direct members).
        substring: The last part may occur anywhere in the name ("Process" finds ProcessInput).
        limit: Symbols per page (default 20, max 100).
        offset: Symbols to skip, for the next page.

    Returns:
        One block per symbol: name path, kind, file:lines, signature, then members and body when asked.
    """
    try:
        root = Path(path).resolve()
        note = live.before_search(str(root), graph=True)
        matches, warn = _find(root, name_path, relative_path, substring)
        page, tail = _page(matches, max(0, offset), max(1, min(limit, 100)))
        out = _lead(note, warn) + [f"find_symbol {name_path}: {len(matches)} symbols; {tail}"]
        for i, m in enumerate(page, max(0, offset) + 1):
            nav, s = _symbol_of(root, m)
            out.append(f"[{i}] {m['name_path']}  {m['kind']}  {m['rel']}:{m['start_line']}-{m['end_line']}")
            if s is not None and s.sig:
                out.append(f"    {s.sig}")
            if s is not None and depth > 0 and s.children:
                out.extend(_members(s, depth))
            if include_body and nav is not None:
                start, end = (s.start_line, s.end_line) if s is not None else (m["start_line"], m["end_line"])
                out.extend(_body(nav, start, end, _BODY_LINES))
        return "\n".join(out)
    except Exception as e:
        return f"Error: {e}"


def _focus(matches: list[dict]) -> dict:
    """The match a context is about: the first definition, else the first type, else the first match."""
    for wanted in (("call",), ("type",)):
        for m in matches:
            if _KIND_CLASS.get(m["kind"]) in wanted or (wanted == ("type",) and m["kind"] in _TYPE_KINDS):
                return m
    return matches[0]


def _owner_types(gs: GraphStore, name_path: str) -> list[dict]:
    """The class or struct nodes that own a member name path (engine/Player/Run -> engine/Player, else any Player)."""
    parent = name_path.rpartition("/")[0]
    if not parent:
        return []
    found = [r for r in gs.symbol_nodes("/" + parent) if r.get("kind") in _TYPE_KINDS]
    return found or [r for r in gs.symbol_nodes(parent.rpartition("/")[2]) if r.get("kind") in _TYPE_KINDS]


def _derived(gs: GraphStore, type_ids: list[str], levels: int = 8, cap: int = 300) -> list[dict]:
    """Classes derived from the given ones, every level, breadth first."""
    seen = set(type_ids)
    out: list[dict] = []
    frontier = list(type_ids)
    for _ in range(levels):
        nxt = []
        for t in frontier:
            for r in gs.related(t, "inherits", incoming=True):
                if r["id"] not in seen:
                    seen.add(r["id"])
                    out.append(r)
                    nxt.append(r["id"])
        frontier = nxt
        if not frontier or len(out) >= cap:
            break
    return out[:cap]


def _listing(title: str, rows: list[dict], cap: int, hint: str = "") -> list[str]:
    if not rows:
        return []
    out = [f"{title} ({len(rows)}):"] + [f"  {_row(r)}" for r in rows[:cap]]
    if len(rows) > cap:
        out.append(f"  ... {len(rows) - cap} more{hint}")
    return out


@_threaded_tool
def symbol_context(name_path: str, path: str, relative_path: str = "") -> str:
    """
    Everything about one function, method, class or script routine in one call: place, signature and body, its
    declarations and definitions, its callers and callees, and the members of its class (for a class: its bases,
    derived classes and members). Use it instead of reading the files around a symbol.

    Callers and callees come from the graph, where a call is
    linked when its name resolves to the class a qualified call names (A::f()), else the caller's own class or its
    nearest base class, else its own file, else one file holding every definition; in C# to the class its receiver,
    class name and using lines give, else to the one class that has a method of that name. find_references lists every
    use by text. The answer says so when the graph does not hold the calls of a language.

    Args:
        name_path: Name path pattern, as for find_symbol. When several symbols match, the first definition is shown
            and the others are listed, to narrow the pattern or pass relative_path.
        path: Absolute path to one index root.
        relative_path: Search only this folder or file.

    Returns:
        Sections: symbol, other matches, declared at / defined at, body, callers, callees, class members.
    """
    try:
        root = Path(path).resolve()
        note = live.before_search(str(root), graph=True)
        matches, warn = _find(root, name_path, relative_path, False)
        if not matches:
            return "\n".join(_lead(note, warn) + [f"No symbol matches {name_path}."])
        focus = _focus(matches)
        nav, s = _symbol_of(root, focus)
        gs = _get_graph_store(str(root))
        graph = gs.exists() and focus["id"] is not None
        out = _lead(note, warn)
        out.append(f"{focus['name_path']}  {focus['kind']}  {focus['rel']}:{focus['start_line']}-{focus['end_line']}")
        if s is not None and s.sig:
            out.append(f"  {s.sig}")
        others = [m for m in matches if m is not focus]
        if others:
            out.append(f"Other matches ({len(others)}):")
            out += [f"  {m['name_path']}  {m['kind']}  {m['rel']}:{m['start_line']}" for m in others[:15]]
            if len(others) > 15:
                out.append(f"  ... {len(others) - 15} more (find_symbol pages them)")
        is_type = focus["kind"] in _TYPE_KINDS
        if graph:
            fid = focus["id"]
            decls = gs.related(fid, "defines")
            defs = gs.related(fid, "defines", incoming=True)
            out += _listing("Declared at", decls, 10) + _listing("Defined at", defs, 10)
            if is_type:
                out += _listing("Bases", gs.related(fid, "inherits"), 20)
                out += _listing("Derived classes", _derived(gs, [fid], levels=1), 40, " (find_implementations)")
            else:
                callers: dict[str, dict] = {}
                for nid in [fid] + [r["id"] for r in decls + defs]:
                    for r in gs.related(nid, "calls", incoming=True):
                        callers.setdefault(r["id"], r)
                # Fork addition: an empty list was taken for a proof, also where the graph is blind.
                blind = calls_note([focus["rel"]])
                if blind:
                    out += blind.split("\n")
                elif not callers:
                    out.append(f"Callers: none linked. {NO_PROOF}")
                out += _listing("Callers", sorted(callers.values(), key=lambda r: (r.get("source_file", ""),
                                                                                    r.get("start_line", 0))),
                                40, " (graph_neighbors or find_references)")
                callees: dict[str, dict] = {}
                for nid in [fid] + [r["id"] for r in defs]:
                    for r in gs.related(nid, "calls"):
                        callees.setdefault(r["id"], r)
                out += _listing("Callees", list(callees.values()), 60)
        elif not gs.exists():
            out.append("(no graph for this root: declarations, callers and callees need index_graph)")
        if s is not None and is_type:
            out.append("Members:")
            out += _members(s, 1, "  ")[:120]
        elif s is not None and nav is not None:
            out.append("Body:")
            out += _body(nav, s.start_line, s.end_line, _CONTEXT_BODY_LINES)
        if not is_type and graph:
            for owner in _owner_types(gs, focus["name_path"])[:2]:
                onav, osym = _symbol_of(root, _node_match(owner))
                if osym is not None:
                    out.append(f"Class {owner.get('name_path')}  {owner.get('source_file', '').replace(chr(92), '/')}"
                               f":{owner.get('start_line')}-{owner.get('end_line')}  {osym.sig}")
                    members = _members(osym, 1, "  ")
                    out += members[:80] + ([f"  ... {len(members) - 80} more (outline)"] if len(members) > 80 else [])
        return "\n".join(out)
    except Exception as e:
        return f"Error: {e}"


_IDENT = re.compile(r"[A-Za-z_~][A-Za-z0-9_]*")
_SCOPE_BEFORE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^<>]*>)?\s*::\s*$")


def _reference_sites(root: Path, name_path: str, under: str, language: str = "",
                     home: str = "") -> tuple[list[tuple[str, int, int, str, str, str]], int, set[tuple[str, int, int]]]:
    """(sites, uses qualified with another scope left out, (rel, line, column) of the sites in files that never name
    the module) of the name of a name path under a folder or file of the root ("" = all): each site as (rel, line,
    column, kind, enclosing name path, line text). The files come from the census of the live index; each is parsed
    and only name tokens are kept (whole words in files without a grammar, script // comments left out). A use
    qualified with a scope outside the name path's owners (Vehicle::Run for Player/Run) is left out.
    language: the language of the symbol's own file; when given, only files of its family are read (a Python name
    is not used from C++, nor from shader or build files).
    home: the symbol's own file (fork addition); when given, a site of a module scoped language (Python,
    JavaScript) in a file that never names home's module is marked in the third value. Such a site stays in the
    sites (relative imports, star re-exports, fixtures, globals and path aliases use a name without
    naming its module), so a rename edits it and a delete counts it."""
    parts = [p for p in name_path.strip().strip("/").split("/") if p]
    if not parts or not _IDENT.fullmatch(parts[-1]):
        raise ValueError("the last part of name_path must be a plain identifier")
    name, owners = parts[-1].lstrip("~"), set(parts[:-1])
    with _get_store(str(root)) as store:
        if store._table.count_rows() == 0:
            raise ValueError(f"empty index for {root}")
        rows = _matching_rows(str(root), store, [name], False)
    word = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
    files: set[str] = set()
    for row in rows:
        if not word.search(row["content"]):
            continue
        fp = row["file_path"]
        rel = (os.path.relpath(fp, str(root)) if os.path.isabs(fp) else fp).replace("\\", "/")
        if language and codenav.language_family(_GRAPH_LANGUAGES.get(Path(rel).suffix.lower(), "")) != \
                codenav.language_family(language):
            continue
        if not under or rel == under or rel.startswith(under + "/"):
            files.add(rel)
    if len(files) > _REFERENCE_FILES:
        raise ValueError(f"{len(files)} files hold '{name}'; narrow with relative_path (a folder), or take the line "
                         f"census with find_uses")
    sites: list[tuple[str, int, int, str, str, str]] = []
    other = 0
    foreign: set[tuple[str, int, int]] = set()
    for rel in sorted(files):
        abs_p = root / rel
        if not abs_p.is_file():
            continue
        nav = _nav_file(abs_p, rel)
        file_text = nav.raw.decode("utf-8", "replace") if home and rel != home else ""
        if nav.tree is not None:
            found = codenav.references(nav.tree, nav.raw, name)
        else:
            found = []
            for n, line in enumerate(nav.lines, 1):
                if nav.language == "sc" and "//" in line:
                    line = line[:line.find("//")]
                found += [(n, m.start(), "text") for m in word.finditer(line)]
        for line_no, col, kind in found:
            text = nav.lines[line_no - 1] if line_no <= len(nav.lines) else ""
            if kind == "qualified" and owners:
                scope = _SCOPE_BEFORE.search(text[:col])
                if scope and scope.group(1) not in owners:
                    other += 1
                    continue
            if home and codenav.foreign_module_site(language or nav.language, home, rel, kind, bool(owners),
                                                    file_text):
                foreign.add((rel, line_no, col))
            enc = codenav.enclosing(nav.symbols, line_no)
            sites.append((rel, line_no, col, kind, enc.name_path if enc else "", text.strip()[:200]))
    return sites, other, foreign


@_threaded_tool
def find_references(name_path: str, path: str, relative_path: str = "", max_lines: int = 200,
                    offset: int = 0) -> str:
    """
    Every use of a symbol's name in the code of a root, without hits in comments and string literals, each with the
    kind of use (call, qualified A::name, member obj.name / obj->name, plain) and the symbol it sits in.

    The files come from the exact census of find_uses, then each
    file is parsed and only real name tokens are kept. When the name path names an owner (Player/Run), uses qualified
    with another scope (Vehicle::Run) are left out; obj.Run and obj->Run cannot be told apart by type and are all
    listed. Files without a grammar (.sc, .sch, text) match by whole word, script // comments left out.

    Args:
        name_path: The symbol's name path ("Player/ProcessInput") or its name.
        path: Absolute path to one index root.
        relative_path: Only this folder or file (relative to the root).
        max_lines: Page size (default 200, max 2000).
        offset: Uses to skip, for the next page.

    Returns:
        "rel/path:line:col kind [in name_path]: text" lines, then a summary line.
    """
    try:
        root = Path(path).resolve()
        under = _in_root(root, relative_path)[1] if relative_path else ""
        note = live.before_search(str(root))
        sites, other, _ = _reference_sites(root, name_path, under)
        page, tail = _page(sites, max(0, offset), max(1, min(max_lines, 2000)))
        out = _lead(note)
        out += [f"{rel}:{n}:{c} {kind}{' in ' + enc if enc else ''}: {text}" for rel, n, c, kind, enc, text in page]
        left = f" ({other} uses qualified with another scope left out)" if other else ""
        out.append(f"find_references {name_path}: {len(sites)} uses in {len({s[0] for s in sites})} files{left}; {tail}")
        return "\n".join(out)
    except Exception as e:
        return f"Error: {e}"


def _with_sig(root: Path, r: dict) -> str:
    _, s = _symbol_of(root, _node_match(r))
    return f"  {_row(r)}" + (f"  {s.sig}" if s is not None and s.sig else "")


@_threaded_tool
def find_declaration(name_path: str, path: str, relative_path: str = "") -> str:
    """
    Where a function or method is declared: the declaration in its class, or the prototype, that an out-of-class or
    free definition belongs to (C, C++), from the graph's defines edges (same class or namespace, same name).

    Overloads are not told apart: every declaration of the name in
    that class or namespace is listed.

    Args:
        name_path: Name path pattern, as for find_symbol.
        path: Absolute path to one index root.
        relative_path: Search only this folder or file.

    Returns:
        One block per matching symbol with its declarations.
    """
    try:
        root = Path(path).resolve()
        note = live.before_search(str(root), graph=True)
        matches, warn = _find(root, name_path, relative_path, False)
        gs = _get_graph_store(str(root))
        out = _lead(note, warn)
        if not matches:
            return "\n".join(out + [f"No symbol matches {name_path}."])
        for m in matches[:30]:
            out.append(f"{m['name_path']}  {m['kind']}  {m['rel']}:{m['start_line']}-{m['end_line']}")
            if m["kind"] in ("method_decl", "prototype"):
                out.append("  (is a declaration)")
            elif m["id"] is not None and gs.exists():
                decls = gs.related(m["id"], "defines")
                out += [_with_sig(root, r) for r in decls[:20]]
                if not decls:
                    out.append("  declared in its class body" if m["kind"] == "method" else
                               "  no declaration in this root (or its class or namespace is spelt otherwise)")
        if len(matches) > 30:
            out.append(f"... {len(matches) - 30} more matches; narrow the name path or pass relative_path")
        return "\n".join(out)
    except Exception as e:
        return f"Error: {e}"


@_threaded_tool
def find_implementations(name_path: str, path: str, relative_path: str = "") -> str:
    """
    The definitions of a declared function or method, the classes derived from a class (every level), and the
    overrides of a method in those derived classes, from the graph's defines and inherits edges.

    Base classes are linked by name (same namespace, same file,
    or the one file that defines the name); a base named through a typedef or a template parameter is not followed.

    Args:
        name_path: Name path pattern of a declaration, method or class.
        path: Absolute path to one index root.
        relative_path: Search only this folder or file.

    Returns:
        Sections per matching symbol: definitions, derived classes, overrides.
    """
    try:
        root = Path(path).resolve()
        note = live.before_search(str(root), graph=True)
        matches, warn = _find(root, name_path, relative_path, False)
        gs = _get_graph_store(str(root))
        out = _lead(note, warn)
        if not matches:
            return "\n".join(out + [f"No symbol matches {name_path}."])
        if not gs.exists():
            return "\n".join(out + ["Error: no graph for this root; run index_graph"])
        done: set[str] = set()
        for m in matches[:20]:
            out.append(f"{m['name_path']}  {m['kind']}  {m['rel']}:{m['start_line']}-{m['end_line']}")
            if m["id"] is None:
                out.append("  (not in the graph)")
                continue
            if m["kind"] in ("method_decl", "prototype"):
                out += [f"  {line}" for line in _listing("Definitions", gs.related(m["id"], "defines", incoming=True), 20)]
            if m["kind"] in _TYPE_KINDS:
                out += [f"  {line}" for line in _listing("Derived classes", _derived(gs, [m["id"]]), 80)]
                continue
            owners = _owner_types(gs, m["name_path"])
            key = "|".join(sorted(r["id"] for r in owners)) + "/" + m["name_path"].rpartition("/")[2]
            if not owners or key in done:
                continue
            done.add(key)
            name = m["name_path"].rpartition("/")[2]
            overrides = []
            for d in _derived(gs, [r["id"] for r in owners]):
                overrides += gs.symbol_nodes("/" + (d.get("name_path") or d.get("label", "")) + "/" + name)
            out += [f"  {line}" for line in _listing("Overrides in derived classes", overrides, 60)]
        if len(matches) > 20:
            out.append(f"... {len(matches) - 20} more matches; narrow the name path or pass relative_path")
        return "\n".join(out)
    except Exception as e:
        return f"Error: {e}"


@_threaded_tool
def call_path(source: str, target: str, path: str, max_depth: int = 6) -> str:
    """
    The shortest chain of calls from one function to another, by name path patterns: how A reaches B.

    Follows the graph's calls edges, which are resolved by name
    (see symbol_context): no chain can also mean a call through a function pointer, a virtual call or an object whose
    method name is ambiguous. The answer says so when the graph does not hold the calls of a language.

    Args:
        source: Name path pattern of the calling function(s).
        target: Name path pattern of the called function(s).
        path: Absolute path to one index root.
        max_depth: Most calls in the chain (default 6, max 12).

    Returns:
        The chain, one line per function, or why there is none.
    """
    try:
        root = Path(path).resolve()
        note = live.before_search(str(root), graph=True)
        gs = _get_graph_store(str(root))
        if not gs.exists():
            return "Error: no graph for this root; run index_graph"
        src = [r for r in gs.symbol_nodes(source) if _KIND_CLASS.get(r.get("kind", "")) == "call"]
        tgt = gs.symbol_nodes(target)
        out = _lead(note, _OLD_GRAPH if gs.outdated() else "")
        if not src or not tgt:
            return "\n".join(out + [f"No {'function matches ' + source if not src else 'symbol matches ' + target}."])
        depth = max(1, min(max_depth, 12))
        chain = gs.call_path([r["id"] for r in src], {r["id"] for r in tgt}, depth)
        if chain is None:
            # Fork change: "No call chain" alone was taken for a proof, also where the graph is blind.
            blind = calls_note(r.get("source_file", "") for r in src + tgt)
            return "\n".join(out + [f"No call chain from {source} ({len(src)} functions) to {target} "
                                    f"({len(tgt)} symbols) within {depth} calls.", blind or NO_PROOF])
        out.append(f"call_path {source} -> {target}: {len(chain) - 1} calls")
        out += [f"  {i}. {_row(gs.node(nid))}" for i, nid in enumerate(chain, 1)]
        return "\n".join(out)
    except Exception as e:
        return f"Error: {e}"


# ---------------------------------------------------------------------------
# Symbol edits (fork addition)
# ---------------------------------------------------------------------------
# Serena's edit tools without a language server. The symbol is found in one file by name path (exactly one match,
# else the matches are listed; `line` picks one of overloads). A file that is not strict UTF-8 is refused, never
# rewritten with replacement characters; line ends (CRLF or LF) and the final newline stay as they were. Only files
# inside the root passed as path are written.


def _edit_target(root: Path, name_path: str, relative_path: str, line: int) -> tuple[Path, _NavFile, str,
                                                                                         codenav.Symbol]:
    """(absolute path, parsed file, its text, the symbol) of the one symbol an edit tool names."""
    if not relative_path:
        raise ValueError("relative_path must name the file that holds the symbol")
    abs_p, rel = _in_root(root, relative_path)
    if not abs_p.is_file():
        raise ValueError(f"no such file: {rel}")
    nav = _nav_file(abs_p, rel)
    if not nav.language:
        raise ValueError(f"{rel}: no grammar for '{abs_p.suffix}' files; edit it with Edit")
    text = _strict_text(nav)
    return abs_p, nav, text, codenav.pick_symbol(nav.flat, name_path, line)


def _strict_text(nav: _NavFile) -> str:
    try:
        return nav.raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{nav.rel} is not UTF-8 (byte {exc.start}); edit it with Edit") from None


def _write_text(abs_p: Path, nav: _NavFile, text: str) -> None:
    """text written over the file, unless the file changed on disk since it was parsed."""
    if abs_p.read_bytes() != nav.raw:
        raise ValueError(f"{nav.rel} changed on disk while the edit was made; run the tool again")
    abs_p.write_bytes(text.encode("utf-8"))


def _line_count(body: str) -> int:
    return len(codenav._body_lines(body))


@_threaded_tool
def replace_symbol_body(name_path: str, relative_path: str, body: str, path: str, line: int = 0) -> str:
    """
    Replace the whole source of one symbol (its signature, body and closing line: the lines find_symbol shows with
    include_body) by new text.

    Serena's replace_symbol_body without a language server. Comments
    above the symbol are not part of it and stay; the decorators of a Python definition and the `template <...>`
    lines of a C++ template are part of it, so body must carry them. A symbol that shares its first or last line with
    other code (typedef struct S {} S_t;, two functions on one line) is refused. Each line keeps its own line end.

    Args:
        name_path: Name path of the symbol in that file ("Player/ProcessInput", "Helper").
        relative_path: The file that holds it, relative to the root.
        body: The new source of the symbol, signature included, without line numbers.
        path: Absolute path to one index root.
        line: When several symbols of the file match (overloads, a prototype and its definition), the start line of
            the one to replace.

    Returns:
        The lines replaced and the lines the new text takes.
    """
    try:
        root = Path(path).resolve()
        abs_p, nav, text, s = _edit_target(root, name_path, relative_path, line)
        shared = codenav.shared_lines(text, s)
        if shared:
            return f"Error: {s.name_path} not replaced, {shared}; edit it with Edit"
        _write_text(abs_p, nav, codenav.replace_lines(text, s.start_line, s.end_line, body))
        return (f"replaced {s.name_path} {s.kind} in {nav.rel}: lines {s.start_line}-{s.end_line} are now "
                f"{s.start_line}-{s.start_line + _line_count(body) - 1}")
    except Exception as e:
        return f"Error: {e}"


def _insert(name_path: str, relative_path: str, body: str, path: str, line: int, after: bool) -> str:
    root = Path(path).resolve()
    abs_p, nav, text, s = _edit_target(root, name_path, relative_path, line)
    at = s.end_line if after else s.start_line
    _write_text(abs_p, nav, codenav.insert_lines(text, at, body, after))
    first = at + 1 if after else at
    return (f"inserted {_line_count(body)} lines {'after' if after else 'before'} {s.name_path} {s.kind} "
            f"({nav.rel}:{s.start_line}-{s.end_line}): new lines {first}-{first + _line_count(body) - 1}")


@_threaded_tool
def insert_before_symbol(name_path: str, relative_path: str, body: str, path: str, line: int = 0) -> str:
    """
    Insert text on the lines before one symbol (a new function, an include, a declaration).

    Serena's insert_before_symbol without a language server. The
    text goes right above the symbol's first line, so above-the-symbol comments stay above the new text.

    Args:
        name_path: Name path of the symbol in that file.
        relative_path: The file that holds it, relative to the root.
        body: The text to insert; end it with an empty line to keep a blank line before the symbol.
        path: Absolute path to one index root.
        line: When several symbols of the file match, the start line of the one meant.

    Returns:
        Where the new lines are.
    """
    try:
        return _insert(name_path, relative_path, body, path, line, after=False)
    except Exception as e:
        return f"Error: {e}"


@_threaded_tool
def insert_after_symbol(name_path: str, relative_path: str, body: str, path: str, line: int = 0) -> str:
    """
    Insert text on the lines after one symbol (a new method after another, a function after a function).

    Serena's insert_after_symbol without a language server.

    Args:
        name_path: Name path of the symbol in that file.
        relative_path: The file that holds it, relative to the root.
        body: The text to insert; start it with an empty line to keep a blank line after the symbol.
        path: Absolute path to one index root.
        line: When several symbols of the file match, the start line of the one meant.

    Returns:
        Where the new lines are.
    """
    try:
        return _insert(name_path, relative_path, body, path, line, after=True)
    except Exception as e:
        return f"Error: {e}"


@_threaded_tool
def rename_symbol(name_path: str, relative_path: str, new_name: str, path: str, apply: bool = False,
                  scope: str = "", line: int = 0, max_lines: int = 200) -> str:
    """
    Rename a symbol at every use: a dry run by default that lists each site; apply=true edits them.

    Serena's rename_symbol without a language server. The sites
    are those of find_references in files of the symbol's language family (C with C++, JavaScript with TypeScript):
    name tokens only (no comments, no string literals), uses qualified with another scope left out. obj.Name and
    ptr->Name cannot be told apart by type, so a member name shared by other classes is renamed there too: read the
    dry run, and narrow with scope when it lists such sites. In Python and JavaScript a site in a file that never
    names the symbol's module (no import, require or path to it) is listed with the mark [file never names module X]:
    it may be another symbol of the same name, or a real use through a relative import, a re-export, a fixture or a
    global. apply edits it too; narrow with scope to leave such files out.

    Args:
        name_path: Name path of the symbol ("Player/Run").
        relative_path: The file that declares or defines it, relative to the root.
        new_name: The new name, a plain identifier.
        path: Absolute path to one index root.
        apply: False lists the sites only; True edits every listed site.
        scope: Rename only under this folder or file (relative to the root); "" = the whole root.
        line: When several symbols of the file match, the start line of the one meant.
        max_lines: Sites listed (default 200, max 2000); apply edits all of them.

    Returns:
        The sites ("rel:line:col kind [in name path]: text") and a summary line.
    """
    try:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", new_name):
            return "Error: new_name must be a plain identifier"
        root = Path(path).resolve()
        abs_p, nav, _, s = _edit_target(root, name_path, relative_path, line)
        old = s.name.lstrip("~")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", old):
            return f"Error: {s.name} is not a plain identifier and is not renamed here"
        under = _in_root(root, scope)[1] if scope else ""
        note = live.before_search(str(root))
        sites, other, foreign = _reference_sites(root, s.name_path, under, nav.language, nav.rel)
        if not any(r == nav.rel and s.start_line <= n <= s.end_line for r, n, *_ in sites) and \
                (not under or nav.rel == under or nav.rel.startswith(under + "/")):
            return f"Error: the census found no site of {old} in {nav.rel}:{s.start_line}-{s.end_line}; run find_uses"
        files = sorted({r for r, *_ in sites})
        out = _lead(note)
        gs = _get_graph_store(str(root))
        clash = gs.symbol_nodes("/" + "/".join(s.name_path.split("/")[:-1] + [new_name])) if gs.exists() else []
        if clash:
            out.append(f"warning: {new_name} already names: " + "; ".join(_row(r) for r in clash[:5]))
        members = sum(1 for x in sites if x[3] == "member")
        module = codenav.module_name(nav.rel)
        shown = max(1, min(max_lines, 2000))
        out += codenav.site_lines(sites[:shown], foreign, module)
        if len(sites) > shown:
            out.append(f"... {len(sites) - shown} more sites")
        left = f"; {other} uses qualified with another scope left out" if other else ""
        if foreign:
            left += (f"; {len(foreign)} sites in files that never name the module {module} are marked: each may be "
                     f"another symbol of the same name, so check them and narrow with scope if they are")
        warn = f"; {members} member sites (obj.{old}, p->{old}) may belong to other classes" if members else ""
        if not apply:
            out.append(f"rename_symbol dry run {s.name_path} -> {new_name}: {len(sites)} sites in {len(files)} "
                       f"files{left}{warn}; call again with apply=true to edit them")
            return "\n".join(out)
        edits = []
        for rel in files:
            fnav = _nav_file(root / rel, rel)
            ftext = _strict_text(fnav)
            edits.append((root / rel, fnav,
                          codenav.rename_sites(ftext, [(n, c) for r, n, c, *_ in sites if r == rel], old, new_name)))
        for fp, fnav, ftext in edits:
            _write_text(fp, fnav, ftext)
        out.append(f"rename_symbol {s.name_path} -> {new_name}: edited {len(sites)} sites in {len(files)} "
                   f"files{left}{warn}")
        return "\n".join(out)
    except Exception as e:
        return f"Error: {e}"


@_threaded_tool
def safe_delete_symbol(name_path: str, relative_path: str, path: str, line: int = 0) -> str:
    """
    Delete one symbol only when nothing else uses it; otherwise list the uses and change nothing.

    Serena's safe_delete_symbol without a language server. A use
    is a site of find_references, in files of the symbol's language family, outside the symbol's own lines; the
    names of its other declarations and definitions (a prototype in a header, the out-of-class definition) are not
    uses: they are listed to delete next. In Python and JavaScript a site in a file that never names the symbol's
    module still blocks the delete and is marked [file never names module X]: check it, and when it is another
    symbol of the same name, delete with Edit. A symbol that shares its first or last line with other code
    (typedef struct S {} S_t;, two functions on one line) and the only statement of a Python block are refused.
    Comments above the symbol stay; the `template <...>` lines of a C++ template and the decorators of a Python
    definition are part of it.

    Args:
        name_path: Name path of the symbol in that file.
        relative_path: The file that holds it, relative to the root.
        path: Absolute path to one index root.
        line: When several symbols of the file match, the start line of the one to delete.

    Returns:
        The deleted lines and the twins left to delete, or the uses that block the delete.
    """
    try:
        root = Path(path).resolve()
        abs_p, nav, text, s = _edit_target(root, name_path, relative_path, line)
        note = live.before_search(str(root))
        sites, _, foreign = _reference_sites(root, s.name_path, "", nav.language, nav.rel)
        twins: dict[str, list[codenav.Symbol]] = {}
        for rel in sorted({r for r, *_ in sites}):
            fnav = _nav_file(root / rel, rel)
            same = [t for t in fnav.flat if t.name_path == s.name_path]
            if same:
                twins[rel] = same
        uses = codenav.uses_outside(sites, nav.rel, s, twins)
        out = _lead(note)
        if uses:
            module = codenav.module_name(nav.rel)
            out += codenav.site_lines(uses[:60], foreign, module)
            more = f" (first 60 listed)" if len(uses) > 60 else ""
            marked = sum(1 for u in uses if u[:3] in foreign)
            why = (f"; {marked} of them in files that never name the module {module} (marked): each may be another "
                   f"symbol of the same name; when all of them are, delete with Edit") if marked else ""
            out.append(f"safe_delete_symbol {s.name_path}: not deleted, {len(uses)} uses{more}{why}")
            return "\n".join(out)
        refusal = codenav.delete_refusal(text, s, nav.language)
        if refusal:
            return "\n".join(out + [f"safe_delete_symbol {s.name_path}: not deleted, {refusal}; delete with Edit"])
        _write_text(abs_p, nav, codenav.delete_lines(text, s.start_line, s.end_line))
        out.append(f"deleted {s.name_path} {s.kind}: {nav.rel}:{s.start_line}-{s.end_line}")
        apart = {r for r, *_ in foreign}
        rest = [f"  {rel}:{t.start_line}-{t.end_line} {t.kind}"
                f"{'  [same name in a file that never names the module]' if rel in apart else ''}"
                for rel, ts in twins.items() for t in ts if not (rel == nav.rel and t.start_line == s.start_line)]
        if rest:
            out += ["Other declarations or definitions of it, still in place:"] + rest
        return "\n".join(out)
    except Exception as e:
        return f"Error: {e}"


def _blended_chunks(root: Path, query: str, offset: int, top_k: int, alpha: float,
                    min_score: float) -> tuple[list[tuple[float, dict]], set, str]:
    """The hybrid_search ranking: (blended score, chunk) best first, the files found stale, and a message when there is
    nothing to rank. Fork addition: moved out of hybrid_search for task_brief."""
    # --- Vector search (fetch 3x candidates for re-ranking) ---
    # Fork addition: rank_span keeps the first page as it was and the rank scores independent of
    # the depth, candidate_k grows with the page read.
    rank_span = min(top_k * 3, 60)
    candidate_k = min((offset + top_k + 1) * 3, MAX_WINDOW * 3)
    with _get_store(str(root)) as store:
        if store._table.count_rows() == 0:
            return [], set(), f"Vector index is empty for {root}. Run index_codebase first."
        # Fork addition: candidates come from keyword plus exact vector retrieval. Keyword (BM25)
        # and cosine scores are not on one scale, so each candidate's base score is its retrieval rank,
        # 1.0 for the first down to near 0 for the last, and that is what alpha blends with the graph score.
        emb_provider = _provider_for_store(store)
        with live.timed("embed"):
            query_vec = emb_provider.embed([query])[0]

    def _retrieve() -> list[dict]:
        with _get_store(str(root)) as s:
            return s.retrieve(query_vec, query, top_k=candidate_k, page=rank_span)

    # Fork addition: a hit whose file changed on disk is indexed again and the search repeated.
    vector_results, stale = live.fresh(str(root), _retrieve)
    if stale:
        live.before_search(str(root), graph=True)
    n = min(len(vector_results), rank_span)
    vector_results = [{**r, "score": max(0.0, 1.0 - i / max(1, n))} for i, r in enumerate(vector_results)]

    if not vector_results:
        return [], stale, "No results found. Try re-indexing with index_codebase."

    # --- Graph scores ---
    gs = _get_graph_store(str(root))
    if gs.exists():
        graph_scores = gs.chunk_graph_scores(vector_results, query)
    else:
        _log.info("hybrid_search: no graph index found, graph scores will be 0")
        graph_scores = [0.0] * len(vector_results)

    # --- Blend and rank ---
    blended: list[tuple[float, dict]] = []
    for chunk, g_score in zip(vector_results, graph_scores):
        v_score = float(chunk["score"])
        score = alpha * v_score + (1.0 - alpha) * g_score
        if score >= min_score:
            blended.append((score, {**chunk, "vector_score": v_score, "graph_score": g_score}))

    blended.sort(key=lambda x: -x[0])
    return blended, stale, ""


@_threaded_tool
def hybrid_search(
    query: str,
    path: str,
    top_k: int = 8,
    alpha: float = 0.6,
    min_score: float = 0.0,
    offset: int = 0,
) -> str:
    """
    Semantic vector search re-ranked by knowledge graph proximity.

    Combines vector similarity (cosine) with structural graph proximity
    (BFS distance from query-matched graph nodes). The final score is:

        score = alpha * vector_score + (1 - alpha) * graph_score

    Both vector and graph scores are normalised to [0, 1] before blending.
    Requires both index_codebase and index_graph to have been run.

    Args:
        query: Natural language description of what you're looking for.
        path: Absolute path to the codebase root directory.
        top_k: Results on one page (default 8, max 20).
        offset: Results to skip, for the next page (default 0). The first line of the answer says whether more
            results exist and which offset reads them; keep top_k the same while paging. Read more pages only
            when the question needs them. For every use of a name use the find_uses tool.
        alpha: Weight of vector score vs graph score (0.0 = graph only,
               1.0 = vector only, default 0.6).
        min_score: Minimum blended score threshold (default 0.0).

    Returns:
        Formatted list of code chunks ranked by blended score.
    """
    try:
        if not query.strip():
            return "Error: query must not be empty"
        if len(query) > 500:
            return "Error: query too long (max 500 characters)"

        top_k = max(1, min(top_k, 20))
        offset = max(0, offset)
        if offset + top_k + 1 > MAX_WINDOW:
            return f"Error: offset {offset} is past the limit of {MAX_WINDOW} results; use the find_uses tool"
        alpha = max(0.0, min(alpha, 1.0))
        min_score = max(0.0, min(min_score, 1.0))
        root = Path(path).resolve()

        # Fork addition: files changed before this search are indexed first, graph included.
        note = live.before_search(str(root), graph=True)

        blended, stale, message = _blended_chunks(root, query, offset, top_k, alpha, min_score)
        if message:
            return (note if message.startswith("No results") else "") + message
        top = blended[offset:offset + top_k]

        if not top:
            return "No results above minimum score threshold."

        tail = _page_note(len(top), offset, len(blended) - offset - len(top))
        lines = [note + f"Hybrid search results {offset + 1}-{offset + len(top)} for: '{query}' (α={alpha:.1f}){tail}\n"]
        for i, (score, r) in enumerate(top, offset + 1):
            try:
                rel = str(Path(r["file_path"]).relative_to(root))
            except ValueError:
                rel = r["file_path"]
            mark = live.STALE_MARK if r["file_path"] in stale else ""
            lines.append(
                f"[{i}] {rel}:{r['start_line']}-{r['end_line']} "
                f"(blended: {score:.2f}, {r.get('source', 'vec')} rank: {r['vector_score']:.2f},"
                f" graph: {r['graph_score']:.2f}){mark}"
            )
            lines.append(r["content"])
            lines.append("")

        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


# ---------------------------------------------------------------------------
# Task brief (fork addition)
# ---------------------------------------------------------------------------
# Agents read whole files and made many search calls to find the few functions a task needs (7 agent transcripts of
# 38 minutes held 162 whole-file reads and 311 shell file reads). task_brief answers in one call:
# ranked files, the symbols around the hits with their callers and callees, the census of the task's names, the line
# ranges to read. The text is built by vecgrep.brief.

from vecgrep import brief

_BRIEF_CANDIDATES = 60
_BRIEF_RANKED_HITS = 30
_BRIEF_TERM_BOOST = 0.25
_BRIEF_TERM_BOOST_MAX = 0.5
_BRIEF_EXACT_FILES = 8
_BRIEF_EXACT_SCORE = 0.4
_BRIEF_TEXT_ENTRIES = 4
_BRIEF_TEXT_READ = 80
_BRIEF_NEIGHBOURS = 40
_BRIEF_FILE_ENTRIES = 6
_BRIEF_EXACT_CONTEXT = 2


def _indexed_rels(root: str, store: VectorStore) -> list[str]:
    """Every indexed file of a root, relative to it with forward slashes."""
    table = _content_table(root, store)
    out = []
    for fp in pc.unique(table["file_path"]).to_pylist():
        rel = os.path.relpath(fp, root) if os.path.isabs(fp) else fp
        out.append(rel.replace("\\", "/"))
    return out


def _brief_neighbours(gs: GraphStore, rel: str, s: codenav.Symbol) -> tuple[list[str], list[str]]:
    """Callers and callees of a symbol from the graph, through its declarations and definitions, as name paths."""
    nodes = gs.symbol_nodes("/" + s.name_path, False, under=rel)
    exact = [r for r in nodes if r.get("start_line") == s.start_line]
    node = (exact or nodes or [None])[0]
    if node is None:
        return [], []
    nid = node["id"]
    linked = [r["id"] for r in gs.related(nid, "defines") + gs.related(nid, "defines", incoming=True)]
    callers: dict[str, str] = {}
    callees: dict[str, str] = {}
    for i in [nid] + linked:
        for r in gs.related(i, "calls", incoming=True):
            callers.setdefault(r["id"], r.get("name_path") or r.get("label", ""))
        for r in gs.related(i, "calls"):
            callees.setdefault(r["id"], r.get("name_path") or r.get("label", ""))
    callers_named = list(dict.fromkeys(callers.values()))
    callees_named = list(dict.fromkeys(callees.values()))
    return callers_named[:_BRIEF_NEIGHBOURS], callees_named[:_BRIEF_NEIGHBOURS]


def _brief_text_entries(nav: "_NavFile", ranges: list[tuple[int, int, float]], cap: int) -> list:
    """Entries for the best scored hit ranges outside every symbol (all ranges of a file without a grammar): the
    nearest Markdown heading, else the first non-empty line."""
    free = brief.free_ranges(nav.flat, ranges) if nav.language else list(ranges)
    out = []
    for a, b, _score in sorted(free, key=lambda r: (-r[2], r[0]))[:max(0, cap)]:
        if nav.path.suffix.lower() == ".md":
            label = brief.heading_for(nav.lines, a)
        else:
            label = next((line.strip() for line in nav.lines[a - 1:b] if line.strip()), "")
        out.append(brief.Entry(start=a, end=b, kind="text", label=label[:140],
                               read=(a, min(b, a + _BRIEF_TEXT_READ - 1))))
    return out


@_threaded_tool
def task_brief(task: str, path: str, glob: str = "", max_files: int = 6, max_lines: int = 120) -> str:
    """
    START HERE for every task: one call tells you what matters for the task and where, so you never read whole files.
    Returns the ranked files; in each, the functions, classes and sections around the best hits (lines, signature,
    first comment line, callers and callees); an exact census of the code names in the task; and the line ranges to
    Read with offset/limit.

    Write the task in English with the exact names you
    know (Player::ProcessInput, retry_policy, Router.cpp): each is counted exactly and lifts the files that hold it.
    Then use symbol_context for one symbol, or Read only the ranges given.

    Args:
        task: The task in English, up to 500 characters.
        path: Absolute path to one index root.
        glob: Keep only files, relative to the root, that match this pattern ("Client/core/*", "*.cpp").
        max_files: Files in the brief (default 6, max 12).
        max_lines: Length of the answer in lines (default 120, 30 to 400).

    Returns:
        The brief: files with their symbols, names of the task with their census, ranges to read.
    """
    try:
        if not task.strip():
            return "Error: task must not be empty"
        if len(task) > 500:
            return "Error: task is too long (max 500 characters)"
        max_files = max(1, min(max_files, 12))
        max_lines = max(30, min(max_lines, 400))
        root = Path(path).resolve()
        note = live.before_search(str(root), graph=True)
        blended, _stale, message = _blended_chunks(root, task, 0, _BRIEF_CANDIDATES // 3, 0.6, 0.0)
        if message:
            return note + message

        def rel_of(fp: str) -> str:
            try:
                return Path(fp).relative_to(root).as_posix()
            except ValueError:
                return fp.replace("\\", "/")

        hits = []
        for score, r in blended[:_BRIEF_RANKED_HITS]:
            rel = rel_of(r["file_path"])
            if not glob or fnmatch.fnmatch(rel, glob):
                hits.append(brief.Hit(rel, r["start_line"], r["end_line"], score))

        census: list = []
        boost: dict[str, float] = {}
        terms = brief.code_terms(task)
        if terms:
            with _get_store(str(root)) as store:
                rels = None
                for term in terms:
                    if brief.is_file_term(term):
                        # A file name counts the files of that name; the lines that mention it are noise.
                        if rels is None:
                            rels = [r for r in _indexed_rels(str(root), store)
                                    if not glob or fnmatch.fnmatch(r, glob)]
                        paths = brief.files_named(term, rels)
                        census.append(brief.TermCount(term=term, lines=0, files=len(paths), first=[], paths=paths))
                        files = paths
                    else:
                        found = _census_hits(str(root), store, [term], False, glob)
                        files = sorted({rel for rel, _ in found})
                        census.append(brief.TermCount(term=term, lines=len(found), files=len(files),
                                                      first=[f"{rel}:{n}" for rel, n in sorted(found)[:3]]))
                        if 0 < len(files) <= _BRIEF_EXACT_FILES:
                            hits += [brief.Hit(rel, max(1, n - _BRIEF_EXACT_CONTEXT), n + _BRIEF_EXACT_CONTEXT,
                                               _BRIEF_EXACT_SCORE) for rel, n in found]
                    for rel in files:
                        boost[rel] = min(_BRIEF_TERM_BOOST_MAX, boost.get(rel, 0.0) + _BRIEF_TERM_BOOST)

        gs = _get_graph_store(str(root))
        graph = gs.exists()
        files_out = []
        for rel, score, ranges in brief.rank_files(hits, boost):
            if len(files_out) >= max_files:
                break
            abs_p = root / rel
            if not abs_p.is_file():
                continue
            nav = _nav_file(abs_p, rel)
            entries = []
            if nav.language:
                for s, read in brief.pick_symbols(nav.flat, ranges, cap=_BRIEF_FILE_ENTRIES):
                    callers, callees = _brief_neighbours(gs, rel, s) if graph else ([], [])
                    label = f"{s.name_path}  {s.sig[:140]}" if s.sig else s.name_path
                    entries.append(brief.Entry(start=s.start_line, end=s.end_line, kind=s.kind, label=label,
                                               doc=brief.doc_line(nav.lines, s.start_line, nav.language),
                                               callers=callers, callees=callees, read=read))
            entries += _brief_text_entries(nav, ranges, min(_BRIEF_TEXT_ENTRIES, _BRIEF_FILE_ENTRIES - len(entries)))
            entries.sort(key=lambda e: e.start)
            files_out.append(brief.FileBrief(rel=rel, language=nav.language, n_lines=len(nav.lines), score=score,
                                             entries=entries))
        return note + brief.render(task, str(root), files_out, census, max_lines)
    except Exception as e:
        return f"Error: {e}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _restore_watchers_background() -> None:
    """Restore watchers and run incremental sync in background."""
    watched = _load_watched_paths()
    pruned = []
    for path_str in watched:
        root = Path(path_str)
        if root.exists():
            pruned.append(path_str)
            try:
                _merkle_sync(path_str)
            except Exception:
                _log.exception("Failed to sync %s on startup", path_str)
    if len(pruned) != len(watched):
        _WATCH_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _WATCH_STATE_FILE.write_text(json.dumps(pruned))


def main() -> None:
    t = threading.Thread(target=_restore_watchers_background, daemon=True)
    t.start()
    # Fork addition: the roots in VECGREP_REFRESH_ROOTS (';'-separated) follow the
    # disk live (vecgrep.live: watcher, flush before every search, check of every hit), with a reconcile pass every
    # VECGREP_REFRESH_SECONDS for events the watcher missed.
    refresh_seconds = int(os.environ.get("VECGREP_REFRESH_SECONDS", "0") or 0)
    refresh_roots = [r for r in os.environ.get("VECGREP_REFRESH_ROOTS", "").split(";") if r.strip()]
    if refresh_roots:
        live.start(refresh_roots, refresh_seconds)
    # Fork addition: VECGREP_HTTP_PORT runs one shared streamable-HTTP server on
    # 127.0.0.1, so all sessions use one process and one GPU copy of the model instead of one per session.
    port = os.environ.get("VECGREP_HTTP_PORT", "")
    if port:
        mcp.settings.host = "127.0.0.1"
        mcp.settings.port = int(port)
        # Fork addition: stateless with plain JSON replies, so a client keeps no
        # server session and no open SSE stream; a restart of the shared server does not strand any session.
        mcp.settings.stateless_http = True
        mcp.settings.json_response = True
        # Fork addition: on Windows a client that resets its connection must not close the shared listener.
        try:
            from vecgrep import accept_guard

            _log.info("accept guard: %s", accept_guard.install_for_platform())
        except Exception:  # the server must start without the guard too
            _log.exception("accept guard not installed")
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()

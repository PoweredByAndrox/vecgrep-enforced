"""LanceDB-backed vector store."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa

from vecgrep import neon

# Fork change: one session for every root. Without it each connection may keep its own
# index cache of 6 GB and metadata cache of 1 GB; the shared server held 10.5 GB private bytes after 16 minutes.
SESSION = lancedb.Session(
    index_cache_size_bytes=int(os.environ.get("VECGREP_INDEX_CACHE_MB", "512")) * 2**20,
    metadata_cache_size_bytes=int(os.environ.get("VECGREP_METADATA_CACHE_MB", "256")) * 2**20,
)

# Minimum chunks needed before building an ANN index (IVF-PQ requires enough data)
_INDEX_MIN_ROWS = 256


def _chunks_schema(dims: int) -> pa.Schema:
    """Return the chunks table schema for a given embedding dimensionality."""
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("file_path", pa.string()),
        pa.field("start_line", pa.int32()),
        pa.field("end_line", pa.int32()),
        pa.field("content", pa.string()),
        pa.field("file_hash", pa.string()),
        pa.field("chunk_hash", pa.string()),
        pa.field("mtime", pa.float64()),
        pa.field("size", pa.int64()),
        pa.field("vector", pa.list_(pa.float32(), dims)),
        # Fork addition: keyword text for BM25 search (vecgrep.neon.terms_of).
        pa.field("terms", pa.string()),
    ])


# Backward-compatible module-level schema (384 dims, local provider default)
schema = _chunks_schema(384)

_file_stats_schema = pa.schema([
    pa.field("file_path", pa.string()),
    pa.field("file_hash", pa.string()),
    pa.field("mtime", pa.float64()),
    pa.field("size", pa.int64()),
])

_meta_schema = pa.schema([
    pa.field("key", pa.string()),
    pa.field("value", pa.string()),
])


def _row_id(r: dict) -> str:
    """Row id of one chunk version.

    Fork change: the id now names the file version too. It used to be path, lines
    and chunk hash only, so a chunk an edit left unchanged had the same id before and after the edit, and the delete of
    the old ids in replace_file_chunks removed the new row together with the old one. Every edit wiped the unchanged
    chunks of the file: one file held 46 chunks for 7626 lines, and search and census were blind to the rest.
    """
    return f"{r['file_path']}_{r['start_line']}_{r['end_line']}_{r['chunk_hash']}_{r.get('mtime', 0.0)}_{r.get('size', 0)}"


class VectorStore:
    def __init__(self, index_dir: Path, dims: int = 384) -> None:
        self.index_dir = index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = str(self.index_dir / "lancedb")
        self._db = lancedb.connect(self.db_path, session=SESSION)

        existing = set(self._db.list_tables().tables)

        # Open/create meta table first so we can read stored dims
        self.meta_table_name = "meta"
        if self.meta_table_name not in existing:
            self._meta_table = self._db.create_table(self.meta_table_name, schema=_meta_schema)
        else:
            self._meta_table = self._db.open_table(self.meta_table_name)

        # Use stored dims if present, otherwise use the provided param
        stored_dims = self._get_meta("dims")
        self._dims = int(stored_dims) if stored_dims is not None else dims

        self.table_name = "chunks"
        if self.table_name not in existing:
            self._table = self._db.create_table(
                self.table_name, schema=_chunks_schema(self._dims)
            )
            self._set_meta("dims", str(self._dims))
        else:
            self._table = self._db.open_table(self.table_name)

        # Per-file stats table: one row per file, O(files) reads for change detection
        self._file_stats_table_name = "file_stats"
        if self._file_stats_table_name not in existing:
            self._file_stats_table = self._db.create_table(
                self._file_stats_table_name, schema=_file_stats_schema
            )
        else:
            self._file_stats_table = self._db.open_table(self._file_stats_table_name)

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> VectorStore:
        return self

    def __exit__(self, *args: object) -> None:
        pass  # LanceDB doesn't require explicit closing

    # ------------------------------------------------------------------
    # Meta helpers
    # ------------------------------------------------------------------

    def _get_meta(self, key: str) -> str | None:
        """Return the stored value for *key*, or None if not present."""
        if self._meta_table.count_rows() == 0:
            return None
        rows = self._meta_table.search().where(f"key = '{key}'").limit(1).to_list()
        return rows[0]["value"] if rows else None

    def _set_meta(self, key: str, value: str) -> None:
        """Upsert a single key/value pair in the meta table."""
        self._meta_table.delete(f"key = '{key}'")
        self._meta_table.add([{"key": key, "value": value}])

    # ------------------------------------------------------------------
    # Provider meta
    # ------------------------------------------------------------------

    def set_provider_meta(self, provider: str, model: str, dims: int) -> None:
        """Persist the provider/model/dims used to build this index."""
        self._set_meta("provider", provider)
        self._set_meta("model", model)
        self._set_meta("dims", str(dims))

    def get_provider_meta(self) -> dict:
        """Return stored provider metadata (provider, model, dims)."""
        return {
            "provider": self._get_meta("provider") or "local",
            "model": self._get_meta("model") or "unknown",
            "dims": int(self._get_meta("dims") or self._dims),
        }

    # ------------------------------------------------------------------
    # Chunks table management
    # ------------------------------------------------------------------

    def drop_and_recreate_chunks(self, dims: int) -> None:
        """Drop and recreate the chunks table with new dimensionality.

        Used when force re-indexing with a different embedding provider.
        """
        self._db.drop_table(self.table_name)
        self._table = self._db.create_table(
            self.table_name, schema=_chunks_schema(dims)
        )
        self._dims = dims
        self._set_meta("dims", str(dims))

        # Also clear file_stats so everything is re-indexed
        self._db.drop_table(self._file_stats_table_name)
        self._file_stats_table = self._db.create_table(
            self._file_stats_table_name, schema=_file_stats_schema
        )

    # ------------------------------------------------------------------
    # File stats helpers (O(files), not O(chunks))
    # ------------------------------------------------------------------

    def get_file_stats(self) -> dict[str, dict]:
        """Return {file_path: {file_hash, mtime, size}} — reads from file_stats table (O(files))."""
        if self._file_stats_table.count_rows() == 0:
            return {}
        rows = self._file_stats_table.search().limit(None).to_list()
        return {
            r["file_path"]: {
                "file_hash": r["file_hash"],
                "mtime": r["mtime"],
                "size": r["size"],
            }
            for r in rows
        }

    def _upsert_file_stat(self, file_path: str, file_hash: str, mtime: float, size: int) -> None:
        """Insert or replace one row in the file_stats table."""
        safe = file_path.replace("'", "''")
        self._file_stats_table.delete(f"file_path = '{safe}'")
        self._file_stats_table.add([{
            "file_path": file_path,
            "file_hash": file_hash,
            "mtime": mtime,
            "size": size,
        }])

    def get_file_hashes(self) -> dict[str, str]:
        """Compatibility method for legacy callers."""
        return {fp: s["file_hash"] for fp, s in self.get_file_stats().items()}

    # ------------------------------------------------------------------
    # Write helpers
    # ------------------------------------------------------------------

    def delete_file_chunks(self, file_path: str) -> None:
        """Remove all chunks and the file stat entry for a given file."""
        safe = file_path.replace("'", "''")
        self._table.delete(f"file_path = '{safe}'")
        self._file_stats_table.delete(f"file_path = '{safe}'")

    def add_chunks(self, rows: list[dict], vectors: np.ndarray, stats: bool = True) -> None:
        """
        Insert chunk rows with their embeddings and update the file_stats table.

        rows: list of dicts with keys: file_path, start_line, end_line,
              content, file_hash, chunk_hash, mtime, size
        vectors: float32 array of shape (len(rows), dims)
        stats: False leaves file_stats alone (fork addition)
        """
        if len(rows) != len(vectors):
            raise ValueError("rows/vectors length mismatch")

        data = []
        for i, r in enumerate(rows):
            data.append({
                "id": _row_id(r),
                "file_path": r["file_path"],
                "start_line": r["start_line"],
                "end_line": r["end_line"],
                "content": r["content"],
                "file_hash": r["file_hash"],
                "chunk_hash": r["chunk_hash"],
                "mtime": r.get("mtime", 0.0),
                "size": r.get("size", 0),
                "vector": vectors[i].tolist(),
            })
        # Fork addition: tables built with a terms column get the keyword text of
        # each new chunk (vecgrep.neon.terms_of); the server rebuilds the full-text index after an index run.
        if data and neon.has_terms(self._table):
            root = getattr(self, "root", "")
            for d in data:
                d["terms"] = neon.terms_of(d["content"], d["file_path"], root)

        if data:
            self._table.add(data)

        if not stats:
            return

        # Update file_stats — one upsert per unique file in this batch
        seen: dict[str, dict] = {}
        for r in rows:
            seen[r["file_path"]] = r
        for fp, r in seen.items():
            self._upsert_file_stat(fp, r["file_hash"], r.get("mtime", 0.0), r.get("size", 0))

    def replace_file_chunks(
        self, file_path: str, rows: list[dict], vectors: np.ndarray
    ) -> None:
        """Replace chunks for a file: add new rows first, then delete old ones by ID.

        Adding before deleting means a crash leaves duplicates rather than gaps.
        Duplicates are harmless and cleaned up on the next index run, whereas
        gaps (from delete-then-add crashes) would cause files to disappear from search.
        """
        if len(rows) != len(vectors):
            raise ValueError("rows/vectors length mismatch")

        # Snapshot existing IDs before we add anything
        safe = file_path.replace("'", "''")
        existing_rows = (
            self._table.search()
            .where(f"file_path = '{safe}'")
            .select(["id"])
            .limit(None)
            .to_list()
        ) if self._table.count_rows() > 0 else []
        # Fork change: a row that is also in the new set is never an old row, see _row_id.
        new_ids = {_row_id(r) for r in rows}
        old_ids = [r["id"] for r in existing_rows if r["id"] not in new_ids]

        # Add new chunks first — crash here leaves both old and new (duplicates, not gaps)
        if rows:
            self.add_chunks(rows, vectors)

        # Now remove only the old rows by their IDs
        if old_ids:
            escaped = ", ".join(f"'{i.replace(chr(39), chr(39)+chr(39))}'" for i in old_ids)
            self._table.delete(f"id IN ({escaped})")

    # ------------------------------------------------------------------
    # ANN index
    # ------------------------------------------------------------------

    def build_index(self) -> bool:
        """Build an IVF-PQ ANN index when the table has enough rows.

        Returns True if an index was built, False if skipped (too few rows).
        """
        n = self._table.count_rows()
        if n < _INDEX_MIN_ROWS:
            return False
        # Fork addition: up to neon.EXACT_ROW_LIMIT rows search() is exact and
        # bypasses the ANN index, so building one is wasted time.
        if n <= neon.EXACT_ROW_LIMIT:
            return False
        num_partitions = min(256, max(1, n // 64))
        self._table.create_index(
            metric="cosine",
            index_type="IVF_PQ",
            vector_column_name="vector",
            num_partitions=num_partitions,
            num_sub_vectors=16,
            replace=True,
        )
        return True

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query_vec: np.ndarray, top_k: int = 8) -> list[dict]:
        """
        Cosine similarity search via LanceDB natively.
        Returns list of dicts: {file_path, start_line, end_line, content, score}.
        """
        if self._table.count_rows() == 0:
            return []
        # Fork addition: exact cosine (or ANN with refinement on very large tables)
        # instead of the unrefined 16-byte IVF-PQ codes, which ranked unrelated chunks first.
        return neon.search_vector(self._table, query_vec, top_k)

    def retrieve(self, query_vec: np.ndarray, query: str, top_k: int = 8, page: int | None = None) -> list[dict]:
        """Keyword and vector hits combined (vecgrep.neon.retrieve). Fork addition."""
        if self._table.count_rows() == 0:
            return []
        return neon.retrieve(self._table, query_vec, query, top_k, page)

    def rebuild_terms_index(self) -> float | None:
        """Rebuild the BM25 index of the terms column; None when the table has no terms column."""
        if not neon.has_terms(self._table) or self._table.count_rows() == 0:
            return None
        return neon.rebuild_terms_index(self._table)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def status(self) -> dict:
        total_chunks = self._table.count_rows()
        total_files = self._file_stats_table.count_rows()

        last_indexed = self._get_meta("last_indexed") or "never"
        provider_meta = self.get_provider_meta()

        db_path = Path(self.db_path)
        db_size = (
            sum(f.stat().st_size for f in db_path.glob("**/*") if f.is_file())
            if db_path.exists()
            else 0
        )

        return {
            "total_files": total_files,
            "total_chunks": total_chunks,
            "last_indexed": last_indexed,
            "index_size_bytes": db_size,
            "provider": provider_meta["provider"],
            "model": provider_meta["model"],
            "dims": provider_meta["dims"],
        }

    def touch_last_indexed(self) -> None:
        ts = datetime.now(UTC).isoformat()
        self._set_meta("last_indexed", ts)

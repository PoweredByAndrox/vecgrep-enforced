"""Retrieval and embedding additions of this fork (code name neon).

Measured on 24 known-answer questions over a private C++ code base of 392,346 chunks, the stock search put the right file in the top 10
for 8 questions. The causes: a 384-dimension MiniLM model, an IVF-PQ index searched without refinement, and no
keyword search. This module adds:

* CUDA embedding. VECGREP_ORT_CUDA_DIR names a folder that holds onnxruntime-gpu and cuDNN 9; the CUDA runtime comes
  from CUDA_PATH. setup_cuda() must run before fastembed or onnxruntime is imported. Without the variable the
  model runs on the CPU; with it there is no silent CPU fallback: a session that did not get the CUDA provider raises.
* A token cap. jina v2 truncates at 8192 tokens; long sequences made single GPU dispatches run past the Windows 2 s
  GPU timeout (driver reset, Event 4101), so sequences are cut at MAX_TOKENS and batches are cut by a
  padded token budget.
* Keyword search. A "terms" column holds the chunk text, every identifier split at camelCase, digits and
  underscores, and the words of the file path, with a BM25 full-text index on it.
* Retrieval. Keyword hits and exact-cosine vector hits are combined (retrieve()).
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from datetime import timedelta

import numpy as np

# A folder that holds the onnxruntime-gpu package turns CUDA on; empty (the default) runs the model on the CPU.
ORT_CUDA_DIR = os.environ.get("VECGREP_ORT_CUDA_DIR", "")
# Device 0 is the CUDA default. Passing {"device_id": 0} sent ONNX Runtime 1.31 through its plugin device lookup first,
# which logged "No registered plugin EP device found" at every session start.
CUDA_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
MAX_TOKENS = 1024
TOKEN_BUDGET = 16_384
KNOWN_DIMS = {
    "isuruwijesiri/all-MiniLM-L6-v2-code-search-512": 384,
    "jinaai/jina-embeddings-v2-base-code": 768,
}

_cuda_ready = False


def cuda_runtime_dirs(ort_dir: str) -> list[str]:
    dirs = [os.path.join(ort_dir, "nvidia", "cudnn", "bin")]
    cuda = os.environ.get("CUDA_PATH", "")
    for sub in (os.path.join("bin", "x64"), "bin"):
        if cuda and os.path.isdir(os.path.join(cuda, sub)):
            dirs.append(os.path.join(cuda, sub))
    return dirs


def setup_cuda(ort_dir: str = "") -> None:
    """Put the CUDA onnxruntime first on sys.path and register the cuDNN and CUDA runtime DLL folders."""
    global _cuda_ready
    ort_dir = ort_dir or ORT_CUDA_DIR
    if _cuda_ready or not ort_dir:
        return
    if "onnxruntime" in sys.modules and ort_dir not in (getattr(sys.modules["onnxruntime"], "__file__", "") or ""):
        raise RuntimeError("onnxruntime was imported before setup_cuda(); the CPU build would be used")
    if not os.path.isdir(os.path.join(ort_dir, "onnxruntime")):
        raise RuntimeError(f"VECGREP_ORT_CUDA_DIR {ort_dir} has no onnxruntime package")
    sys.path.insert(0, ort_dir)
    if os.name != "nt":  # the dynamic loader finds the CUDA libraries itself (LD_LIBRARY_PATH, ldconfig)
        _cuda_ready = True
        return
    for d in cuda_runtime_dirs(ort_dir):
        if not os.path.isdir(d):
            raise RuntimeError(f"CUDA runtime folder {d} is missing")
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    _cuda_ready = True


def require_cuda(text_embedding) -> None:
    """Raise unless the fastembed model's ONNX session runs on the CUDA provider."""
    active = text_embedding.model.model.get_providers()
    if not active or active[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDA provider did not load; ONNX Runtime offers {active}")


def shrink_gpu_arena(text_embedding) -> None:
    """Make every Run of the fastembed session free the CUDA arena growth when it ends.

    The ONNX Runtime CUDA arena grows to the peak of the largest batch and keeps it: the shared HTTP server held
    10.5 GB of the 12 GB GPU at 0 % load. Measured on jina v2 base code with 96 rows of 1024 tokens
    on Windows: 5436 MB kept without shrinkage, 1212 MB with it (weights and CUDA context only), indexing
    3.27 s against 3.61 s. memory.enable_memory_arena_shrinkage=gpu:0 releases the arena extensions after each
    Run; fastembed calls session.run(output_names, input_feed) without RunOptions, so the session is wrapped.
    """
    import onnxruntime as ort

    inner = text_embedding.model
    session = inner.model
    if getattr(session, "_neon_arena_shrink", False):
        return
    options = ort.RunOptions()
    options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
    plain_run = session.run

    class _ShrinkingSession:
        _neon_arena_shrink = True

        def __getattr__(self, name):
            return getattr(session, name)

        def run(self, output_names, input_feed, run_options=None):
            return plain_run(output_names, input_feed, run_options or options)

    inner.model = _ShrinkingSession()


def cap_tokens(text_embedding):
    """Cap the fastembed tokenizer at MAX_TOKENS and return it."""
    inner = text_embedding.model
    inner._ensure_tokenizer()
    tokenizer = inner.tokenizer
    limit = (tokenizer.truncation or {}).get("max_length", MAX_TOKENS)
    if limit > MAX_TOKENS:
        tokenizer.enable_truncation(max_length=MAX_TOKENS)
    return tokenizer


def embed_capped(text_embedding, tokenizer, texts: list[str], max_batch: int) -> np.ndarray:
    """Embed in length-sorted batches cut by count and by padded token budget; rows come back in input order."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    lengths = [len(e.ids) for e in tokenizer.encode_batch(texts)]
    order = sorted(range(len(texts)), key=lambda i: lengths[i])
    out: list[np.ndarray] = []
    start = 0
    while start < len(order):
        end = start
        while end < len(order) and end - start < max_batch and (
            end == start or (end - start + 1) * lengths[order[end]] <= TOKEN_BUDGET
        ):
            end += 1
        batch = [texts[i] for i in order[start:end]]
        out.append(np.array(list(text_embedding.embed(batch, batch_size=len(batch))), dtype=np.float32))
        start = end
    stacked = np.concatenate(out)
    vecs = np.empty_like(stacked)
    vecs[np.array(order)] = stacked
    return vecs


def model_dims(model: str) -> int:
    if model in KNOWN_DIMS:
        return KNOWN_DIMS[model]
    from fastembed import TextEmbedding

    for entry in TextEmbedding.list_supported_models():
        if entry["model"] == model:
            return int(entry["dim"])
    raise ValueError(f"unknown embedding model {model}")


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_PATH_SPLIT = re.compile(r"[\\/._\-]+")


def split_identifiers(text: str) -> str:
    """The lower-case parts of every identifier with more than one part (AddContentFolder -> add content folder)."""
    parts: list[str] = []
    for ident in set(_IDENT.findall(text)):
        pieces = [p.lower() for chunk in ident.split("_") for p in _PARTS.findall(chunk)]
        if len(pieces) > 1:
            parts.extend(pieces)
    return " ".join(parts)


def path_terms(file_path: str, root: str = "") -> str:
    """Folder and file name words of the chunk path relative to root (game/scene/ExtraContent.cpp -> game scene extra content cpp)."""
    rel = file_path
    if root and rel.lower().startswith(root.lower()):
        rel = rel[len(root):]
    words: list[str] = []
    for piece in _PATH_SPLIT.split(rel):
        if piece:
            words.append(piece.lower())
            words.extend(p.lower() for p in _PARTS.findall(piece))
    return " ".join(words)


def terms_of(content: str, file_path: str = "", root: str = "") -> str:
    return content + "\n" + split_identifiers(content) + "\n" + path_terms(file_path, root)


def has_terms(table) -> bool:
    return "terms" in table.schema.names


def rebuild_terms_index(table) -> float:
    started = time.monotonic()
    table.create_fts_index("terms", use_tantivy=False, replace=True)
    return time.monotonic() - started


VERSION_KEEP = timedelta(minutes=10)


def cleanup_versions(table) -> None:
    """Compact the table and drop versions older than VERSION_KEEP; a search opens the latest version, and ten minutes
    covers any reader still on an older one."""
    table.optimize(cleanup_older_than=VERSION_KEEP)


def hit(r: dict, score: float, source: str) -> dict:
    return {"file_path": r["file_path"], "start_line": r["start_line"], "end_line": r["end_line"],
            "content": r["content"], "score": float(score), "source": source}


# Fork change: 600_000 -> 50_000, from VECGREP_EXACT_ROW_LIMIT. The exact
# search reads the whole vector column on every query: 1176 MB per search_code on a table of 392,346 rows, from the disk
# whenever the file cache had dropped it. Measured on 24 known-answer questions:
# retrieve() hit@10 18/24 exact, 19/24 ANN with refinement, hit@1 13 both; 1.09 s and 1176 MB -> 0.06 s and 2 MB per query.
EXACT_ROW_LIMIT = int(os.environ.get("VECGREP_EXACT_ROW_LIMIT", "50000"))


def ensure_vector_index(table) -> bool:
    """Build the IVF-PQ index of a table past EXACT_ROW_LIMIT that has none (later rows are folded in by optimize()).
    Returns True when one was built. Fork addition: without it search_vector scans the whole column."""
    n = table.count_rows()
    if n <= EXACT_ROW_LIMIT or any(i.index_type.upper().startswith("IVF") for i in table.list_indices()):
        return False
    table.create_index(metric="cosine", index_type="IVF_PQ", vector_column_name="vector",
                       num_partitions=min(256, max(1, n // 64)), num_sub_vectors=16, replace=True)
    return True


def search_vector(table, vec: np.ndarray, k: int) -> list[dict]:
    """Exact cosine up to EXACT_ROW_LIMIT rows, else ANN with 64 probes and refinement of 10 times k candidates."""
    q = table.search(np.asarray(vec, dtype=np.float32).tolist()).metric("cosine").limit(k)
    if table.count_rows() <= EXACT_ROW_LIMIT:
        q = q.bypass_vector_index()
    else:
        q = q.nprobes(64).refine_factor(10)
    return [hit(r, 1.0 - r.get("_distance", 0.0), "vec") for r in q.to_list()]


def search_terms(table, query: str, k: int) -> list[dict]:
    text = query + " " + split_identifiers(query)
    text = re.sub(r"[^A-Za-z0-9_ ]+", " ", text)
    if not text.strip() or not has_terms(table):
        return []
    rows = table.search(text, query_type="fts", fts_columns="terms").limit(k).to_list()
    return [hit(r, r.get("_score", 0.0), "kw") for r in rows]


def _key(h: dict) -> tuple:
    return (h["file_path"], h["start_line"], h["end_line"])


def mix(primary: list[dict], secondary: list[dict], k: int, primary_slots: int) -> list[dict]:
    """The first primary_slots primary hits, then secondary hits not listed yet, then the rest of primary."""
    out: list[dict] = []
    seen: set[tuple] = set()
    for h in primary[:primary_slots] + secondary + primary[primary_slots:]:
        if len(out) >= k:
            break
        if _key(h) not in seen:
            seen.add(_key(h))
            out.append(h)
    return out


def paged(primary: list[dict], secondary: list[dict], k: int, page: int, primary_slots: int) -> list[dict]:
    """mix() repeated page by page, so the order of a result does not depend on how deep the caller reads."""
    out: list[dict] = []
    seen: set[tuple] = set()
    first, second = 0, 0
    while len(out) < k and (first < len(primary) or second < len(secondary)):
        target = min(k, len(out) + page)
        slots = min(target, len(out) + primary_slots)
        while len(out) < slots and first < len(primary):
            if _key(primary[first]) not in seen:
                seen.add(_key(primary[first]))
                out.append(primary[first])
            first += 1
        while len(out) < target and second < len(secondary):
            if _key(secondary[second]) not in seen:
                seen.add(_key(secondary[second]))
                out.append(secondary[second])
            second += 1
        while len(out) < target and first < len(primary):
            if _key(primary[first]) not in seen:
                seen.add(_key(primary[first]))
                out.append(primary[first])
            first += 1
    return out


RRF_K = 60


def fuse(lists: list[list[dict]], k: int, weights: list[float] | None = None) -> list[dict]:
    """Weighted reciprocal-rank fusion."""
    scores: dict[tuple, float] = {}
    keep: dict[tuple, dict] = {}
    weights = weights or [1.0] * len(lists)
    for hits, weight in zip(lists, weights):
        for rank, h in enumerate(hits):
            scores[_key(h)] = scores.get(_key(h), 0.0) + weight / (RRF_K + rank + 1)
            keep.setdefault(_key(h), h)
    ranked = sorted(scores, key=lambda key: -scores[key])[:k]
    return [{**keep[key], "fused": scores[key]} for key in ranked]


# Combination chosen by a known-answer test of 24 questions.
RETRIEVE_MODE = os.environ.get("VECGREP_RETRIEVE_MODE", "mix")


def retrieve(table, query_vec: np.ndarray, query: str, k: int, page: int | None = None) -> list[dict]:
    """Keyword and vector hits for one query, combined by RETRIEVE_MODE (mix: keyword first; fuse: RRF; vec; kw)."""
    pool = max(40, k * 3)
    kw = search_terms(table, query, pool)
    vec = search_vector(table, query_vec, pool)
    if RETRIEVE_MODE == "kw":
        return (kw or vec)[:k]
    if RETRIEVE_MODE == "vec" or not kw:
        return vec[:k]
    if RETRIEVE_MODE == "fuse":
        return fuse([vec, kw], k)
    if page:
        return paged(kw, vec, k, page, max(1, round(page * 0.6)))
    return mix(kw, vec, k, max(1, round(k * 0.6)))


_TS_LIB = None
_TS_LANGUAGES: dict = {}
_TS_LOCK = threading.Lock()


def get_parser(language: str):
    """New tree_sitter parser for language from the tree_sitter_languages library, loaded by pointer.

    tree_sitter_languages.get_parser builds Language(path, name), which tree_sitter 0.21 reports as a FutureWarning on
    every call; this loads the same shared library once and passes the language pointer instead. The Language is
    cached; the Parser is new on every call, as in the library, because the tools run in several threads.
    """
    global _TS_LIB
    import tree_sitter

    with _TS_LOCK:
        lang = _TS_LANGUAGES.get(language)
        if lang is None:
            import ctypes

            import tree_sitter_languages

            if _TS_LIB is None:
                library = "languages.dll" if os.name == "nt" else "languages.so"
                dll = os.path.join(os.path.dirname(tree_sitter_languages.__file__), library)
                _TS_LIB = ctypes.cdll.LoadLibrary(dll)
            function = getattr(_TS_LIB, "tree_sitter_" + language)
            function.restype = ctypes.c_void_p
            lang = tree_sitter.Language(function(), language)
            _TS_LANGUAGES[language] = lang
    parser = tree_sitter.Parser()
    parser.set_language(lang)
    return parser

"""
Hybrid search combining dense vector similarity (LanceDB) with sparse keyword
search (LanceDB full-text search over the metadata table's content column).
Implements Reciprocal Rank Fusion (RRF) for score blending.
"""

from __future__ import annotations

import importlib.util as _ilu
import json
import logging
import os
from pathlib import Path
from typing import List, Tuple

from models import Document
from utils import load_embedding_model

# ---------------------------------------------------------------------------
# Import linker helpers dynamically
# ---------------------------------------------------------------------------

_linker = None
_vault_path: Path | None = None

try:
    _spec = _ilu.spec_from_file_location("_ol", str(Path(__file__).parent / "obsidian_linker.py"))
    _linker = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_linker)

    _config_path = Path(__file__).parent / "config.json"
    if _config_path.exists():
        _cfg = json.loads(_config_path.read_text(encoding="utf-8"))
        _vault_path = Path(_cfg.get("vault", ".")).resolve()
    else:
        _vault_path = Path(".").resolve()
except Exception as exc:
    logging.warning("Could not import obsidian_linker helpers: %s", exc)


def vault_path() -> Path:
    """Return the configured vault path."""
    if _vault_path is not None:
        return _vault_path
    return Path(".").resolve()


def _lance_store():
    """Return a LanceStore for the vault's LanceDB directory, or None on failure."""
    if _linker is None:
        return None
    cache_dir = vault_path() / ".obsidian-linker" / "lance_vectors"
    try:
        return _linker.LanceStore(cache_dir)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def rrf(
    scores_a: List[Tuple[str, float]],
    scores_b: List[Tuple[str, float]],
    k: int = 60,
) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion of two ranked lists.
    Each list contains (doc_id, score) tuples.
    """
    rank: dict[str, float] = {}
    for i, (doc, _) in enumerate(scores_a):
        rank[doc] = rank.get(doc, 0.0) + 1.0 / (i + 1 + k)
    for i, (doc, _) in enumerate(scores_b):
        rank[doc] = rank.get(doc, 0.0) + 1.0 / (i + 1 + k)
    return sorted(rank.items(), key=lambda x: -x[1])


# ---------------------------------------------------------------------------
# Dense search (vector similarity)
# ---------------------------------------------------------------------------

def _dense_search(query: str, top_k: int) -> List[Tuple[str, float]]:
    """Dense vector search using cached embeddings or compute on-the-fly."""
    import numpy as np

    vpath = vault_path()
    if _linker is None:
        return []

    # Scan vault for notes (reuse linker helper when available)
    try:
        notes = _linker.scan_vault(str(vpath))
    except Exception:
        notes = []
        exclude = {".obsidian", ".obsidian-linker", ".backup-linker", "node_modules", "venv", "env"}
        for root, dirs, files in os.walk(vpath):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in exclude]
            for f in files:
                if f.endswith(".md"):
                    notes.append(os.path.relpath(os.path.join(root, f), start=str(vpath)).replace(os.sep, "/"))

    if not notes:
        return []

    # Load cached vectors from LanceDB
    vectors = None
    store = _lance_store()
    if store is not None:
        try:
            vectors = {fp: d["vector"] for fp, d in store.load_embeddings().items()}
        except Exception:
            vectors = None

    # Compute on-the-fly if no cache
    if not vectors:
        try:
            vectors, is_dense, _ = _linker.compute_similarity_vectors(notes, str(vpath), batch_size=32)
        except Exception:
            return []
        if not vectors:
            return []

    # Encode query using the same (cached) model
    model = load_embedding_model(_linker.EMBEDDING_MODEL)
    qvec = model.encode(
        [_linker.prepare_text_for_embedding("query", query)],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0].astype(np.float32)

    # Compute dot-product similarity
    sims = []
    for doc, vec in vectors.items():
        sims.append((doc, float(np.dot(qvec, vec))))
    sims.sort(key=lambda x: -x[1])
    return sims[: top_k * 3]


# ---------------------------------------------------------------------------
# Sparse search (LanceDB full-text search)
# ---------------------------------------------------------------------------

def _sparse_search(query: str, top_k: int, vpath: Path | None = None) -> List[Tuple[str, float]]:
    """Full-text keyword search backed by LanceDB's FTS index on the content column.

    Returns (doc_id, normalized_score) tuples where higher is a better match.
    The scores are min-max normalized to [0, 1] for stable RRF fusion.
    """
    store = _lance_store()
    if store is None:
        return []
    try:
        store.ensure_fts_index()
        return store.full_text_search(query, top_k)
    except Exception as exc:
        logging.debug("Sparse (full-text) search failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Hybrid retrieval
# ---------------------------------------------------------------------------

def hybrid_retrieve(query: str, top_k: int = 10) -> List[Document]:
    """Return a list of Document objects after hybrid dense + sparse retrieval.
    The function fetches the top `top_k*3` candidates from each modality, fuses them with RRF,
    and finally returns the top `top_k` full documents.
    """
    vpath = vault_path()
    dense_hits = _dense_search(query, top_k)
    sparse_hits = _sparse_search(query, top_k, vpath)
    fused = rrf(dense_hits, sparse_hits, k=60)[:top_k]

    # Load full Document objects for the selected IDs
    docs = []
    for doc_id, score in fused:
        try:
            content = _read_note_content(vpath, doc_id)
            if content is not None:
                docs.append(Document(
                    page_content=content,
                    metadata={"source": doc_id, "rrf_score": score},
                ))
        except Exception:
            pass
    return docs


def _read_note_content(vault: Path, rel_path: str) -> str | None:
    """Read a note's content from the vault, using linker helper when available."""
    if _linker is not None:
        try:
            return _linker.read_note_content(str(vault), rel_path)
        except Exception:
            pass
    # Fallback: read directly
    full_path = vault / rel_path
    if full_path.exists():
        try:
            return full_path.read_text(encoding="utf-8")
        except Exception:
            return None
    return None

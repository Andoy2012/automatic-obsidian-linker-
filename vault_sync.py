#!/usr/bin/env python3
"""
vault_sync.py  —  Obsidian Linker Real-Time LanceDB Sync Daemon
================================================================

Watches an Obsidian vault for file-system changes and keeps a single LanceDB
store in sync:

  .obsidian-linker/lance_vectors/
     • embeddings table — file_path, content_hash, vector (float32[dim])
     • metadata  table — file_path, title, tags, content_hash, mtime,
                          word_count, last_synced, content (full-text search)

Because everything lives in one LanceDB database there is no second store to
keep consistent, so the previous dual-store WAL commit is no longer needed.

Usage
-----
  python vault_sync.py --vault /path/to/vault [options]

  --vault        PATH     Obsidian vault root (required)
  --model        NAME     SentenceTransformers model (default: BAAI/bge-small-en-v1.5)
  --batch-size   N        Embedding batch size (default: 32)
  --debounce     SECS     Seconds to wait after last FS event before processing (default: 2.0)
  --no-embed             Skip embedding / LanceDB — only sync metadata
  --log-level    LEVEL    Logging level: DEBUG | INFO | WARNING (default: INFO)

Dependencies
------------
  pip install watchdog sentence-transformers lancedb pyarrow
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from utils import best_device

# ---------------------------------------------------------------------------
# Optional heavy deps — gracefully degraded
# ---------------------------------------------------------------------------

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_LANCEDB = (
    importlib.util.find_spec("lancedb") is not None
    and importlib.util.find_spec("pyarrow") is not None
)
HAS_WATCHDOG = importlib.util.find_spec("watchdog") is not None
HAS_SENTENCE_TRANSFORMERS = (
    HAS_NUMPY and importlib.util.find_spec("sentence_transformers") is not None
)

if HAS_NUMPY:
    import numpy as np  # type: ignore

if HAS_LANCEDB:
    import lancedb  # type: ignore
    import pyarrow as pa  # type: ignore

if HAS_WATCHDOG:
    from watchdog.events import FileSystemEvent, FileSystemEventHandler  # type: ignore
    from watchdog.observers import Observer  # type: ignore

# Re-use helper functions and the single LanceDB store from the main linker
# without triggering its __main__ block.
_LINKER_PATH = Path(__file__).parent / "obsidian_linker.py"


def _import_linker_helpers():
    """Dynamically import only the pure-helper functions from obsidian_linker."""
    import importlib.util as ilu
    spec = ilu.spec_from_file_location("obsidian_linker", _LINKER_PATH)
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


try:
    _linker = _import_linker_helpers()
    prepare_text_for_embedding = _linker.prepare_text_for_embedding
    extract_metadata = _linker.extract_metadata
    protect_content = _linker.protect_content
    STOP_WORDS = _linker.STOP_WORDS
    LanceStore = _linker.LanceStore
except Exception as exc:
    logging.warning("Could not import obsidian_linker helpers: %s", exc)

    def prepare_text_for_embedding(rel_path, content):  # type: ignore[misc]
        return content

    def extract_metadata(content):  # type: ignore[misc]
        return set()

    def protect_content(text):  # type: ignore[misc]
        return text, []

    STOP_WORDS: Set[str] = set()
    LanceStore = None  # type: ignore[misc, assignment]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
LANCE_DIR_NAME = "lance_vectors"

log = logging.getLogger("vault_sync")

_CONFIG_PATH = Path(__file__).parent / "config.json"


def _load_user_config() -> dict:
    try:
        if _CONFIG_PATH.exists():
            return json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        logging.warning("Could not load config.json: %s", exc)
    return {}


# ---------------------------------------------------------------------------
# Content helpers — reuse linker functions where possible
# ---------------------------------------------------------------------------

def _sha256(text: str, model: str) -> str:
    """Stable content hash. Encodes model name so cache is invalidated on model change."""
    return hashlib.sha256((text + ":" + model).encode("utf-8")).hexdigest()


def _word_count(content: str) -> int:
    """Count significant words in content."""
    return len(re.findall(r"[a-z0-9]{2,}", content.lower()))


def _extract_title(rel_path: str) -> str:
    """Extract note title from vault-relative path."""
    return Path(rel_path).stem


def _tags_to_str(tags: Set[str]) -> str:
    """Convert tag set to comma-separated string."""
    return ",".join(sorted(tags))


def _str_to_tags(s: str) -> Set[str]:
    """Convert comma-separated string back to tag set."""
    return set(t.strip() for t in s.split(",") if t.strip()) if s else set()


# ---------------------------------------------------------------------------
# Embedding engine  (lazy-loaded)
# ---------------------------------------------------------------------------


class EmbeddingEngine:
    def __init__(self, model_name: str, batch_size: int):
        self._model_name = model_name
        self._batch_size = batch_size
        self._model = None
        self._dim: Optional[int] = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is not None:
            return
        if not HAS_SENTENCE_TRANSFORMERS:
            raise RuntimeError("sentence-transformers not installed. Run: pip install sentence-transformers")
        from sentence_transformers import SentenceTransformer  # type: ignore
        device = best_device()
        log.info("Loading embedding model '%s' on %s...", self._model_name, device)
        try:
            self._model = SentenceTransformer(self._model_name, device=device, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(self._model_name, device=device)
        probe = self._model.encode(["probe"], normalize_embeddings=True, convert_to_numpy=True)
        self._dim = probe.shape[1]
        log.info("Model ready. Embedding dimension: %d", self._dim)

    @property
    def dim(self) -> int:
        with self._lock:
            self._load()
        return self._dim  # type: ignore[return-value]

    def encode(self, texts: List[str]) -> "np.ndarray":
        with self._lock:
            self._load()
        return self._model.encode(  # type: ignore[union-attr]
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)


# ---------------------------------------------------------------------------
# Core SyncEngine
# ---------------------------------------------------------------------------


class SyncEngine:
    """
    Coordinates all LanceDB operations. A single LanceStore holds both the
    dense embeddings and the note metadata, so every upsert is a single atomic
    write to one database.
    """

    def __init__(
        self,
        vault_path: Path,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 32,
        no_embed: bool = False,
    ):
        self.vault_path = vault_path
        self.no_embed = no_embed
        self._lock = threading.Lock()

        cache_dir = vault_path / ".obsidian-linker"
        cache_dir.mkdir(parents=True, exist_ok=True)

        self._engine: Optional[EmbeddingEngine] = None
        self._store: Optional[LanceStore] = None
        self._lance_dir = cache_dir / LANCE_DIR_NAME

        if not no_embed and HAS_SENTENCE_TRANSFORMERS and HAS_LANCEDB:
            self._engine = EmbeddingEngine(model_name, batch_size)
        elif not no_embed:
            missing = []
            if not HAS_SENTENCE_TRANSFORMERS:
                missing.append("sentence-transformers")
            if not HAS_LANCEDB:
                missing.append("lancedb")
            log.warning(
                "Embedding disabled — missing packages: %s. Install them for full sync.",
                ", ".join(missing),
            )

    # ------------------------------------------------------------------
    def upsert(self, file_path: str, vault_rel: str, content: str, vector: Optional[np.ndarray] = None):
        """
        Atomic upsert of a single note: store its metadata (and embedding when
        available) in the single LanceDB store.
        """
        with self._lock:
            model_name = self._engine._model_name if self._engine else DEFAULT_MODEL
            text = prepare_text_for_embedding(vault_rel, content)
            c_hash = _sha256(text, model_name)
            tags = extract_metadata(content)
            mtime = _safe_mtime(file_path)
            title = _extract_title(vault_rel)
            wc = _word_count(content)

            store = self._get_store()
            if store is None:
                log.error("LanceDB store unavailable — cannot sync %s", vault_rel)
                return

            # Embedding (vector) store
            if self._engine is not None:
                lance_has = store.has_embedding(vault_rel, c_hash)
                if not lance_has:
                    try:
                        vec = vector if vector is not None else self._engine.encode([text])[0]
                        store.upsert_embedding(vault_rel, c_hash, vec)
                    except Exception as exc:
                        log.error("Failed to encode/upsert vector for %s: %s", vault_rel, exc)

            # Metadata + full-text content
            try:
                store.upsert_metadata(vault_rel, title, tags, c_hash, mtime, wc, content)
                log.info("upserted: %s", vault_rel)
            except Exception as exc:
                log.error("Failed to upsert metadata for %s: %s", vault_rel, exc)

    # ------------------------------------------------------------------
    def delete(self, vault_rel: str):
        """
        Atomic delete of a single note: remove its embedding and metadata rows.
        """
        with self._lock:
            store = self._get_store()
            if store is None:
                return
            try:
                store.delete_embedding(vault_rel)
                store.delete_metadata(vault_rel)
                log.info("deleted: %s", vault_rel)
            except Exception as exc:
                log.error("Failed to delete %s: %s", vault_rel, exc)

    # ------------------------------------------------------------------
    def initial_index(self, note_paths: List[str], force_reindex: bool = False):
        """
        On startup, reconcile all vault notes:
        - Remove orphaned rows (notes deleted while daemon was offline)
        - Upsert missing / stale notes
        """
        log.info("Running initial index / reconciliation for %d notes...", len(note_paths))
        if force_reindex:
            log.info("Force re-index enabled — ignoring mtime cache.")
        vault_paths_set = set(note_paths)

        store = self._get_store()
        if store is None:
            log.error("LanceDB store unavailable — cannot run initial index.")
            return

        # ── Remove orphans ──────────────────────────────────────────────
        cached_meta = store.load_metadata(vault_paths_set)
        orphans = set(cached_meta.keys()) - vault_paths_set
        for o in orphans:
            log.info("Removing orphan: %s", o)
            self.delete(o)

        # ── Pre-load cached vector hashes in bulk ──
        if self._engine is not None:
            cached_lance = {}
            try:
                loaded = store.load_embeddings(vault_paths_set)
                cached_lance = {fp: v["content_hash"] for fp, v in loaded.items()}
            except Exception as exc:
                log.warning("Could not pre-load LanceDB hashes: %s", exc)

        # ── Identify which notes need embedding or metadata upsert ─────
        to_upsert = []
        texts_to_encode = []
        indices_to_encode = []

        for vault_rel in note_paths:
            file_path = str(self.vault_path / vault_rel)
            mtime = _safe_mtime(file_path)

            row = cached_meta.get(vault_rel)
            needs_encoding = False

            if row and not force_reindex:
                cached_mtime = row["mtime"]
                cached_hash = row["content_hash"]
                if abs(cached_mtime - mtime) < 0.5:
                    if self._engine is not None:
                        lance_has = (cached_lance.get(vault_rel) == cached_hash)
                        if lance_has:
                            continue  # Store in sync — skip
                        needs_encoding = not lance_has
                    else:
                        continue
                else:
                    needs_encoding = (self._engine is not None)
            else:
                needs_encoding = (self._engine is not None)

            try:
                content = Path(file_path).read_text(encoding="utf-8")
            except Exception as exc:
                log.warning("Could not read %s: %s", vault_rel, exc)
                continue

            to_upsert.append((vault_rel, file_path, content, needs_encoding))
            if needs_encoding:
                text = prepare_text_for_embedding(vault_rel, content)
                texts_to_encode.append(text)
                indices_to_encode.append(len(to_upsert) - 1)

        # ── Batch-encode missing vectors ────────────────────────────────
        computed_vectors = {}
        if texts_to_encode and self._engine is not None:
            log.info("Batch-encoding %d note(s) for initial index...", len(texts_to_encode))
            try:
                vectors = self._engine.encode(texts_to_encode)
                for idx, vec in zip(indices_to_encode, vectors):
                    v_rel = to_upsert[idx][0]
                    computed_vectors[v_rel] = vec
            except Exception as exc:
                log.error("Failed to batch-encode: %s. Will fallback to sequential encoding.", exc)

        # ── Perform upserts ─────────────────────────────────────────────
        for vault_rel, file_path, content, needs_encoding in to_upsert:
            vector = computed_vectors.get(vault_rel)
            self.upsert(file_path, vault_rel, content, vector=vector)

        # Refresh ANN index once after bulk indexing
        if self._store is not None:
            self._store.refresh_ann_index()

        log.info("Initial index complete.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_store(self) -> Optional[LanceStore]:
        if self._store is None and LanceStore is not None:
            try:
                self._lance_dir.mkdir(parents=True, exist_ok=True)
                self._store = LanceStore(self._lance_dir)
            except Exception as exc:
                log.error("Could not open LanceDB store: %s", exc)
        return self._store

    def close(self):
        if self._store is not None:
            try:
                self._store.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# File-system utilities
# ---------------------------------------------------------------------------


def _safe_mtime(file_path: str) -> float:
    try:
        return os.path.getmtime(file_path)
    except OSError:
        return 0.0


def _is_markdown(path: str) -> bool:
    return path.lower().endswith(".md")


def _vault_rel(vault_path: Path, abs_path: str) -> Optional[str]:
    try:
        return Path(abs_path).relative_to(vault_path).as_posix()
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Watchdog event handler  (debounced)
# ---------------------------------------------------------------------------

if HAS_WATCHDOG:

    class VaultEventHandler(FileSystemEventHandler):
        """
        Debounces rapid burst events (editor auto-save flurries).

        Every FS event resets a per-path timer. When the timer fires the event is
        dispatched to SyncEngine. This avoids re-embedding a file that is being
        saved multiple times per second.
        """

        def __init__(self, sync_engine: SyncEngine, vault_path: Path, debounce: float):
            super().__init__()
            self._sync = sync_engine
            self._vault = vault_path
            self._delay = debounce
            self._timers: Dict[str, threading.Timer] = {}
            self._tlock = threading.Lock()

        def _schedule(self, abs_path: str, event_type: str):
            with self._tlock:
                existing = self._timers.pop(abs_path, None)
                if existing:
                    existing.cancel()
                t = threading.Timer(self._delay, self._dispatch, args=(abs_path, event_type))
                t.daemon = True
                self._timers[abs_path] = t
                t.start()

        def _dispatch(self, abs_path: str, event_type: str):
            with self._tlock:
                self._timers.pop(abs_path, None)

            vault_rel = _vault_rel(self._vault, abs_path)
            if vault_rel is None:
                return

            # Skip hidden files and the linker's own cache directory
            parts = Path(vault_rel).parts
            if any(p.startswith(".") for p in parts):
                return

            if event_type == "delete":
                self._sync.delete(vault_rel)
                return

            if not Path(abs_path).exists():
                return

            try:
                content = Path(abs_path).read_text(encoding="utf-8")
            except Exception as exc:
                log.warning("Could not read %s: %s", abs_path, exc)
                return

            self._sync.upsert(abs_path, vault_rel, content)

        def on_created(self, event: "FileSystemEvent"):
            if not event.is_directory and _is_markdown(event.src_path):
                log.debug("FS event: CREATED  %s", event.src_path)
                self._schedule(event.src_path, "upsert")

        def on_modified(self, event: "FileSystemEvent"):
            if not event.is_directory and _is_markdown(event.src_path):
                log.debug("FS event: MODIFIED %s", event.src_path)
                self._schedule(event.src_path, "upsert")

        def on_deleted(self, event: "FileSystemEvent"):
            if not event.is_directory and _is_markdown(event.src_path):
                log.debug("FS event: DELETED  %s", event.src_path)
                self._schedule(event.src_path, "delete")

        def on_moved(self, event: "FileSystemEvent"):
            if not event.is_directory and _is_markdown(event.src_path):
                log.debug("FS event: MOVED    %s -> %s", event.src_path, event.dest_path)
                self._schedule(event.src_path, "delete")
                if _is_markdown(event.dest_path):
                    self._schedule(event.dest_path, "upsert")

else:
    VaultEventHandler = None  # type: ignore[misc, assignment]


# ---------------------------------------------------------------------------
# Vault scanner
# ---------------------------------------------------------------------------

_EXCLUDED_DIRS = {".obsidian", ".obsidian-linker", ".backup-linker", "node_modules", "venv", "env"}
_EXCLUDED_FILES = {"todo.md", "to do.md"}


def scan_vault_notes(vault_path: Path) -> List[str]:
    """Return sorted POSIX vault-relative paths for all .md files."""
    results: List[str] = []
    for root, dirs, files in os.walk(vault_path):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in _EXCLUDED_DIRS]
        for f in files:
            if not f.endswith(".md"):
                continue
            if f.lower() in _EXCLUDED_FILES:
                continue
            abs_p = Path(root) / f
            rel_p = abs_p.relative_to(vault_path).as_posix()
            results.append(rel_p)
    return sorted(results)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    cfg = _load_user_config()
    p = argparse.ArgumentParser(
        description="Obsidian Linker — real-time LanceDB sync daemon",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--vault", default=cfg.get("vault"),
                   help="Obsidian vault root directory (or set 'vault' in config.json)")
    p.add_argument("--model", default=cfg.get("model", DEFAULT_MODEL),
                   help="SentenceTransformers model name")
    p.add_argument("--batch-size", type=int, default=cfg.get("batch_size", 32),
                   help="Embedding batch size")
    p.add_argument("--debounce", type=float, default=cfg.get("debounce", 2.0),
                   help="Seconds to wait after last FS event before processing")
    p.add_argument("--no-embed", action="store_true", default=cfg.get("no_embed", False),
                   help="Metadata-only mode: skip embedding/LanceDB")
    p.add_argument("--reindex", action="store_true", default=cfg.get("reindex", False),
                   help="Force full re-index of all notes on startup (ignores mtime cache)")
    p.add_argument("--log-level", default=cfg.get("log_level", "INFO"),
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="Logging verbosity")
    p.add_argument("--log-file", default=cfg.get("log_file"),
                   help="Also write logs to this file (used by background autostart)")
    args = p.parse_args()
    if not args.vault:
        p.error("--vault is required (or set 'vault' in config.json next to vault_sync.py)")
    return args


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    args = _parse_args()

    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )

    vault_path = Path(args.vault).resolve()
    if not vault_path.is_dir():
        log.error("Vault path does not exist or is not a directory: %s", vault_path)
        sys.exit(1)

    if not HAS_WATCHDOG:
        log.error(
            "watchdog is not installed. Run: pip install watchdog\n"
            "The sync daemon requires watchdog to monitor file-system events."
        )
        sys.exit(1)

    log.info("=" * 60)
    log.info("Obsidian Linker — LanceDB Sync Daemon")
    log.info("Vault  : %s", vault_path)
    if not args.no_embed and HAS_LANCEDB:
        log.info("LanceDB: %s", vault_path / ".obsidian-linker" / LANCE_DIR_NAME)
    else:
        log.info("LanceDB: disabled")
    log.info("=" * 60)

    engine = SyncEngine(
        vault_path=vault_path,
        model_name=args.model,
        batch_size=args.batch_size,
        no_embed=args.no_embed,
    )

    note_paths = scan_vault_notes(vault_path)
    log.info("Found %d notes in vault.", len(note_paths))
    engine.initial_index(note_paths, force_reindex=args.reindex)

    handler = VaultEventHandler(engine, vault_path, args.debounce)
    observer = Observer()
    observer.schedule(handler, str(vault_path), recursive=True)
    observer.start()
    log.info("Watching for changes... (Ctrl+C to stop)")

    try:
        while True:
            time.sleep(1)
            if not observer.is_alive():
                log.error("Observer thread died — restarting.")
                observer = Observer()
                observer.schedule(handler, str(vault_path), recursive=True)
                observer.start()
    except KeyboardInterrupt:
        log.info("Stopping...")
        observer.stop()

    observer.join()
    engine.close()
    log.info("Sync daemon stopped cleanly.")


if __name__ == "__main__":
    main()

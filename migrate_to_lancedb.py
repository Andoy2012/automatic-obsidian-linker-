#!/usr/bin/env python3
"""
migrate_to_lancedb.py — one-way migration from the legacy SQLite caches
(embeddings_cache.db + notes_meta.db) to the unified LanceDB store.

The old design kept three things in SQLite:
  • notes_meta.db  → note metadata (title, tags, mtime, …) + an FTS5 table
  • embeddings_cache.db → dense embedding vectors (BLOB)

The new design keeps everything in a single LanceDB directory
(.obsidian-linker/lance_vectors/) with two tables:
  • metadata  — note metadata + full-text content (for FTS)
  • embeddings — dense vectors

Usage
-----
  python migrate_to_lancedb.py --vault /path/to/vault
  python migrate_to_lancedb.py --vault /path/to/vault --dry-run
  python migrate_to_lancedb.py --vault /path/to/vault --yes --remove-sqlite

Capabilities
------------
  • Auto-detects the legacy SQLite files (and tells you if there is nothing to do).
  • Dry-run mode reports exactly what would be migrated without touching anything.
  • Backs up the existing LanceDB directory before writing, and rolls back on
    any validation failure.
  • Validates that source and destination record counts match.
  • Archives (renames) the SQLite files after a successful migration.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Locate and load the main linker so we can reuse LanceStore
# ---------------------------------------------------------------------------

_HERE = Path(__file__).parent
_LINKER_PATH = _HERE / "obsidian_linker.py"


def _load_lance_store_class():
    spec = importlib.util.spec_from_file_location("obsidian_linker", _LINKER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


log = logging.getLogger("migrate_to_lancedb")


# ---------------------------------------------------------------------------
# SQLite readers (legacy caches)
# ---------------------------------------------------------------------------

def read_notes_meta(db_path: Path) -> Tuple[List[Tuple], Dict[str, str]]:
    """Return (metadata_rows, content_by_path) from notes_meta.db.

    metadata_rows is a list of (file_path, title, tags, content_hash, mtime,
    word_count). content_by_path maps file_path -> raw note text (from the FTS
    table, falling back to re-reading the file from disk).
    """
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT file_path, title, tags, content_hash, mtime, word_count "
            "FROM notes_meta"
        )
        rows = cur.fetchall()

        content_by_path: Dict[str, str] = {}
        try:
            cur.execute("SELECT path, content FROM fts")
            for path, content in cur.fetchall():
                if content:
                    content_by_path[path] = content
        except Exception as exc:
            log.debug("Could not read legacy FTS table: %s", exc)
        return rows, content_by_path
    finally:
        conn.close()


def read_embeddings(db_path: Path) -> List[Tuple[str, str, bytes]]:
    """Return (file_path, content_hash, embedding_blob) rows from embeddings_cache.db."""
    import numpy as np  # noqa: F401  (ensure numpy available before we loop)

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute("SELECT file_path, content_hash, embedding FROM embeddings")
        return cur.fetchall()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------

def migrate(vault: Path, remove_sqlite: bool, dry_run: bool) -> int:
    cache_dir = vault / ".obsidian-linker"
    lance_dir = cache_dir / "lance_vectors"
    notes_meta_db = cache_dir / "notes_meta.db"
    embeddings_db = cache_dir / "embeddings_cache.db"

    legacy_present = notes_meta_db.exists() or embeddings_db.exists()
    if not legacy_present:
        log.info("No legacy SQLite caches found at %s — nothing to migrate.", cache_dir)
        return 0

    log.info("Legacy SQLite caches detected:")
    if notes_meta_db.exists():
        log.info("  • metadata : %s", notes_meta_db)
    if embeddings_db.exists():
        log.info("  • vectors  : %s", embeddings_db)

    has_lancedb = (
        importlib.util.find_spec("lancedb") is not None
        and importlib.util.find_spec("pyarrow") is not None
    )
    if not has_lancedb:
        log.error("LanceDB / pyarrow not installed. Install with: pip install lancedb pyarrow")
        return 2
    if not importlib.util.find_spec("numpy"):
        log.error("numpy not installed. Install with: pip install numpy")
        return 2

    linker = _load_lance_store_class()
    LanceStore = linker.LanceStore

    # ---- Gather source data (works even in dry-run) ----
    meta_rows: List[Tuple] = []
    content_by_path: Dict[str, str] = {}
    embed_rows: List[Tuple[str, str, bytes]] = []
    embed_dim: Optional[int] = None

    if notes_meta_db.exists():
        meta_rows, content_by_path = read_notes_meta(notes_meta_db)
    if embeddings_db.exists():
        embed_rows = read_embeddings(embeddings_db)

    log.info("Source summary: %d metadata rows, %d embedding rows.", len(meta_rows), len(embed_rows))

    if dry_run:
        log.info("[DRY-RUN] No changes written. Re-run without --dry-run to migrate.")
        return 0

    # ---- Backup existing LanceDB so we can roll back on failure ----
    backup_dir: Optional[Path] = None
    if lance_dir.exists():
        backup_dir = lance_dir.with_name(lance_dir.name + ".bak")
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        shutil.copytree(lance_dir, backup_dir)
        log.info("Backed up existing LanceDB store to %s", backup_dir)

    store = LanceStore(lance_dir)
    try:
        # ---- Migrate metadata ----
        if meta_rows:
            log.info("Migrating %d metadata records into LanceDB 'metadata' table...", len(meta_rows))
            for i, (fp, title, tags, ch, mtime, wc) in enumerate(meta_rows):
                content = content_by_path.get(fp)
                if not content:
                    file_on_disk = vault / fp
                    if file_on_disk.exists():
                        try:
                            content = file_on_disk.read_text(encoding="utf-8")
                        except Exception:
                            content = ""
                    else:
                        content = ""
                if isinstance(tags, bytes):
                    tags = tags.decode("utf-8", "ignore")
                store.upsert_metadata(fp, title or Path(fp).stem, tags or "", ch, float(mtime or 0.0), int(wc or 0), content)
                if (i + 1) % 200 == 0:
                    log.info("  … %d / %d metadata records", i + 1, len(meta_rows))

        # ---- Migrate embeddings ----
        if embed_rows:
            import numpy as np
            dim = None
            records = []
            for fp, ch, blob in embed_rows:
                vec = np.frombuffer(blob, dtype=np.float32)
                if dim is None:
                    dim = vec.shape[0]
                elif vec.shape[0] != dim:
                    log.warning("Skipping %s: vector dimension %d != %d", fp, vec.shape[0], dim)
                    continue
                records.append((fp, ch, vec))
            if records:
                embed_dim = dim
                store.ensure_embeddings_table(dim)
                log.info("Migrating %d embedding records into LanceDB 'embeddings' table...", len(records))
                for i, (fp, ch, vec) in enumerate(records):
                    store.upsert_embedding(fp, ch, vec)
                    if (i + 1) % 200 == 0:
                        log.info("  … %d / %d embedding records", i + 1, len(records))

        store.ensure_fts_index()

        # ---- Validate ----
        migrated_meta = len(store.load_metadata()) if meta_rows else 0
        migrated_embed = len(store.load_embeddings()) if embed_rows else 0
        log.info("Destination summary: %d metadata rows, %d embedding rows.", migrated_meta, migrated_embed)

        if meta_rows and migrated_meta < len(meta_rows):
            raise RuntimeError(
                f"Metadata validation failed: expected {len(meta_rows)} but wrote {migrated_meta}."
            )
        if embed_rows and migrated_embed < len(embed_rows):
            raise RuntimeError(
                f"Embedding validation failed: expected {len(embed_rows)} but wrote {migrated_embed}."
            )

        log.info("Migration validated successfully.")

        # ---- Archive legacy SQLite files ----
        for db in (notes_meta_db, embeddings_db):
            if db.exists():
                archived = db.with_name(db.name + ".migrated")
                if archived.exists():
                    archived.unlink()
                if remove_sqlite:
                    db.rename(archived)
                    log.info("Archived legacy SQLite file: %s", archived)
                else:
                    log.info("Left legacy file in place: %s (pass --remove-sqlite to archive it).", db)

        if backup_dir is not None:
            shutil.rmtree(backup_dir, ignore_errors=True)

        return 0

    except Exception as exc:
        log.error("Migration failed: %s", exc)
        log.error("Rolling back to the pre-migration LanceDB backup.")
        try:
            if lance_dir.exists():
                shutil.rmtree(lance_dir, ignore_errors=True)
            if backup_dir is not None and backup_dir.exists():
                shutil.copytree(backup_dir, lance_dir)
                shutil.rmtree(backup_dir, ignore_errors=True)
            log.info("Rollback complete — your previous LanceDB data was restored.")
        except Exception as rb_exc:
            log.error("Rollback itself failed: %s", rb_exc)
        return 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    cfg: dict = {}
    cfg_path = _HERE / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}

    p = argparse.ArgumentParser(
        description="Migrate legacy SQLite caches to the unified LanceDB store.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--vault", default=cfg.get("vault"),
                   help="Obsidian vault root directory (or set 'vault' in config.json)")
    p.add_argument("--dry-run", action="store_true",
                   help="Report what would be migrated without writing anything.")
    p.add_argument("--yes", "-y", action="store_true",
                   help="Skip the interactive confirmation prompt.")
    p.add_argument("--remove-sqlite", action="store_true",
                   help="Archive (rename) the legacy SQLite files after a successful migration.")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="Logging verbosity")
    args = p.parse_args()
    if not args.vault:
        p.error("--vault is required (or set 'vault' in config.json).")
    return args


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )

    vault = Path(args.vault).resolve()
    if not vault.is_dir():
        log.error("Vault path does not exist or is not a directory: %s", vault)
        return 2

    if not args.dry_run and not args.yes:
        answer = input("This will migrate legacy SQLite caches into LanceDB. Continue? [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            log.info("Aborted by user.")
            return 0

    return migrate(vault, remove_sqlite=args.remove_sqlite, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())

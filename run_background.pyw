"""Launch vault_sync in the background using config.json (no console window)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config.json"


def main() -> None:
    if not CONFIG.exists():
        sys.exit(1)

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    vault = cfg.get("vault")
    if not vault:
        sys.exit(1)

    vault_path = Path(vault).resolve()
    log_file = vault_path / ".obsidian-linker" / "vault_sync.log"

    argv = [
        str(ROOT / "vault_sync.py"),
        "--vault",
        str(vault_path),
        "--debounce",
        str(cfg.get("debounce", 2.0)),
        "--log-level",
        cfg.get("log_level", "INFO"),
        "--log-file",
        str(log_file),
    ]
    if cfg.get("model"):
        argv.extend(["--model", cfg["model"]])
    if cfg.get("batch_size"):
        argv.extend(["--batch-size", str(cfg["batch_size"])])
    if cfg.get("no_embed"):
        argv.append("--no-embed")
    if cfg.get("reindex"):
        argv.append("--reindex")

    sys.argv = argv
    sys.path.insert(0, str(ROOT))
    import vault_sync

    vault_sync.main()


if __name__ == "__main__":
    main()

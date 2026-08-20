# Obsidian Auto-Linker & Relation Connector

A powerful Python tool to automatically connect related notes in your Obsidian vault. It finds unlinked plain-text references to other notes and wraps them in wikilinks. It can also analyze the semantic content similarity of your notes using TF-IDF and automatically add a "Related Notes" section at the bottom.

## Features

- **Direct Mentions Auto-linking**: Automatically scans notes and wraps plain text references to other notes in `[[wikilinks]]`.
  - **Folder-Scoped Connections (Default)**: Connections (both direct text mentions and semantic similarities) are strictly restricted to files in the exact same directory. This prevents cross-folder link pollution and resolves name collisions naturally.
  - **Cross-Folder Connections**: Using the `--cross-folder` flag, connections can cross folders. If a note name is globally unique, a clean short link `[[Note Name]]` is generated. If name collisions exist (same note name in different folders), the relative path `[[Folder/Note Name]]` is automatically used.
  - **Syntax Safety**: Safely bypasses YAML frontmatter, markdown code blocks, inline code, existing markdown/wikilinks, and HTML tags/comments to prevent corruption.
  - **Smart Boundaries**: Only links whole words. Accounts for special characters at boundary ends (e.g. `C++`, `.NET`) better than standard regex word boundaries (`\b`).
  - **Alias/Casing Preservation**: Preserves original case and formatting by using Obsidian aliases (e.g., `[[Python Basics|python basics]]`).
  - **Length-sorted Alternation**: Matches longer titles first to prevent partial linking (e.g., matching `Machine Learning` before matching `Learning`).
- **Semantic Relationship Footers**: Connects notes semantically, even without shared keywords!
  - **Local Semantic Embeddings**: Uses the `sentence-transformers` library (leveraging the local `all-MiniLM-L6-v2` model) to calculate high-quality vector embeddings of your note contents.
  - **Local Embedding Cache**: Stores computed note embeddings in a local SQLite database (`.obsidian-linker/embeddings_cache.db` inside your vault). Document hashes are used to track changes, so only new or modified notes are re-embedded.
  - **Zero-Config Fallback**: If the library is not installed, it automatically falls back to keyword-based TF-IDF similarity.
  - **Folder-Scoped Restriction (Default)**: Related notes lists are strictly restricted to notes in the same folder.
  - **Cross-Folder Expansion**: If `--cross-folder` is enabled, semantic suggestions can include notes from any folder in the vault.
- **Safety First**:
  - **Dry Run Mode (`-d` / `--dry-run`)**: Preview changes and matches in the console without writing anything to disk.
  - **Backup & Restore**: Automatically mirrors and backs up modified notes in `.backup-linker/` inside your vault. You can undo all changes at any time by running with the `--restore` flag.
  - **Stop-word Filtering**: Skips common words (like `the`, `and`, `about`) to avoid excessive, useless links.

---

## Installation

This script is highly portable:
- **Zero dependencies (Default)**: Runs out-of-the-box using pure Python libraries (utilizes keyword-based TF-IDF).
- **Deep Semantic Mode (Recommended)**: For advanced semantic similarity that connects notes without matching keywords (e.g. connecting a note about "automobile" to one about "car"), install `sentence-transformers`:
  ```bash
  pip install sentence-transformers
  ```
  *(Upon first run, it will automatically download a lightweight 80MB model to your local machine. It runs fully offline for privacy.)*

1. Download or copy [obsidian_linker.py](file:///C:/Users/Adrian/obsidian-linker/obsidian_linker.py) into your system.
2. Ensure you have Python 3.8 or higher installed:
   ```bash
   python --version
   ```

---

## Quick Start

### 1. Preview Changes (Dry Run)
Before modifying any files, always run a dry run to check what the script would change:
```bash
python obsidian_linker.py --vault "C:\path\to\your\obsidian\vault" --dry-run
```

### 2. Auto-Link Mentions & Add Related Notes
Run the script to update files in-place (this will automatically create a backup of any modified notes in `<vault-root>/.backup-linker/`):
```bash
python obsidian_linker.py --vault "C:\path\to\your\obsidian\vault"
```

### 3. Undo/Restore (Rollback)
If you aren't happy with the results or want to undo all modifications made by the script:
```bash
python obsidian_linker.py --vault "C:\path\to\your\obsidian\vault" --restore
```

---

## Command Line Arguments Reference

| Option | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `--vault` | `-v` | `.` | Path to your Obsidian vault directory. |
| `--folder` | `-f` | - | Specific subfolder within the vault to scan and process (relative to vault path). |
| `--dry-run` | `-d` | - | Perform a trial run with no changes written to disk. |
| `--no-backup` | - | - | Skip creating file backups before writing changes. |
| `--mode` | `-m` | `both` | Connection mode: `mentions`, `similarity`, or `both`. |
| `--similarity-threshold` | `-t` | `0.35` | Minimum cosine similarity score (0.0 to 1.0) to recommend a related note. |
| `--max-related` | `-k` | `5` | Maximum number of links to append to the "Related Notes" section. Set to 0 or less for no limit. |
| `--show-score` | - | - | Add similarity percentages (e.g. `Similarity: 25%`) next to the related links. |
| `--exclude` | - | - | List of folder names, filenames, or path substrings to ignore. |
| `--restore` | - | - | Reverts files from `.backup-linker` to their original paths. |
| `--tfidf` | - | - | Force keyword-based TF-IDF similarity even if `sentence-transformers` is installed. |
| `--cross-folder` | - | - | Allow links and similarities to connect across different folders in the vault. |
| `--batch-size` | - | `64` | Batch size for SentenceTransformers encoding. Lower if you run out of memory. |

### Vector cache strategy

- All embeddings, note metadata, and full-text content live in a single LanceDB store at `.obsidian-linker/lance_vectors/` (with ANN search). The legacy SQLite caches (`embeddings_cache.db` and `notes_meta.db`) have been removed.
- **Migration**: if you have an older vault with SQLite caches, run `python migrate_to_lancedb.py --vault /path/to/vault` once to move everything into LanceDB. Use `--dry-run` to preview, `--remove-sqlite` to archive the legacy files afterwards.
- **Background sync**: run `vault_sync.py` to keep the LanceDB store updated in real time as you edit notes.

### Example CLI Queries:

* **Limit scanning and linking to a specific folder (e.g., "Computer Science"):**
  ```bash
  python obsidian_linker.py -v "C:\MyVault" -f "Computer Science"
  ```

* **Only link text mentions (no similarity section):**
  ```bash
  python obsidian_linker.py -v "C:\MyVault" -m mentions
  ```

* **Only append similar notes, showing similarity score, filtering files with less than 20% similarity:**
  ```bash
  python obsidian_linker.py -v "C:\MyVault" -m similarity -t 0.20 --show-score
  ```

* **Exclude templates and archive folders:**
  ```bash
  python obsidian_linker.py -v "C:\MyVault" --exclude "Templates" "Archive" "daily-notes"
  ```

---

## Real-Time Sync Daemon (`vault_sync.py`)

For large vaults (300+ notes), run the sync daemon in the background so LanceDB stays up to date while you edit notes in Obsidian.

### Install dependencies

```bash
cd obsidian-linker
pip install -r requirements.txt
```

On first run, the embedding model (`BAAI/bge-small-en-v1.5`, ~130 MB) downloads automatically.

### Start the daemon

```bash
python vault_sync.py --vault "C:\path\to\your\obsidian\vault"
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--vault` | *(required)* | Obsidian vault root directory |
| `--model` | `BAAI/bge-small-en-v1.5` | SentenceTransformers model |
| `--batch-size` | `32` | Embedding batch size |
| `--debounce` | `2.0` | Seconds to wait after last file change before syncing |
| `--no-embed` | - | Metadata-only mode (skip LanceDB embeddings) |
| `--reindex` | - | Force full re-index on startup (ignore mtime cache) |
| `--log-level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, or `ERROR` |

The daemon writes to:

- `.obsidian-linker/notes_meta.db` — note metadata (title, tags, hash, mtime)
- `.obsidian-linker/lance_vectors/` — vector embeddings (shared with `obsidian_linker.py` at 300+ notes)

Stop with `Ctrl+C`.

### Run automatically at Windows login (no manual commands)

One-time setup — after this, the sync daemon starts every time you log in:

```powershell
cd C:\Users\Adrian\obsidian-linker
powershell -ExecutionPolicy Bypass -File install_autostart.ps1
```

This reads `config.json` (vault path is already set to your Obsidian vault) and registers a background task. Logs go to:

```
<your-vault>\.obsidian-linker\vault_sync.log
```

To stop autostart:

```powershell
powershell -ExecutionPolicy Bypass -File uninstall_autostart.ps1
```

Edit `config.json` to change vault path, debounce, or model — then log out and back in (or restart the task in Task Scheduler).

**Note:** `vault_sync.py` keeps embeddings in sync automatically. The auto-linker (`obsidian_linker.py`) still modifies note files, so it is not started automatically — run it when you want wikilinks added.

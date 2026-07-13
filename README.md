# automatic-obsidian-linker-
Intelligent Obsidian auto-linker that converts note mentions into [[wikilinks]] and generates semantic Related Notes using BAAI/bge-small-en-v1.5 via SentenceTransformers (with TF-IDF fallback). Features Trie-based linking, KeyBERT support, LanceDB/SQLite caching, backups, and dry-run mode.

Requirements
Python 3.10+
NumPy
SentenceTransformers (optional, enables semantic linking using BAAI/bge-small-en-v1.5)
LanceDB + PyArrow (optional, enables fast vector caching)
KeyBERT (optional, enables keyword-based linking)
SQLite (included with Python, used automatically as a fallback)

TO  RUN

ALL FOLDERS ONLY LINKING
python "C:\Users\obsidian-linker\obsidian_linker.py" --vault "C:\path\to\your\obsidian\vault"

SPECIFIC FOLDER ONLY LINKING
 python "C:\Users\obsidian-linker\obsidian_linker.py" --vault "C:\path\to\your\obsidian\vault" -f "FOLDER"

GLOBAL FOLDER LINKING
python "C:\Users\obsidian-linker\obsidian_linker.py" --vault "C:\path\to\your\obsidian\vault" --cross-folder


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

## Command Line Arguments Reference

| Option | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `--vault` | `-v` | `.` | Path to your Obsidian vault directory. |
| `--folder` | `-f` | - | Specific subfolder within the vault to scan and process (relative to vault path). |
| `--dry-run` | `-d` | - | Perform a trial run with no changes written to disk. |
| `--no-backup` | - | - | Skip creating file backups before writing changes. |
| `--mode` | `-m` | `both` | Connection mode: `mentions`, `similarity`, or `both`. |
| `--similarity-threshold` | `-t` | `0.15` | Minimum cosine similarity score (0.0 to 1.0) to recommend a related note. |
| `--max-related` | `-k` | `3` | Maximum number of links to append to the "Related Notes" section. Set to 0 or less for no limit. |
| `--show-score` | - | - | Add similarity percentages (e.g. `Similarity: 25%`) next to the related links. |
| `--exclude` | - | - | List of folder names, filenames, or path substrings to ignore. |
| `--restore` | - | - | Reverts files from `.backup-linker` to their original paths. |
| `--tfidf` | - | - | Force keyword-based TF-IDF similarity even if `sentence-transformers` is installed. |
| `--cross-folder` | - | - | Allow links and similarities to connect across different folders in the vault. |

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

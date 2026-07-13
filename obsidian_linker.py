#!/usr/bin/env python3
"""
Obsidian Auto-Linker and Relation Connector

This script scans an Obsidian vault and automatically connects related notes:
1. Direct Mentions Auto-linking: Scans note contents and turns plain-text mentions 
   of other note titles into [[wikilinks]], safely ignoring code blocks, frontmatter, 
   and existing links.
2. Semantic Relationships: Uses a pure-Python TF-IDF engine OR dense sentence
   embeddings (via SentenceTransformers) to calculate content similarity between
   notes and appends a "Related Notes" section at the end of each note.

Vector cache: Uses LanceDB (preferred) or SQLite as fallback for fast incremental
embedding storage and approximate nearest-neighbor search (ANN).

Features a full dry-run mode and a robust backup/restore mechanism for safety.
"""

import os
import re
import sys
import math
import shutil
import argparse
import hashlib
from collections import Counter
from pathlib import Path
import uuid

import importlib.util

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

HAS_SENTENCE_TRANSFORMERS = False
if HAS_NUMPY and importlib.util.find_spec("sentence_transformers") is not None:
    HAS_SENTENCE_TRANSFORMERS = True

HAS_KEYBERT = False
if importlib.util.find_spec("keybert") is not None:
    HAS_KEYBERT = True

HAS_LANCEDB = False
if importlib.util.find_spec("lancedb") is not None and importlib.util.find_spec("pyarrow") is not None:
    HAS_LANCEDB = True

# Model used for embeddings — changing this string invalidates the cache automatically
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# Common English stop words to exclude from TF-IDF and short-word linking
STOP_WORDS = {
    'the', 'and', 'a', 'of', 'to', 'in', 'is', 'you', 'that', 'it', 'he', 'was',
    'for', 'on', 'are', 'as', 'with', 'his', 'they', 'i', 'at', 'be', 'this',
    'have', 'from', 'or', 'one', 'had', 'by', 'word', 'but', 'not', 'what',
    'all', 'were', 'we', 'when', 'your', 'can', 'said', 'there', 'use', 'an',
    'each', 'which', 'she', 'do', 'how', 'their', 'if', 'will', 'up', 'other',
    'about', 'out', 'many', 'then', 'them', 'these', 'so', 'some', 'her',
    'would', 'make', 'like', 'him', 'into', 'has', 'look', 'two', 'more',
    'write', 'go', 'see', 'number', 'no', 'way', 'could', 'people', 'my',
    'than', 'first', 'water', 'been', 'call', 'who', 'oil', 'its', 'now',
    'find', 'long', 'down', 'day', 'did', 'get', 'come', 'made', 'may', 'part',
    'here', 'there', 'this', 'that', 'these', 'those', 'also', 'very', 'just'
}

# Comment tags to wrap the automatically generated related notes
RELATED_NOTES_START = "<!-- START_RELATED_NOTES -->"
RELATED_NOTES_END = "<!-- END_RELATED_NOTES -->"

# ---------------------------------------------------------------------------
# Vault scanning
# ---------------------------------------------------------------------------

def read_note_content(vault_path, rel_path):
    """
    Reads note file content on-demand to minimize memory usage.
    """
    file_path = Path(vault_path) / rel_path
    try:
        return file_path.read_text(encoding='utf-8')
    except Exception as e:
        print(f"Warning: Could not read {rel_path} - {e}", file=sys.stderr)
        return ""

def find_grade9_welcome_note(vault_path):
    """
    Searches the vault root (non-recursively) for the 'Welcome to Grade 9' note.
    Returns the note title string (without .md) if found, otherwise None.
    This note is intentionally excluded from the similarity scan but its title
    must be known so it can be pinned in every subject welcome note's Related Notes.
    """
    try:
        vault_dir = Path(vault_path).resolve()
        for p in vault_dir.iterdir():
            if p.is_file() and p.name.lower().startswith("welcome to grade 9") and p.suffix.lower() == ".md":
                return p.stem
    except Exception as e:
        print(f"Warning: Error scanning vault root for Grade 9 welcome note: {e}", file=sys.stderr)
    return None

def scan_vault(vault_path, exclude_patterns=None, subfolder=None):
    """
    Recursively scans the vault path for markdown files, skipping hidden files/folders.
    If subfolder is provided, only files in that subfolder (relative to vault_path) are scanned.
    Returns a list of relative paths as POSIX strings.
    """
    if exclude_patterns is None:
        exclude_patterns = []
        
    note_paths = []
    vault_dir = Path(vault_path).resolve()
    start_dir = vault_dir
    if subfolder:
        start_dir = (vault_dir / subfolder).resolve()
        try:
            start_dir.relative_to(vault_dir)
        except ValueError:
            print(f"Error: Subfolder '{subfolder}' is outside of the vault path '{vault_dir}'.", file=sys.stderr)
            sys.exit(1)
            
        if not start_dir.exists():
            print(f"Error: Subfolder '{subfolder}' does not exist.", file=sys.stderr)
            sys.exit(1)
            
    for root, dirs, files in os.walk(start_dir):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ['node_modules', 'venv', 'env', '.backup-linker']]
        
        for file in files:
            if file.endswith('.md'):
                file_lower = file.lower()
                if (file_lower.startswith("welcome to grade 9") or 
                    file_lower in ["todo.md", "to do.md"]):
                    continue
                    
                file_path = Path(root) / file
                rel_path = file_path.relative_to(vault_dir).as_posix()
                
                skip = False
                for pattern in exclude_patterns:
                    if pattern in rel_path or pattern in file:
                        skip = True
                        break
                if skip:
                    continue
                    
                note_paths.append(rel_path)
                    
    return note_paths

# ---------------------------------------------------------------------------
# Content protection / restoration
# ---------------------------------------------------------------------------

def protect_content(text):
    """
    Replaces sections of text that should not be auto-linked with placeholders.
    Protects YAML frontmatter, code blocks, inline code, existing wikilinks, markdown links, and HTML tags.
    Uses unique UUID-based placeholders to prevent collision with note text.
    """
    placeholders = []
    unique_suffix = uuid.uuid4().hex
    
    # 1. Frontmatter: only at the very start of the text
    frontmatter_match = re.match(r'^---\s*\n(.*?)\n---\s*\n', text, re.DOTALL)
    if frontmatter_match:
        full_fm = frontmatter_match.group(0)
        placeholder = f"__FM_PLACEHOLDER_{unique_suffix}_{len(placeholders)}__"
        placeholders.append((placeholder, full_fm))
        text = placeholder + text[len(full_fm):]
        
    # 2. Code blocks (```...```)
    def repl_code_block(match):
        placeholder = f"__CODEBLOCK_PLACEHOLDER_{unique_suffix}_{len(placeholders)}__"
        placeholders.append((placeholder, match.group(0)))
        return placeholder
    text = re.sub(r'```[\s\S]*?```', repl_code_block, text)
    
    # 3. Inline code (`...`)
    def repl_inline_code(match):
        placeholder = f"__INLINECODE_PLACEHOLDER_{unique_suffix}_{len(placeholders)}__"
        placeholders.append((placeholder, match.group(0)))
        return placeholder
    text = re.sub(r'`[^`\n]*?`', repl_inline_code, text)
    
    # 4. Existing wikilinks ([[...]])
    def repl_wikilink(match):
        placeholder = f"__WIKILINK_PLACEHOLDER_{unique_suffix}_{len(placeholders)}__"
        placeholders.append((placeholder, match.group(0)))
        return placeholder
    text = re.sub(r'\[\[[^\]]+\]\]', repl_wikilink, text)
    
    # 5. Existing markdown links ([...](...)) - Restrictive matching to avoid Catastrophic Backtracking
    def repl_mdlink(match):
        placeholder = f"__MDLINK_PLACEHOLDER_{unique_suffix}_{len(placeholders)}__"
        placeholders.append((placeholder, match.group(0)))
        return placeholder
    text = re.sub(r'\[[^\]]*\]\([^)]*\)', repl_mdlink, text)
    
    # 6. HTML comments or tags
    def repl_html(match):
        placeholder = f"__HTML_PLACEHOLDER_{unique_suffix}_{len(placeholders)}__"
        placeholders.append((placeholder, match.group(0)))
        return placeholder
    text = re.sub(r'<!--[\s\S]*?-->|<[^>]+>', repl_html, text)
    
    return text, placeholders

def restore_content(text, placeholders):
    """
    Restores the original content from placeholders in reverse order.
    """
    for placeholder, original in reversed(placeholders):
        text = text.replace(placeholder, original)
    return text

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def is_subject_welcome_note(rel_path):
    """
    Checks if a note is a subject Welcome note (e.g. starts with "1 welcome to").
    """
    filename = Path(rel_path).name.lower()
    return filename.startswith("1 welcome to")

def extract_metadata(content):
    """
    Parses tags from both YAML frontmatter and inline content.
    Returns a set of lowercase tag names.
    """
    tags = set()
    
    # 1. Parse frontmatter tags
    frontmatter_match = re.match(r'^---\s*\n(.*?)\n---\s*\n', content, re.DOTALL)
    if frontmatter_match:
        frontmatter_text = frontmatter_match.group(1)
        # Match "tags: [tag1, tag2]"
        tags_line_match = re.search(r'^tags:\s*\[(.*?)\]', frontmatter_text, re.MULTILINE)
        if tags_line_match:
            for t in tags_line_match.group(1).split(','):
                t_clean = t.strip().strip('"').strip("'")
                if t_clean:
                    tags.add(t_clean.lower())
        else:
            # Match block list tags
            tags_block_match = re.search(r'^tags:\s*\n((?:\s+- .*?\n)+)', frontmatter_text, re.MULTILINE)
            if tags_block_match:
                for line in tags_block_match.group(1).splitlines():
                    t_clean = line.strip().lstrip('-').strip().strip('"').strip("'")
                    if t_clean:
                        tags.add(t_clean.lower())
            else:
                # Match tags: tag1, tag2
                tags_simple_match = re.search(r'^tags:\s*([^\n]+)', frontmatter_text, re.MULTILINE)
                if tags_simple_match:
                    for t in tags_simple_match.group(1).split(','):
                        t_clean = t.strip().strip('"').strip("'")
                        if t_clean:
                            tags.add(t_clean.lower())
                            
    # 2. Parse inline tags in the content (outside frontmatter)
    content_no_fm = content[len(frontmatter_match.group(0)):] if frontmatter_match else content
    content_clean, _ = protect_content(content_no_fm)
    inline_tags = re.findall(r'(?<!\S)#([a-zA-Z][a-zA-Z0-9_\-/]*)', content_clean)
    for tag in inline_tags:
        tags.add(tag.lower())
        
    return tags

def prepare_text_for_embedding(rel_path, content):
    """
    Prepares text for deep semantic embedding by cleaning it and giving extra
    weight (repetition) to the note title and heading tags.
    """
    title = Path(rel_path).stem
    
    # Extract markdown headers (# Heading, ## Heading)
    headers = []
    for line in content.splitlines():
        line = line.strip()
        if line.startswith('#'):
            header_text = line.lstrip('#').strip()
            if header_text:
                headers.append(header_text)
                
    # Repeat title 3 times, repeat headers twice to weight them heavily
    weighted_text = f"{title}\n{title}\n{title}\n"
    if headers:
        weighted_text += "\n".join(headers) + "\n"
        weighted_text += "\n".join(headers) + "\n"
        
    clean_text, _ = protect_content(content)
    return weighted_text + clean_text

def get_link_target(p, all_base_names, folder_only):
    """
    Returns the appropriate link target for note path 'p'.
    If folder_only is True, or if the base name of 'p' is globally unique in the vault,
    returns just the base name. Otherwise, returns the relative path (with forward slashes)
    excluding the .md extension.
    """
    path_obj = Path(p)
    base = path_obj.stem
    if folder_only or len(all_base_names.get(base.lower(), [])) <= 1:
        return base
    else:
        return path_obj.with_suffix('').as_posix()

# ---------------------------------------------------------------------------
# Mention linking
# ---------------------------------------------------------------------------

class TrieNode:
    def __init__(self):
        self.children = {}
        self.phrase = None

def build_trie(phrases):
    """
    Builds a Trie from a collection of phrases.
    """
    root = TrieNode()
    for phrase in phrases:
        node = root
        for char in phrase.lower():
            node = node.children.setdefault(char, TrieNode())
        node.phrase = phrase
    return root

def trie_replace_mentions(text, trie_root, current_path, phrase_to_paths, current_folder, all_base_names, folder_only):
    """
    Performs high-performance multi-phrase searching and replacement using a Trie.
    Complexity is O(M) where M is the length of the document text.
    """
    new_link_placeholders = []
    result = []
    i = 0
    n = len(text)
    
    def is_word_char(c):
        return c.isalnum() or c == '_'

    while i < n:
        # Negative lookbehind equivalent
        if i > 0 and is_word_char(text[i - 1]):
            result.append(text[i])
            i += 1
            continue
            
        node = trie_root
        match_len = 0
        matched_phrase = None
        
        curr_idx = i
        while curr_idx < n:
            char_lower = text[curr_idx].lower()
            if char_lower not in node.children:
                break
            node = node.children[char_lower]
            curr_idx += 1
            if node.phrase is not None:
                # Negative lookahead equivalent
                if curr_idx == n or not is_word_char(text[curr_idx]):
                    match_len = curr_idx - i
                    matched_phrase = node.phrase
        
        if matched_phrase is not None:
            matched_text = text[i:i + match_len]
            matched_lower = matched_text.lower()
            targets = phrase_to_paths.get(matched_lower, [])
            
            filtered_targets = [p for p in targets if p != current_path]
            if filtered_targets:
                # Select the best target path (prefer same folder if available)
                same_folder_targets = [p for p in filtered_targets if os.path.dirname(p) == current_folder]
                best_target = same_folder_targets[0] if same_folder_targets else filtered_targets[0]
                
                link_target = get_link_target(best_target, all_base_names, folder_only)
                
                # Format the wikilink: preserve casing using | alias if necessary
                if matched_text == link_target:
                    link = f"[[{link_target}]]"
                else:
                    link = f"[[{link_target}|{matched_text}]]"
                    
                placeholder_name = f"__NEW_LINK_PLACEHOLDER_{len(new_link_placeholders)}__"
                new_link_placeholders.append((placeholder_name, link))
                result.append(placeholder_name)
                i += match_len
                continue
        
        result.append(text[i])
        i += 1
        
    replaced_text = "".join(result)
    return replaced_text, new_link_placeholders

def auto_link_mentions(content, trie_root, current_path, phrase_to_paths, all_base_names, folder_only=False):
    """
    Replaces unlinked text mentions of note titles with [[wikilinks]].
    """
    if not trie_root or not trie_root.children:
        return content, 0
        
    # Protect YAML, code blocks, existing links
    protected_text, placeholders = protect_content(content)
    
    current_folder = os.path.dirname(current_path)
    
    # Replace mentions using the O(M) Trie-based matcher
    replaced_text, new_link_placeholders = trie_replace_mentions(
        protected_text,
        trie_root,
        current_path,
        phrase_to_paths,
        current_folder,
        all_base_names,
        folder_only
    )
    
    links_added = len(new_link_placeholders)
    
    # Restore new links
    for placeholder, link in reversed(new_link_placeholders):
        replaced_text = replaced_text.replace(placeholder, link)
        
    # Restore original protected elements
    final_content = restore_content(replaced_text, placeholders)
    
    return final_content, links_added

# ---------------------------------------------------------------------------
# TF-IDF (fallback similarity)
# ---------------------------------------------------------------------------

def compute_tfidf_vectors(vault_path, note_paths):
    """
    Calculates normalized TF-IDF vectors for all notes using pure Python.
    Reads file contents iteratively to conserve memory.
    """
    doc_words = {}
    df = Counter()
    
    for rel_path in note_paths:
        content = read_note_content(vault_path, rel_path)
        if not content:
            continue
        # Remove markdown tags, code blocks, etc. to clean up text for similarity matching
        clean_text, _ = protect_content(content)
        # Tokenize
        words = [w for w in re.findall(r'[a-z0-9]{2,}', clean_text.lower()) if w not in STOP_WORDS]
        doc_words[rel_path] = Counter(words)
        for word in set(words):
            df[word] += 1
            
    N = len(note_paths)
    if N == 0:
        return {}
        
    # Calculate IDFs
    idf = {}
    for word, count in df.items():
        idf[word] = math.log(1 + (N / (1 + count)))
        
    # Calculate TF-IDF vectors and normalize them to unit length
    vectors = {}
    for rel_path, counts in doc_words.items():
        vector = {}
        for word, count in counts.items():
            vector[word] = count * idf[word]
            
        # L2 normalization
        norm = math.sqrt(sum(val ** 2 for val in vector.values()))
        if norm > 0:
            for word in vector:
                vector[word] /= norm
            vectors[rel_path] = vector
            
    return vectors

def cosine_similarity(v1, v2):
    """
    Computes cosine similarity between two unit vectors (simple dot product).
    """
    dot_product = 0.0
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    for word, val in v1.items():
        if word in v2:
            dot_product += val * v2[word]
    return dot_product

def cosine_similarity_dense(v1, v2):
    """
    Computes cosine similarity between two dense vectors using numpy.
    """
    dot = np.dot(v1, v2)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(dot / (norm1 * norm2))

# ---------------------------------------------------------------------------
# LanceDB vector store
# ---------------------------------------------------------------------------

def _content_hash(text):
    """SHA-256 hash of text + model name, used for cache invalidation."""
    return hashlib.sha256((text + ":" + EMBEDDING_MODEL).encode("utf-8")).hexdigest()

def _open_lancedb(cache_dir):
    """Open (or create) a LanceDB database in cache_dir. Returns db or None on failure."""
    try:
        import lancedb
        db = lancedb.connect(cache_dir)
        return db
    except Exception as e:
        print(f"Warning: Could not open LanceDB at '{cache_dir}': {e}", file=sys.stderr)
        return None

def _ensure_lancedb_table(db, dim):
    """
    Opens or creates the 'embeddings' table with the correct schema.
    Returns (table, needs_rebuild). needs_rebuild is True when the
    table's vector dimension doesn't match dim (model changed).
    """
    import pyarrow as pa

    schema = pa.schema([
        pa.field("file_path", pa.utf8()),
        pa.field("content_hash", pa.utf8()),
        pa.field("vector", pa.list_(pa.float32(), dim)),
    ])

    table_names = db.table_names()
    if "embeddings" in table_names:
        tbl = db.open_table("embeddings")
        # Check dimension matches; if not, drop and recreate
        try:
            existing_dim = tbl.schema.field("vector").type.list_size
            if existing_dim != dim:
                print(f"  Vector dimension changed ({existing_dim} → {dim}). Rebuilding LanceDB table...")
                db.drop_table("embeddings")
                tbl = db.create_table("embeddings", schema=schema)
        except Exception as e:
            print(f"Warning: Rebuilding LanceDB table failed: {e}", file=sys.stderr)
        return tbl
    else:
        return db.create_table("embeddings", schema=schema)

def load_embeddings_lancedb(db, paths_set):
    """
    Loads all cached embeddings from LanceDB into a dict:
      file_path -> {"content_hash": str, "vector": np.ndarray}
    Only loads rows for paths still in the vault (paths_set).
    Uses native PyArrow column reads — no pandas required.
    Returns an empty dict silently on first run (table not yet created).
    """
    # Table won't exist on the very first run — that's normal, not an error
    if "embeddings" not in db.table_names():
        return {}
    try:
        tbl = db.open_table("embeddings")
        arrow_tbl = tbl.to_arrow()
        file_paths = arrow_tbl.column("file_path").to_pylist()
        content_hashes = arrow_tbl.column("content_hash").to_pylist()
        vectors_col = arrow_tbl.column("vector").to_pylist()
        cache = {}
        for fp, ch, vec in zip(file_paths, content_hashes, vectors_col):
            if fp in paths_set:
                cache[fp] = {
                    "content_hash": ch,
                    "vector": np.array(vec, dtype=np.float32),
                }
        return cache
    except Exception as e:
        print(f"Warning: Could not load LanceDB embeddings: {e}", file=sys.stderr)
        return {}

def save_embeddings_lancedb(db, records, dim):
    """
    Upserts a list of dicts {"file_path", "content_hash", "vector"} into LanceDB.
    Uses merge_insert (upsert) so existing rows for unchanged files are preserved.
    """
    if not records:
        return
    try:
        import pyarrow as pa
        tbl = _ensure_lancedb_table(db, dim)

        # Build Arrow table
        pa_table = pa.table({
            "file_path": pa.array([r["file_path"] for r in records], type=pa.utf8()),
            "content_hash": pa.array([r["content_hash"] for r in records], type=pa.utf8()),
            "vector": pa.array(
                [r["vector"].tolist() for r in records],
                type=pa.list_(pa.float32(), dim)
            ),
        })

        # Upsert: delete existing rows for these paths then add new ones
        file_paths = [r["file_path"] for r in records]
        # Build a safe filter expression
        quoted = [f'"{p.replace(chr(34), chr(39))}"' for p in file_paths]
        filter_expr = "file_path IN (" + ", ".join(quoted) + ")"
        try:
            tbl.delete(filter_expr)
        except Exception:
            pass  # Table might be empty
        tbl.add(pa_table)
    except Exception as e:
        print(f"Warning: Could not save embeddings to LanceDB: {e}", file=sys.stderr)

def delete_orphaned_lancedb(db, active_paths_set):
    """Remove rows from LanceDB whose file_path is no longer in the vault."""
    # Table won't exist on the very first run — nothing to clean
    if "embeddings" not in db.table_names():
        return
    try:
        tbl = db.open_table("embeddings")
        arrow_tbl = tbl.to_arrow()
        all_paths = arrow_tbl.column("file_path").to_pylist()
        orphan_paths = [p for p in all_paths if p not in active_paths_set]
        if orphan_paths:
            quoted = [f'"{p.replace(chr(34), chr(39))}"' for p in orphan_paths]
            filter_expr = "file_path IN (" + ", ".join(quoted) + ")"
            tbl.delete(filter_expr)
            print(f"  Removed {len(orphan_paths)} stale embedding(s) from cache.")
    except Exception:
        pass  # Ignore unexpected errors during cleanup

def query_similar_lancedb(db, query_vector, top_k, exclude_path):
    """
    Uses LanceDB ANN search to find the top_k most similar notes.
    Returns a list of (file_path, similarity_score) tuples.
    Uses native PyArrow reads — no pandas required.
    """
    try:
        tbl = db.open_table("embeddings")
        arrow_result = (
            tbl.search(query_vector.tolist())
               .metric("cosine")
               .limit(top_k + 1)  # +1 so we can skip the query note itself
               .to_arrow()
        )
        file_paths = arrow_result.column("file_path").to_pylist()
        distances = arrow_result.column("_distance").to_pylist()
        out = []
        for fp, dist in zip(file_paths, distances):
            if fp == exclude_path:
                continue
            # LanceDB cosine metric returns distance = 1 - similarity
            similarity = 1.0 - float(dist)
            out.append((fp, similarity))
            if len(out) >= top_k:
                break
        return out
    except Exception as e:
        print(f"Warning: LanceDB ANN search failed: {e}", file=sys.stderr)
        return []

# ---------------------------------------------------------------------------
# SQLite fallback cache (kept for environments without LanceDB)
# ---------------------------------------------------------------------------

def _sqlite_load_cache(cursor):
    """Load all rows from SQLite embeddings table into a dict."""
    cache = {}
    try:
        cursor.execute("SELECT file_path, content_hash, embedding FROM embeddings")
        for file_path, content_hash, blob in cursor.fetchall():
            cache[file_path] = {
                "content_hash": content_hash,
                "vector": np.frombuffer(blob, dtype=np.float32).copy(),
            }
    except Exception as e:
        print(f"Warning: Error loading SQLite cache: {e}", file=sys.stderr)
    return cache

def _sqlite_upsert(cursor, conn, records):
    """Insert or replace a batch of embedding records in SQLite."""
    try:
        cursor.executemany(
            "INSERT OR REPLACE INTO embeddings (file_path, content_hash, embedding) VALUES (?, ?, ?)",
            [(r["file_path"], r["content_hash"], r["vector"].tobytes()) for r in records]
        )
        conn.commit()
    except Exception as e:
        print(f"Warning: Could not save embeddings to SQLite: {e}", file=sys.stderr)

# ---------------------------------------------------------------------------
# Main similarity computation (LanceDB-powered)
# ---------------------------------------------------------------------------

def compute_similarity_vectors(note_paths, vault_path, force_tfidf=False):
    """
    Computes similarity vectors. Uses SentenceTransformers if available and not forced to TF-IDF.
    Reads and hashes file contents iteratively to minimize memory footprint.

    Cache strategy (fastest first):
      1. LanceDB  — columnar Lance format, supports ANN index
      2. SQLite   — blob-based, brute-force search (legacy fallback)
      3. No cache — compute fresh every run

    Returns (vectors_dict, is_dense_flag).
    """
    if not (HAS_SENTENCE_TRANSFORMERS and not force_tfidf):
        if not force_tfidf:
            print("Note: 'sentence-transformers' package not found. Falling back to keyword-based similarity (TF-IDF).")
            print("To enable semantic connection without identical keywords, install it using:")
            print("  pip install sentence-transformers\n")
        else:
            print("Forcing keyword-based similarity (TF-IDF)...")
        return compute_tfidf_vectors(vault_path, note_paths), False

    # ------------------------------------------------------------------ #
    #  SentenceTransformers path                                           #
    # ------------------------------------------------------------------ #
    print("SentenceTransformers detected! Preparing semantic vector embeddings...")

    cache_dir = Path(vault_path) / ".obsidian-linker"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"Warning: Could not create cache directory: {e}", file=sys.stderr)

    paths_set = set(note_paths)
    vectors = {}

    # ---- Choose cache backend ---- #
    lance_db = None
    sqlite_conn = None
    sqlite_cursor = None
    use_lancedb = False
    use_sqlite = False

    if HAS_LANCEDB:
        lance_db = _open_lancedb(str(cache_dir / "lance_vectors"))
        if lance_db is not None:
            use_lancedb = True
            print("  Using LanceDB vector cache.")
    
    if not use_lancedb:
        # Fall back to SQLite
        try:
            import sqlite3
            sqlite_path = cache_dir / "embeddings_cache.db"
            sqlite_conn = sqlite3.connect(sqlite_path)
            sqlite_cursor = sqlite_conn.cursor()
            sqlite_cursor.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    file_path TEXT PRIMARY KEY,
                    content_hash TEXT,
                    embedding BLOB
                )
            """)
            sqlite_conn.commit()
            use_sqlite = True
            print("  Using SQLite embedding cache (install lancedb for faster ANN search).")
        except Exception as e:
            print(f"Warning: Could not initialize SQLite cache: {e}. Running without cache.", file=sys.stderr)

    # ---- Load cached embeddings ---- #
    cache_data = {}
    if use_lancedb:
        delete_orphaned_lancedb(lance_db, paths_set)
        cache_data = load_embeddings_lancedb(lance_db, paths_set)
    elif use_sqlite:
        cache_data = _sqlite_load_cache(sqlite_cursor)

    # ---- Determine which notes need (re-)embedding ---- #
    to_compute_paths = []
    to_compute_docs = []
    hashes = {}

    for p in note_paths:
        content = read_note_content(vault_path, p)
        text = prepare_text_for_embedding(p, content)
        h = _content_hash(text)
        hashes[p] = h
        if p in cache_data and cache_data[p]["content_hash"] == h:
            vectors[p] = cache_data[p]["vector"]
        else:
            to_compute_paths.append(p)
            to_compute_docs.append(text)

    # ---- Compute missing embeddings ---- #
    new_records = []
    if to_compute_paths:
        print(f"  Computing semantic embeddings for {len(to_compute_paths)} new/modified note(s)...")
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(EMBEDDING_MODEL)
            embeddings = model.encode(to_compute_docs, show_progress_bar=True)

            for i, p in enumerate(to_compute_paths):
                emb = embeddings[i].astype(np.float32)
                vectors[p] = emb
                new_records.append({
                    "file_path": p,
                    "content_hash": hashes[p],
                    "vector": emb,
                })
        except Exception as e:
            print(f"Error computing embeddings: {e}. Falling back to TF-IDF.", file=sys.stderr)
            # Clean up connections
            if use_sqlite and sqlite_conn:
                try: sqlite_conn.close()
                except Exception: pass
            return compute_tfidf_vectors(vault_path, note_paths), False
    else:
        print("  All notes are up-to-date in the vector cache. No new embeddings needed!")

    # ---- Persist new embeddings ---- #
    if new_records:
        dim = new_records[0]["vector"].shape[0]
        if use_lancedb:
            save_embeddings_lancedb(lance_db, new_records, dim)
            # Build/refresh ANN index for fast subsequent searches
            try:
                tbl = lance_db.open_table("embeddings")
                total_rows = tbl.count_rows()
                if total_rows >= 256:
                    print(f"  Building ANN index over {total_rows} vectors...")
                    tbl.create_index(
                        metric="cosine",
                        num_partitions=min(256, max(1, total_rows // 40)),
                        num_sub_vectors=min(96, dim // 4),
                        replace=True,
                    )
            except Exception:
                pass  # IVF-PQ index creation is optional; brute-force still works
        elif use_sqlite:
            _sqlite_upsert(sqlite_cursor, sqlite_conn, new_records)

    # ---- Clean up SQLite orphans ---- #
    if use_sqlite and sqlite_cursor:
        try:
            sqlite_cursor.execute("SELECT file_path FROM embeddings")
            all_cached = [row[0] for row in sqlite_cursor.fetchall()]
            orphans = [p for p in all_cached if p not in paths_set]
            if orphans:
                sqlite_cursor.executemany("DELETE FROM embeddings WHERE file_path = ?", [(p,) for p in orphans])
                sqlite_conn.commit()
        except Exception:
            pass
        try:
            sqlite_conn.close()
        except Exception:
            pass

    return vectors, True

# ---------------------------------------------------------------------------
# Related notes section
# ---------------------------------------------------------------------------

def update_related_notes_section(content, related_links):
    """
    Updates or appends the 'Related Notes' section in markdown content.
    """
    if not related_links:
        new_section = ""
    else:
        links_str = "\n".join(f"- {link}" for link in related_links)
        new_section = f"\n\n{RELATED_NOTES_START}\n## Related Notes\n{links_str}\n{RELATED_NOTES_END}"
        
    # Find existing section
    pattern = re.compile(
        re.escape(RELATED_NOTES_START) + r'[\s\S]*?' + re.escape(RELATED_NOTES_END)
    )
    
    if pattern.search(content):
        if not new_section:
            # Remove section and adjacent spaces/newlines
            content = re.sub(r'\s*' + re.escape(RELATED_NOTES_START) + r'[\s\S]*?' + re.escape(RELATED_NOTES_END), "", content)
        else:
            content = pattern.sub(new_section.strip(), content)
    else:
        if new_section:
            content = content.rstrip() + new_section
            
    return content

# ---------------------------------------------------------------------------
# Backup / restore
# ---------------------------------------------------------------------------

def backup_vault_file(vault_path, rel_path):
    """
    Backs up a file in a hidden backups directory in the vault.
    """
    vault_dir = Path(vault_path).resolve()
    backup_root = vault_dir / ".backup-linker"
    backup_root.mkdir(parents=True, exist_ok=True)
    
    src_file = vault_dir / rel_path
    dest_file = backup_root / rel_path
    
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_file, dest_file)

def restore_backups(vault_path):
    """
    Restores files from backups directory and cleans up the backups directory.
    """
    vault_dir = Path(vault_path).resolve()
    backup_root = vault_dir / ".backup-linker"
    if not backup_root.exists():
        print("No backups folder found at '.backup-linker'. Nothing to restore.")
        return
        
    restored_count = 0
    for root, _, files in os.walk(backup_root):
        for file in files:
            backup_file_path = Path(root) / file
            rel_path = backup_file_path.relative_to(backup_root)
            dest_file_path = vault_dir / rel_path
            
            dest_file_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup_file_path, dest_file_path)
            restored_count += 1
            
    # Remove backups directory
    shutil.rmtree(backup_root)
    print(f"Successfully restored {restored_count} files and cleared backup cache.")

# ---------------------------------------------------------------------------
# Similarity scoring (with optional LanceDB ANN)
# ---------------------------------------------------------------------------

def find_similar_notes(
    rel_path,
    similarity_vectors,
    tfidf_vectors,
    note_tags,
    candidate_paths,
    is_dense_embeddings,
    threshold,
    max_related,
    lance_db=None,
):
    """
    Returns a list of (link_target_path, score) tuples sorted by score descending.

    If lance_db is provided AND is_dense_embeddings is True, uses LanceDB's ANN
    search (fast). Otherwise falls back to brute-force cosine over candidate_paths.
    """
    current_vector = similarity_vectors.get(rel_path)
    if current_vector is None:
        return []

    use_ann = (lance_db is not None and is_dense_embeddings)

    if use_ann:
        # Retrieve more candidates than needed so we can re-score with tag boost
        fetch_k = max(max_related * 4, 20) if max_related > 0 else len(similarity_vectors)
        ann_results = query_similar_lancedb(lance_db, current_vector, fetch_k, rel_path)

        # Filter to candidate_paths (folder restriction)
        candidate_set = set(candidate_paths)
        scores = []
        for other_path, dense_score in ann_results:
            if other_path not in candidate_set:
                continue
            tfidf_score = cosine_similarity(
                tfidf_vectors.get(rel_path, {}),
                tfidf_vectors.get(other_path, {})
            )
            base_score = 0.7 * dense_score + 0.3 * tfidf_score

            tags1 = note_tags.get(rel_path, set())
            tags2 = note_tags.get(other_path, set())
            boost = min(len(tags1.intersection(tags2)) * 0.05, 0.20)
            final_score = min(base_score + boost, 1.0)

            if final_score >= threshold:
                scores.append((other_path, final_score))

    else:
        # Brute-force (TF-IDF or no LanceDB)
        scores = []
        for other_path in candidate_paths:
            if other_path == rel_path:
                continue
            other_vector = similarity_vectors.get(other_path)
            if other_vector is None:
                continue

            if is_dense_embeddings:
                dense_score = cosine_similarity_dense(current_vector, other_vector)
                tfidf_score = cosine_similarity(
                    tfidf_vectors.get(rel_path, {}),
                    tfidf_vectors.get(other_path, {})
                )
                base_score = 0.7 * dense_score + 0.3 * tfidf_score
            else:
                base_score = cosine_similarity(
                    tfidf_vectors.get(rel_path, {}),
                    tfidf_vectors.get(other_path, {})
                )

            tags1 = note_tags.get(rel_path, set())
            tags2 = note_tags.get(other_path, set())
            boost = min(len(tags1.intersection(tags2)) * 0.05, 0.20)
            final_score = min(base_score + boost, 1.0)

            if final_score >= threshold:
                scores.append((other_path, final_score))

    scores.sort(key=lambda x: x[1], reverse=True)
    if max_related > 0:
        scores = scores[:max_related]
    return scores

# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Obsidian Auto-Linker: connect related notes with wikilinks.")
    parser.add_argument("-v", "--vault", default=".", help="Path to your Obsidian vault (default: current directory)")
    parser.add_argument("-d", "--dry-run", action="store_true", help="Preview changes without saving them to disk")
    parser.add_argument("--no-backup", action="store_true", help="Disable automatic backups before modifying files")
    parser.add_argument("-m", "--mode", choices=["mentions", "similarity", "both"], default="both",
                        help="Linking mode: 'mentions' (find text mentions), 'similarity' (add Related Notes footer), or 'both' (default)")
    parser.add_argument("-t", "--similarity-threshold", type=float, default=0.30,
                        help="Similarity threshold (0.0 to 1.0) for semantic links (default: 0.30)")
    parser.add_argument("-k", "--max-related", type=int, default=5,
                        help="Maximum number of related notes to append per note. Set to 0 or less for no limit (default: 5)")
    parser.add_argument("--show-score", action="store_true", help="Include similarity percentage score in the output list")
    parser.add_argument("-f", "--folder", default=None, help="Specific subfolder within the vault to scan and process (relative to vault path)")
    parser.add_argument("--exclude", nargs="*", default=[], help="List of folder names, filenames, or substrings to exclude")
    parser.add_argument("--restore", action="store_true", help="Restore vault files from the .backup-linker cache")
    parser.add_argument("--tfidf", action="store_true", help="Force keyword-based TF-IDF similarity instead of semantic embeddings")
    parser.add_argument("--keybert", action="store_true", help="Use KeyBERT to extract keywords from each note and link them as aliases")
    parser.add_argument("--keybert-ngram", type=int, default=3, choices=[1, 2, 3],
                        help="Maximum word length of extracted keyphrases (1 to 3, default: 3)")
    parser.add_argument("--cross-folder", action="store_true", help="Allow links and similarities to connect across different folders in the vault")
    return parser.parse_args()

def run_keybert_extraction(vault_path, note_paths, args):
    note_keywords = {}
    if not args.keybert:
        return note_keywords
        
    if not HAS_KEYBERT:
        print("Error: 'keybert' package is not installed. Run 'pip install keybert' to use this option.", file=sys.stderr)
        sys.exit(1)
        
    print("Initializing KeyBERT model (this might take a few seconds)...")
    try:
        from keybert import KeyBERT
        kw_model = KeyBERT()
        print("Extracting keyphrases from notes using KeyBERT...")
        total_notes = len(note_paths)
        for i, rel_path in enumerate(note_paths):
            print(f"[{i+1}/{total_notes}] Extracting keyphrases from {rel_path}...")
            content = read_note_content(vault_path, rel_path)
            clean_text, _ = protect_content(content)
            clean_text = re.sub(r'#+\s+', '', clean_text)
            
            try:
                keywords = kw_model.extract_keywords(
                    clean_text,
                    keyphrase_ngram_range=(1, args.keybert_ngram),
                    stop_words='english',
                    use_mmr=True,
                    diversity=0.6,
                    top_n=5
                )
                note_keywords[rel_path] = [kw for kw, score in keywords]
            except Exception as e:
                print(f"Warning: Could not extract keywords for {rel_path} - {e}", file=sys.stderr)
                note_keywords[rel_path] = []
    except Exception as e:
        print(f"Error initializing KeyBERT: {e}", file=sys.stderr)
        sys.exit(1)
        
    return note_keywords

def prepare_linking_maps(note_paths, args, note_keywords):
    all_base_names = {}
    for p in note_paths:
        base = Path(p).stem
        base_lower = base.lower()
        all_base_names.setdefault(base_lower, []).append(p)

    notes_by_folder = {}
    for rel_path in note_paths:
        folder = os.path.dirname(rel_path)
        notes_by_folder.setdefault(folder, []).append(rel_path)

    folder_welcome_notes = {}
    for p in note_paths:
        if is_subject_welcome_note(p):
            folder = os.path.dirname(p)
            folder_welcome_notes[folder] = p

    folder_linking_data = {}
    for folder, paths in notes_by_folder.items():
        phrase_to_paths = {}
        for p in paths:
            title = Path(p).stem
            title_lower = title.lower()
            if title_lower in STOP_WORDS or len(title) < 2:
                continue
            phrase_to_paths.setdefault(title_lower, []).append(p)
            
        if args.keybert:
            for p in paths:
                kws = note_keywords.get(p, [])
                for kw in kws:
                    kw_lower = kw.lower()
                    if kw_lower in STOP_WORDS or len(kw) < 3:
                        continue
                    phrase_to_paths.setdefault(kw_lower, [])
                    if p not in phrase_to_paths[kw_lower]:
                        phrase_to_paths[kw_lower].append(p)
                        
        sorted_phrases = sorted(phrase_to_paths.keys(), key=len, reverse=True)
        trie_root = build_trie(sorted_phrases)
        folder_linking_data[folder] = {
            'sorted_titles': sorted_phrases,
            'phrase_to_paths': phrase_to_paths,
            'trie_root': trie_root
        }

    global_linking_data = {}
    if args.cross_folder:
        phrase_to_paths = {}
        for p in note_paths:
            title = Path(p).stem
            title_lower = title.lower()
            if title_lower in STOP_WORDS or len(title) < 2:
                continue
            phrase_to_paths.setdefault(title_lower, []).append(p)
            
        if args.keybert:
            for p in note_paths:
                kws = note_keywords.get(p, [])
                for kw in kws:
                    kw_lower = kw.lower()
                    if kw_lower in STOP_WORDS or len(kw) < 3:
                        continue
                    phrase_to_paths.setdefault(kw_lower, [])
                    if p not in phrase_to_paths[kw_lower]:
                        phrase_to_paths[kw_lower].append(p)
                        
        sorted_phrases = sorted(phrase_to_paths.keys(), key=len, reverse=True)
        trie_root = build_trie(sorted_phrases)
        global_linking_data = {
            'sorted_titles': sorted_phrases,
            'phrase_to_paths': phrase_to_paths,
            'trie_root': trie_root
        }

    return all_base_names, notes_by_folder, folder_welcome_notes, folder_linking_data, global_linking_data

def process_notes(vault_path, note_paths, all_base_names, notes_by_folder, folder_welcome_notes, 
                  folder_linking_data, global_linking_data, note_tags, tfidf_vectors, 
                  similarity_vectors, is_dense_embeddings, lance_db, grade9_welcome_title, args):
    modified_count = 0
    total_mentions_added = 0
    run_mentions = args.mode in ["mentions", "both"]
    run_similarity = args.mode in ["similarity", "both"]
    
    for rel_path in note_paths:
        content = read_note_content(vault_path, rel_path)
        if not content:
            continue
            
        current_folder = os.path.dirname(rel_path)
        new_content = content
        mentions_added = 0
        
        is_welcome = is_subject_welcome_note(rel_path)
        use_cross_folder = args.cross_folder and is_welcome
        
        # 1. Mentions linking
        if run_mentions:
            if not use_cross_folder:
                folder_data = folder_linking_data.get(current_folder, {'trie_root': None, 'phrase_to_paths': {}})
                new_content, mentions_added = auto_link_mentions(
                    new_content, 
                    folder_data.get('trie_root'), 
                    rel_path, 
                    folder_data.get('phrase_to_paths', {}),
                    all_base_names,
                    folder_only=True
                )
            else:
                new_content, mentions_added = auto_link_mentions(
                    new_content, 
                    global_linking_data.get('trie_root'), 
                    rel_path, 
                    global_linking_data.get('phrase_to_paths', {}),
                    all_base_names,
                    folder_only=False
                )
            total_mentions_added += mentions_added
            
        # 2. Similarity Related notes
        if run_similarity and rel_path in similarity_vectors:
            if not use_cross_folder:
                candidate_paths = notes_by_folder.get(current_folder, [])
            else:
                candidate_paths = note_paths

            top_scores = find_similar_notes(
                rel_path=rel_path,
                similarity_vectors=similarity_vectors,
                tfidf_vectors=tfidf_vectors,
                note_tags=note_tags,
                candidate_paths=candidate_paths,
                is_dense_embeddings=is_dense_embeddings,
                threshold=args.similarity_threshold,
                max_related=args.max_related,
                lance_db=lance_db,
            )

            related_links = []
            pinned_titles = set()

            if is_welcome and grade9_welcome_title:
                related_links.append(f"[[{grade9_welcome_title}]]")
                pinned_titles.add(grade9_welcome_title.lower())

            welcome_note_path = folder_welcome_notes.get(current_folder)
            if welcome_note_path and welcome_note_path != rel_path:
                welcome_title = Path(welcome_note_path).stem
                if welcome_title.lower() not in pinned_titles:
                    related_links.append(f"[[{welcome_title}]]")
                    pinned_titles.add(welcome_title.lower())
            
            for other_path, score in top_scores:
                other_title = get_link_target(other_path, all_base_names, not use_cross_folder)
                if other_title.lower() in pinned_titles:
                    continue
                if args.show_score:
                    related_links.append(f"[[{other_title}]] — Similarity: {int(score * 100)}%")
                else:
                    related_links.append(f"[[{other_title}]]")
                    
            new_content = update_related_notes_section(new_content, related_links)
            
        # Check if file changed
        if new_content != content:
            modified_count += 1
            if args.dry_run:
                diff_lines = []
                for orig, new in zip(content.splitlines(), new_content.splitlines()):
                    if orig != new:
                        diff_lines.append(f"  - {orig}\n  + {new}")
                print(f"[DRY-RUN] Would modify: {rel_path}")
                if diff_lines:
                    print('\n'.join(diff_lines[:4]))
                    if len(diff_lines) > 4:
                        print("  ...")
            else:
                if not args.no_backup:
                    backup_vault_file(vault_path, rel_path)
                try:
                    file_path = Path(vault_path) / rel_path
                    file_path.write_text(new_content, encoding='utf-8')
                except Exception as e:
                    print(f"Error: Could not write to {rel_path} - {e}", file=sys.stderr)

    return modified_count, total_mentions_added

def main():
    args = parse_args()
    vault_path = Path(args.vault).resolve()
    
    if args.restore:
        restore_backups(vault_path)
        return
        
    print(f"Scanning vault at: {vault_path}")
    if args.folder:
        print(f"Restricting scan to subfolder: {args.folder}")
    note_paths = scan_vault(vault_path, args.exclude, args.folder)
    total_notes = len(note_paths)
    print(f"Found {total_notes} notes in vault.")

    grade9_welcome_title = find_grade9_welcome_note(vault_path)
    if grade9_welcome_title:
        print(f"Grade 9 MOC note found: '{grade9_welcome_title}' - will be pinned in all subject welcome notes.")
    else:
        print("Note: No 'Welcome to Grade 9' note found in vault root. Skipping MOC pin.")

    if HAS_LANCEDB:
        print("LanceDB available - ANN-powered similarity search enabled")
    
    if total_notes == 0:
        print("No markdown notes found. Exiting.")
        return
        
    note_keywords = run_keybert_extraction(vault_path, note_paths, args)
    
    all_base_names, notes_by_folder, folder_welcome_notes, folder_linking_data, global_linking_data = \
        prepare_linking_maps(note_paths, args, note_keywords)
    
    run_similarity = args.mode in ["similarity", "both"]
    note_tags = {}
    tfidf_vectors = {}
    similarity_vectors = {}
    is_dense_embeddings = False
    lance_db = None
    
    if run_similarity:
        print("Extracting note tags and metadata...")
        for p in note_paths:
            content = read_note_content(vault_path, p)
            note_tags[p] = extract_metadata(content)
            
        tfidf_vectors = compute_tfidf_vectors(vault_path, note_paths)
        similarity_vectors, is_dense_embeddings = compute_similarity_vectors(note_paths, vault_path, args.tfidf)

        if HAS_LANCEDB and is_dense_embeddings and not args.tfidf:
            cache_dir = Path(vault_path) / ".obsidian-linker" / "lance_vectors"
            lance_db = _open_lancedb(str(cache_dir))
        
    modified_count, total_mentions_added = process_notes(
        vault_path, note_paths, all_base_names, notes_by_folder, folder_welcome_notes,
        folder_linking_data, global_linking_data, note_tags, tfidf_vectors,
        similarity_vectors, is_dense_embeddings, lance_db, grade9_welcome_title, args
    )
    
    # Report results
    print("\n--- Processing Summary ---")
    run_mentions = args.mode in ["mentions", "both"]
    if args.dry_run:
        print(f"Dry-run finished. Would modify {modified_count} out of {total_notes} files.")
        if run_mentions:
            print(f"Would have created ~{total_mentions_added} wikilinks via direct text mentions.")
    else:
        print(f"Finished updating vault. Modified {modified_count} out of {total_notes} files.")
        if not args.no_backup and modified_count > 0:
            print(f"Backups stored in: {Path(vault_path) / '.backup-linker'}")
            print("To revert all changes, run this script again with the '--restore' flag.")
        if run_mentions:
            print(f"Created {total_mentions_added} wikilinks via direct text mentions.")

if __name__ == "__main__":
    main()

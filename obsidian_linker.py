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

Vector cache: Uses LanceDB for fast incremental embedding storage,
approximate nearest-neighbor search (ANN), note metadata, and full-text search.

Features a full dry-run mode and a robust backup/restore mechanism for safety.
"""
print("DEBUG: Script starting", flush=True)

import os
import re
import sys
import math
import shutil
import argparse
import hashlib
import time
from collections import Counter
from pathlib import Path
import uuid

import importlib.util

# ---------------------------------------------------------------------------
# Global in-memory caches for per‑run note data and TF‑IDF lazy computation
# ---------------------------------------------------------------------------
# Cache raw note content to avoid multiple disk reads per run.
_NOTE_CACHE: dict[str, str] = {}
# Document frequency (DF) for TF‑IDF across the whole vault.
_TFIDF_DF: Counter = Counter()
# Inverse document frequency (IDF) computed once after DF collection.
_TFIDF_IDF: dict[str, float] = {}
# Lazy TF‑IDF vectors for notes that are actually needed.
_TFIDF_CACHE: dict[str, dict[str, float]] = {}

def _preload_notes(vault_path: Path, note_paths: list[str]):
    """Read each note once and store raw text in _NOTE_CACHE."""
    for rel in note_paths:
        try:
            _NOTE_CACHE[rel] = (vault_path / rel).read_text(encoding='utf-8')
        except Exception:
            _NOTE_CACHE[rel] = ""

def _extract_words_for_df(text: str) -> set[str]:
    """Return the set of unique words (excluding stop words) for DF counting."""
    clean, _ = protect_content(text)
    words = set(w for w in re.findall(r'[a-z0-9]{2,}', clean.lower()) if w not in STOP_WORDS)
    return words

def _build_tfidf_df(vault_path: Path, note_paths: list[str]):
    """Populate _TFIDF_DF and compute _TFIDF_IDF (L2‑normalized later)."""
    global _TFIDF_DF, _TFIDF_IDF
    N = len(note_paths)
    for rel in note_paths:
        content = _NOTE_CACHE.get(rel, "")
        if not content:
            continue
        for w in _extract_words_for_df(content):
            _TFIDF_DF[w] += 1
    # Compute IDF (log(1 + N/(1+df))) as in original implementation
    _TFIDF_IDF = {word: math.log(1 + (N / (1 + cnt))) for word, cnt in _TFIDF_DF.items()}

def _tfidf_vector(rel_path: str) -> dict[str, float]:
    """Return normalized TF‑IDF vector for a note, computing lazily.
    Uses the global _TFIDF_IDF for weighting and the global cache for raw content.
    """
    if rel_path in _TFIDF_CACHE:
        return _TFIDF_CACHE[rel_path]
    # Retrieve raw content from cache; fall back to reading file if missing (should not happen)
    raw = _NOTE_CACHE.get(rel_path)
    if raw is None:
        # As a safety net, read from disk
        raw = read_note_content(Path('.'), rel_path)
    clean, _ = protect_content(raw)
    words = [w for w in re.findall(r'[a-z0-9]{2,}', clean.lower()) if w not in STOP_WORDS]
    tf_counts = Counter(words)
    # Apply IDF weighting
    vec = {word: tf_counts[word] * _TFIDF_IDF.get(word, 0.0) for word in tf_counts}
    # L2 normalisation
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm > 0:
        for word in vec:
            vec[word] /= norm
    _TFIDF_CACHE[rel_path] = vec
    return vec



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
    Reads note file content, using the global cache if available.
    """
    # Use cached content if we have preloaded it
    cached = _NOTE_CACHE.get(rel_path)
    if cached is not None:
        return cached
    file_path = Path(vault_path) / rel_path
    try:
        content = file_path.read_text(encoding='utf-8')
        # Store in cache for future calls
        _NOTE_CACHE[rel_path] = content
        return content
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

MEDIA_CATEGORIES = {
    "books": {
        "folder_segment": "media/books/books",
        "base_link": "[[Book Search.base]]"
    },
    "anime": {
        "folder_segment": "media/anime/anime",
        "base_link": "[[Anime Search.base]]"
    },
    "games": {
        "folder_segment": "media/games/games",
        "base_link": "[[Game Search.base]]"
    },
    "movies": {
        "folder_segment": "media/movies/movies",
        "base_link": "[[Movie Search.base]]"
    },
    "music": {
        "folder_segment": "media/musics/musics",
        "base_link": "[[Music Search.base]]"
    }
}

def get_media_base_link(vault_path, rel_path):
    """
    Checks if a note is a media note (e.g. books, anime, games, movies).
    Returns the wikilink to its respective search base file if it is, otherwise None.
    """
    abs_path = (Path(vault_path) / rel_path).resolve()
    abs_path_str = str(abs_path).replace('\\', '/').lower()
    
    for category, info in MEDIA_CATEGORIES.items():
        if info["folder_segment"] in abs_path_str:
            return info["base_link"]
            
    # For backward compatibility with old folders
    if 'book search' in abs_path_str:
        return "[[Book Search.base]]"
        
    return None

def is_book_note(vault_path, rel_path):
    """
    Checks if a note is a book note (or any media note).
    """
    return get_media_base_link(vault_path, rel_path) is not None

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
    Uses cached content if available.
    """
    # Use cached raw content if already loaded via read_note_content
    raw = _NOTE_CACHE.get(rel_path)
    if raw is None:
        raw = content
    title = Path(rel_path).stem
    
    # Extract markdown headers (# Heading, ## Heading)
    headers = []
    for line in raw.splitlines():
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
    
    clean_text, _ = protect_content(raw)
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
    text_lower = text.lower()
    
    while i < n:
        # Negative lookbehind equivalent
        if i > 0:
            prev_c = text_lower[i - 1]
            if prev_c.isalnum() or prev_c == '_':
                result.append(text[i])
                i += 1
                continue
            
        node = trie_root
        match_len = 0
        matched_phrase = None
        
        curr_idx = i
        while curr_idx < n:
            char_lower = text_lower[curr_idx]
            if char_lower not in node.children:
                break
            node = node.children[char_lower]
            curr_idx += 1
            if node.phrase is not None:
                # Negative lookahead equivalent
                if curr_idx == n or not (text_lower[curr_idx].isalnum() or text_lower[curr_idx] == '_'):
                    match_len = curr_idx - i
                    matched_phrase = node.phrase
        
        if matched_phrase is not None:
            matched_text = text[i:i + match_len]
            matched_lower = text_lower[i:i + match_len]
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

def compute_tfidf_vectors(vault_path, note_paths, metadata_cache=None, content_hashes=None):
    """
    Calculates normalized TF-IDF vectors for all notes using pure Python.
    Reads file contents iteratively to conserve memory, utilizing cache if available.
    """
    doc_words = {}
    df = Counter()
    
    for rel_path in note_paths:
        cached_words = None
        c_hash = content_hashes.get(rel_path) if content_hashes else None
        
        if metadata_cache and c_hash:
            cached_words = metadata_cache.get_cached_tfidf(rel_path, c_hash)
            
        if cached_words is not None:
            doc_words[rel_path] = cached_words
        else:
            content = read_note_content(vault_path, rel_path)
            if not content:
                continue
            # Remove markdown tags, code blocks, etc. to clean up text for similarity matching
            clean_text, _ = protect_content(content)
            # Tokenize
            words = [w for w in re.findall(r'[a-z0-9]{2,}', clean_text.lower()) if w not in STOP_WORDS]
            word_counts = Counter(words)
            doc_words[rel_path] = word_counts
            
            # Save to cache if available
            if metadata_cache and c_hash:
                metadata_cache.save_tfidf(rel_path, c_hash, dict(word_counts))
                
        for word in doc_words[rel_path]:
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
        return lancedb.connect(cache_dir)
    except Exception as e:
        print(f"Warning: Could not open LanceDB at '{cache_dir}': {e}", file=sys.stderr)
        return None


def _esc(s: str) -> str:
    """Escape double-quotes for LanceDB filter expressions."""
    return s.replace('"', "'")


class LanceStore:
    """Single LanceDB-backed store for embeddings, note metadata, and full-text search.

    Two tables live in the same LanceDB directory:
      • ``embeddings`` — file_path, content_hash, vector[dim]   (dense ANN search)
      • ``metadata``  — file_path, title, tags, content_hash, mtime, word_count,
                        last_synced, content                    (metadata + FTS)

    This replaces the previous dual SQLite + LanceDB setup so there is only one
    store to keep consistent.
    """

    EMBED_TABLE = "embeddings"
    META_TABLE = "metadata"

    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.dim = None
        self.db = _open_lancedb(str(self.cache_dir))
        self._embed_tbl = None
        self._meta_tbl = None

    def _list_tables(self):
        if self.db is None:
            return []
        try:
            tl = self.db.list_tables()
        except Exception:
            try:
                return list(self.db.table_names())
            except Exception:
                return []
        if hasattr(tl, "tables"):
            names = tl.tables
        elif isinstance(tl, (list, tuple)):
            names = tl
        else:
            try:
                names = list(tl)
            except Exception:
                names = []
        result = []
        for n in names:
            if isinstance(n, str):
                result.append(n)
            elif hasattr(n, "name"):
                result.append(n.name)
            else:
                result.append(str(n))
        return result

    # ------------------------------------------------------------------
    # embeddings table
    # ------------------------------------------------------------------
    def _create_or_open_table(self, name, schema, vector_dim):
        """Open an existing LanceDB table, or create it if absent.

        Falls back to removing a stale directory (left behind by a crashed
        create) and retrying once, so a partially-written table does not wedge
        every subsequent run.
        """
        # 1. Open if it already exists.
        try:
            tbl = self.db.open_table(name)
            if vector_dim is not None:
                try:
                    if tbl.schema.field("vector").type.list_size != vector_dim:
                        print(f"  Vector dimension changed ({tbl.schema.field('vector').type.list_size} -> {vector_dim}). Rebuilding LanceDB table...")
                        self.db.drop_table(name)
                        tbl = self.db.create_table(name, schema=schema)
                except Exception as e:
                    print(f"Warning: Rebuilding LanceDB table failed: {e}", file=sys.stderr)
            return tbl
        except Exception:
            pass

        # 2. Create it.
        try:
            return self.db.create_table(name, schema=schema)
        except Exception as e:
            msg = str(e)
            if "already exists" in msg:
                import shutil
                orphan = self.cache_dir / (name + ".lance")
                try:
                    if orphan.exists():
                        shutil.rmtree(orphan, ignore_errors=True)
                    return self.db.create_table(name, schema=schema)
                except Exception:
                    pass
            # 3. Last resort: try opening again (may have been created elsewhere).
            try:
                return self.db.open_table(name)
            except Exception:
                raise

    def _ensure_embed_table(self, dim):
        if self._embed_tbl is not None:
            return self._embed_tbl
        if self.db is None:
            return None
        self.dim = dim
        import pyarrow as pa
        schema = pa.schema([
            pa.field("file_path", pa.utf8()),
            pa.field("content_hash", pa.utf8()),
            pa.field("vector", pa.list_(pa.float32(), dim)),
        ])
        self._embed_tbl = self._create_or_open_table(self.EMBED_TABLE, schema, dim)
        return self._embed_tbl

    def _embed_table(self):
        if self._embed_tbl is not None:
            return self._embed_tbl
        if self.db is None or self.EMBED_TABLE not in self._list_tables():
            return None
        self._embed_tbl = self.db.open_table(self.EMBED_TABLE)
        return self._embed_tbl

    def upsert_embedding(self, file_path, content_hash, vector):
        # Backward compatibility: single upsert uses batch method
        self.upsert_embeddings([{"file_path": file_path, "content_hash": content_hash, "vector": vector}])

    def upsert_embeddings(self, records):
        """Batch upsert a list of embedding records.
        Each record is a dict with keys: file_path, content_hash, vector (numpy array).
        """
        if not records:
            return
        # Assume all vectors have same dimensionality
        dim = records[0]["vector"].shape[0]
        tbl = self._ensure_embed_table(dim)
        if tbl is None:
            return
        import pyarrow as pa
        # Delete any existing rows for these file_paths
        paths = [r["file_path"] for r in records]
        quoted = [_esc(p) for p in paths]
        try:
            tbl.delete("file_path IN (" + ", ".join(quoted) + ")")
        except Exception:
            pass
        # Build column arrays
        file_path_arr = pa.array([r["file_path"] for r in records], type=pa.utf8())
        content_hash_arr = pa.array([r["content_hash"] for r in records], type=pa.utf8())
        vector_arr = pa.array([r["vector"].tolist() for r in records], type=pa.list_(pa.float32(), dim))
        row = pa.table({
            "file_path": file_path_arr,
            "content_hash": content_hash_arr,
            "vector": vector_arr,
        })
        tbl.add(row)

    def delete_embedding(self, file_path):
        tbl = self._embed_table()
        if tbl is None:
            return
        try:
            tbl.delete(f'file_path = "{_esc(file_path)}"')
        except Exception:
            pass

    def has_embedding(self, file_path, content_hash):
        row = self._get_embed_row(file_path)
        return row is not None and row[0] == content_hash

    def get_embedding(self, file_path):
        row = self._get_embed_row(file_path)
        if row is None:
            return None
        return row[0], np.array(row[1], dtype=np.float32)

    def _get_embed_row(self, file_path):
        tbl = self._embed_table()
        if tbl is None:
            return None
        try:
            arrow = tbl.search().where(f'file_path = "{_esc(file_path)}"').to_arrow()
            if len(arrow) == 0:
                return None
            return (
                arrow.column("content_hash")[0].as_py(),
                arrow.column("vector")[0].as_py(),
            )
        except Exception:
            return None

    def load_embeddings(self, paths_set=None):
        tbl = self._embed_table()
        if tbl is None:
            return {}
        try:
            arrow_tbl = tbl.to_arrow()
            file_paths = arrow_tbl.column("file_path").to_pylist()
            content_hashes = arrow_tbl.column("content_hash").to_pylist()
            vectors_col = arrow_tbl.column("vector").to_pylist()
            cache = {}
            for fp, ch, vec in zip(file_paths, content_hashes, vectors_col):
                if paths_set is None or fp in paths_set:
                    cache[fp] = {
                        "content_hash": ch,
                        "vector": np.array(vec, dtype=np.float32),
                    }
            return cache
        except Exception as e:
            print(f"Warning: Could not load LanceDB embeddings: {e}", file=sys.stderr)
            return {}

    def delete_orphaned_embeddings(self, active_paths_set):
        tbl = self._embed_table()
        if tbl is None:
            return
        try:
            arrow_tbl = tbl.to_arrow()
            all_paths = arrow_tbl.column("file_path").to_pylist()
            orphan_paths = [p for p in all_paths if p not in active_paths_set]
            if orphan_paths:
                self.delete_embedding_many(orphan_paths)
                print(f"  Removed {len(orphan_paths)} stale embedding(s) from cache.")
        except Exception:
            pass

    def delete_embedding_many(self, paths):
        tbl = self._embed_table()
        if tbl is None or not paths:
            return
        try:
            quoted = [_esc(p) for p in paths]
            tbl.delete("file_path IN (" + ", ".join(quoted) + ")")
        except Exception:
            pass

    def search_similar(self, query_vector, top_k, exclude_path):
        tbl = self._embed_table()
        if tbl is None:
            return []
        try:
            arrow_result = (
                tbl.search(query_vector.tolist())
                   .metric("cosine")
                   .limit(top_k + 1)
                   .to_arrow()
            )
            file_paths = arrow_result.column("file_path").to_pylist()
            distances = arrow_result.column("_distance").to_pylist()
            out = []
            for fp, dist in zip(file_paths, distances):
                if fp == exclude_path:
                    continue
                out.append((fp, 1.0 - float(dist)))
                if len(out) >= top_k:
                    break
            return out
        except Exception as e:
            print(f"Warning: LanceDB ANN search failed: {e}", file=sys.stderr)
            return []

    def ensure_embeddings_table(self, dim):
        """Create the embeddings table for the given vector dimension if needed."""
        return self._ensure_embed_table(dim)

    def refresh_ann_index(self):
        tbl = self._embed_table()
        if tbl is None:
            return
        try:
            n = tbl.count_rows()
            if n >= 256:
                dim = self.dim or tbl.schema.field("vector").type.list_size
                from lancedb.index import IvfPq
                tbl.create_index(
                    "vector",
                    config=IvfPq(
                        distance_type="cosine",
                        num_partitions=min(256, max(1, n // 40)),
                        num_sub_vectors=min(96, dim // 4),
                    ),
                    replace=True,
                )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # metadata table (replaces notes_meta.db + FTS5 virtual table)
    # ------------------------------------------------------------------
    def _ensure_meta_table(self):
        if self._meta_tbl is not None:
            return self._meta_tbl
        if self.db is None:
            return None
        import pyarrow as pa
        schema = pa.schema([
            pa.field("file_path", pa.utf8()),
            pa.field("title", pa.utf8()),
            pa.field("tags", pa.utf8()),
            pa.field("content_hash", pa.utf8()),
            pa.field("mtime", pa.float64()),
            pa.field("word_count", pa.int32()),
            pa.field("last_synced", pa.float64()),
            pa.field("content", pa.utf8()),
        ])
        self._meta_tbl = self._create_or_open_table(self.META_TABLE, schema, None)
        return self._meta_tbl

    def _meta_table(self):
        if self._meta_tbl is not None:
            return self._meta_tbl
        if self.db is None or self.META_TABLE not in self._list_tables():
            return None
        self._meta_tbl = self.db.open_table(self.META_TABLE)
        return self._meta_tbl

    def upsert_metadata(self, file_path, title, tags, content_hash, mtime, word_count, content):
        # Backward compatibility: single upsert uses batch method
        self.upsert_metadata_batch([{"file_path": file_path, "title": title, "tags": tags, "content_hash": content_hash, "mtime": mtime, "word_count": word_count, "content": content}])

    def upsert_metadata_batch(self, records):
        """Batch upsert a list of metadata records.
        Each record is a dict with keys: file_path, title, tags, content_hash, mtime, word_count, content.
        """
        if not records:
            return
        tbl = self._ensure_meta_table()
        if tbl is None:
            return
        import pyarrow as pa
        # Delete any existing rows for these file_paths
        paths = [r["file_path"] for r in records]
        quoted = [_esc(p) for p in paths]
        try:
            tbl.delete("file_path IN (" + ", ".join(quoted) + ")")
        except Exception:
            pass
        # Prepare column arrays
        file_path_arr = pa.array([r["file_path"] for r in records], type=pa.utf8())
        title_arr = pa.array([r["title"] for r in records], type=pa.utf8())
        # Tags stored as comma‑separated string
        tags_arr = pa.array([",".join(sorted(r["tags"])) if isinstance(r["tags"], (set, list)) else (r["tags"] or "") for r in records], type=pa.utf8())
        content_hash_arr = pa.array([r["content_hash"] for r in records], type=pa.utf8())
        mtime_arr = pa.array([float(r["mtime"]) for r in records], type=pa.float64())
        word_count_arr = pa.array([int(r["word_count"]) for r in records], type=pa.int32())
        now = time.time()
        last_synced_arr = pa.array([float(now) for _ in records], type=pa.float64())
        content_arr = pa.array([r["content"] if r["content"] is not None else "" for r in records], type=pa.utf8())
        row = pa.table({
            "file_path": file_path_arr,
            "title": title_arr,
            "tags": tags_arr,
            "content_hash": content_hash_arr,
            "mtime": mtime_arr,
            "word_count": word_count_arr,
            "last_synced": last_synced_arr,
            "content": content_arr,
        })
        tbl.add(row)

    def get_metadata(self, file_path):
        tbl = self._meta_table()
        if tbl is None:
            return None
        try:
            arrow = tbl.search().where(f'file_path = "{_esc(file_path)}"').to_arrow()
            if len(arrow) == 0:
                return None
            return {
                "title": arrow.column("title")[0].as_py(),
                "tags": set(
                    t.strip().lower()
                    for t in (arrow.column("tags")[0].as_py() or "").split(",")
                    if t.strip()
                ),
                "content_hash": arrow.column("content_hash")[0].as_py(),
                "mtime": arrow.column("mtime")[0].as_py(),
                "word_count": arrow.column("word_count")[0].as_py(),
            }
        except Exception:
            return None

    def delete_metadata(self, file_path):
        tbl = self._meta_table()
        if tbl is None:
            return
        try:
            tbl.delete(f'file_path = "{_esc(file_path)}"')
        except Exception:
            pass

    def load_metadata(self, paths_set=None):
        tbl = self._meta_table()
        if tbl is None:
            return {}
        try:
            arrow = tbl.to_arrow()
            rows = {}
            for i in range(arrow.num_rows):
                fp = arrow.column("file_path")[i].as_py()
                if paths_set is not None and fp not in paths_set:
                    continue
                rows[fp] = {
                    "title": arrow.column("title")[i].as_py(),
                    "tags": set(
                        t.strip().lower()
                        for t in (arrow.column("tags")[i].as_py() or "").split(",")
                        if t.strip()
                    ),
                    "content_hash": arrow.column("content_hash")[i].as_py(),
                    "mtime": arrow.column("mtime")[i].as_py(),
                    "word_count": arrow.column("word_count")[i].as_py(),
                }
            return rows
        except Exception:
            return {}

    def ensure_fts_index(self):
        tbl = self._meta_table()
        if tbl is None:
            return
        try:
            from lancedb.index import FTS
            tbl.create_index("content", config=FTS())
        except Exception:
            pass

    def full_text_search(self, query, top_k):
        tbl = self._meta_table()
        if tbl is None:
            return []
        try:
            results = tbl.search(query, query_type="fts").limit(top_k * 3).to_list()
        except Exception as e:
            print(f"Warning: LanceDB full-text search failed: {e}", file=sys.stderr)
            return []
        if not results:
            return []
        out = [(r.get("file_path"), r.get("_score", 0.0)) for r in results]
        if len(out) == 1:
            return [(out[0][0], 1.0)]
        scores = [s for _, s in out]
        lo, hi = min(scores), max(scores)
        spread = hi - lo
        if spread < 1e-9:
            return [(fp, 1.0) for fp, _ in out]
        return [(fp, (s - lo) / spread) for fp, s in out]

    def close(self):
        self._embed_tbl = None
        self._meta_tbl = None
        self.db = None

class MetadataCache:
    """LanceDB-backed cache for note metadata (replaces notes_meta.db).

    TF-IDF term frequencies stay in memory only, matching the migration plan.
    """

    def __init__(self, vault_path, cache_dir_override=None):
        self.vault_path = Path(vault_path).resolve()
        self.cache_dir = Path(cache_dir_override) if cache_dir_override else self.vault_path / ".obsidian-linker"
        self.lance_dir = self.cache_dir / "lance_vectors"
        self.store = None
        self.enabled = False
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.store = LanceStore(self.lance_dir)
            self.enabled = True
            self._tfidf_cache = {}
        except Exception as e:
            print(f"Warning: Could not initialize metadata cache: {e}", file=sys.stderr)

    def get_cached_metadata(self, rel_path, disk_mtime):
        if not self.enabled:
            return None
        meta = self.store.get_metadata(rel_path)
        if meta and abs(meta["mtime"] - disk_mtime) < 0.5:
            return {
                "tags": meta["tags"],
                "content_hash": meta["content_hash"],
            }
        return None

    def get_cached_tfidf(self, rel_path, content_hash):
        if not self.enabled:
            return None
        tf_json = self._tfidf_cache.get((rel_path, content_hash))
        if tf_json:
            try:
                import json
                return Counter(json.loads(tf_json))
            except Exception:
                pass
        return None

    def save_metadata(self, rel_path, title, tags, content_hash, disk_mtime, word_count, content=None):
        if not self.enabled:
            return
        try:
            self.store.upsert_metadata(rel_path, title, tags, content_hash, disk_mtime, word_count, content)
        except Exception as e:
            print(f"Warning: Error saving metadata cache for {rel_path}: {e}", file=sys.stderr)

    def save_tfidf(self, rel_path, content_hash, term_frequencies):
        if not self.enabled:
            return
        try:
            import json
            self._tfidf_cache[(rel_path, content_hash)] = json.dumps(term_frequencies)
        except Exception as e:
            print(f"Warning: Error saving TF-IDF cache for {rel_path}: {e}", file=sys.stderr)

    def close(self):
        if self.store is not None:
            try:
                self.store.close()
            except Exception:
                pass

# ---------------------------------------------------------------------------
# Main similarity computation (LanceDB-powered)
# ---------------------------------------------------------------------------

def compute_similarity_vectors(note_paths, vault_path, force_tfidf=False, batch_size=64, content_hashes=None, cache_dir_override=None):
    """
    Computes similarity vectors. Uses SentenceTransformers if available and not forced to TF-IDF.
    Reads and hashes file contents iteratively to minimize memory footprint.

    Cache strategy:
      1. LanceDB  — single store holding embeddings + note metadata, with ANN index
      2. No cache — compute fresh every run (when LanceDB is unavailable)

    Returns (vectors_dict, is_dense_flag, used_lancedb).
    """
    if not (HAS_SENTENCE_TRANSFORMERS and not force_tfidf):
        if not force_tfidf:
            print("Note: 'sentence-transformers' package not found. Falling back to keyword-based similarity (TF-IDF).")
            print("To enable semantic connection without identical keywords, install it using:")
            print("  pip install sentence-transformers\n")
        else:
            print("Forcing keyword-based similarity (TF-IDF)...")
        return compute_tfidf_vectors(vault_path, note_paths, None, content_hashes), False, False

    # ------------------------------------------------------------------ #
    #  SentenceTransformers path                                           #
    # ------------------------------------------------------------------ #
    print("SentenceTransformers detected! Preparing semantic vector embeddings...")

    # Auto-detect the best available device: CUDA GPU > Apple MPS > DirectML (AMD/Intel) > CPU
    device = "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            device = "cuda"
            print(f"  GPU detected (CUDA): using {torch.cuda.get_device_name(0)} for fast encoding.")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
            print("  Apple Silicon GPU (MPS) detected: using it for fast encoding.")
        else:
            # Try DirectML — works on AMD/Intel integrated & discrete GPUs on Windows
            # via the torch-directml package (pip install torch-directml)
            try:
                import torch_directml
                device = torch_directml.device()
                gpu_name = torch_directml.device_name(torch_directml.default_device())
                print(f"  DirectML GPU detected: using '{gpu_name}' for fast encoding.")
                print("  (DirectML via torch-directml — AMD/Intel GPU acceleration on Windows)")
            except Exception:
                print("  No GPU detected - encoding on CPU. This may be slow for large vaults.")
                print("  Tip: for AMD/Intel GPU acceleration on Windows, run:")
                print("       pip install torch-directml")
    except ImportError:
        print("  Warning: torch not importable directly; defaulting to CPU.", file=sys.stderr)

    # Batch size controls how many documents are encoded at once.
    # Lower values use less memory; higher values are faster on GPU.

    cache_dir = Path(cache_dir_override) if cache_dir_override else Path(vault_path) / ".obsidian-linker"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"Warning: Could not create cache directory: {e}", file=sys.stderr)

    paths_set = set(note_paths)
    vectors = {}

    # ---- Single LanceDB store (embeddings + metadata) ---- #
    store = LanceStore(cache_dir / "lance_vectors")
    use_lancedb = HAS_LANCEDB and store.db is not None
    if use_lancedb:
        print(f"  Using LanceDB vector cache ({len(note_paths)} notes).")
    else:
        print("  Warning: LanceDB not available — embeddings will be computed but not cached.")

    # ---- Load cached embeddings ---- #
    cache_data = {}
    if use_lancedb:
        store.delete_orphaned_embeddings(paths_set)
        cache_data = store.load_embeddings(paths_set)

    # ---- Determine which notes need (re-)embedding ---- #
    to_compute_paths = []
    to_compute_docs = []
    hashes = {}

    for p in note_paths:
        h = content_hashes.get(p) if content_hashes else None
        text = None
        if h is None:
            content = read_note_content(vault_path, p)
            text = prepare_text_for_embedding(p, content)
            h = _content_hash(text)
            
        hashes[p] = h
        if p in cache_data and cache_data[p]["content_hash"] == h:
            vectors[p] = cache_data[p]["vector"]
        else:
            if text is None:
                content = read_note_content(vault_path, p)
                text = prepare_text_for_embedding(p, content)
            to_compute_paths.append(p)
            to_compute_docs.append(text)

    cache_hits = len(note_paths) - len(to_compute_paths)
    if cache_hits > 0:
        print(f"  Cache hit: {cache_hits}/{len(note_paths)} notes loaded from cache (skipping re-embedding).")

    # ---- Compute missing embeddings ---- #
    new_records = []
    if to_compute_paths:
        print(f"  Encoding {len(to_compute_paths)} new/modified note(s) on {device.upper()} (batch_size={batch_size})...")
        try:
            from sentence_transformers import SentenceTransformer
            try:
                model = SentenceTransformer(EMBEDDING_MODEL, device=device, local_files_only=True)
            except Exception:
                model = SentenceTransformer(EMBEDDING_MODEL, device=device)
            # normalize_embeddings=True: the model returns pre-normalized unit vectors,
            # so cosine similarity == dot product (no extra L2 pass needed).
            embeddings = model.encode(
                to_compute_docs,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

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
            return compute_tfidf_vectors(vault_path, note_paths), False, False
    else:
        print("  All notes are up-to-date in the vector cache. No new embeddings needed!")

    # ---- Persist new embeddings ---- #
    if new_records and use_lancedb:
        store.upsert_embeddings(new_records)
        store.refresh_ann_index()
    elif new_records and not use_lancedb:
        print("  Warning: LanceDB unavailable — new embeddings are not persisted.")

    # Pre-normalize all vectors to ensure they are unit length for fast dot-product cosine similarity
    if HAS_NUMPY:
        for p, vec in vectors.items():
            norm = np.linalg.norm(vec)
            if norm > 0:
                vectors[p] = vec / norm

    return vectors, True, use_lancedb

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
    
    src_file = (vault_dir / rel_path).resolve()
    
    # Safely handle relative paths containing '..' to keep backup inside backup_root
    safe_rel_path = rel_path.replace("..", "_up_")
    dest_file = backup_root / safe_rel_path
    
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
            rel_path = backup_file_path.relative_to(backup_root).as_posix()
            
            # Restore original relative path with '..'
            orig_rel_path = rel_path.replace("_up_", "..")
            dest_file_path = vault_dir / orig_rel_path
            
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
    dense_matrix=None,
    path_to_idx=None,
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
        ann_results = lance_db.search_similar(current_vector, fetch_k, rel_path)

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
        if is_dense_embeddings and HAS_NUMPY:
            valid_candidates = []
            if dense_matrix is not None and path_to_idx is not None:
                candidate_indices = []
                for other_path in candidate_paths:
                    if other_path == rel_path:
                        continue
                    idx_val = path_to_idx.get(other_path)
                    if idx_val is not None:
                        valid_candidates.append(other_path)
                        candidate_indices.append(idx_val)
                if candidate_indices:
                    matrix = dense_matrix[candidate_indices]
                    dense_scores = np.dot(matrix, current_vector)
            else:
                candidate_vecs = []
                for other_path in candidate_paths:
                    if other_path == rel_path:
                        continue
                    other_vector = similarity_vectors.get(other_path)
                    if other_vector is not None:
                        valid_candidates.append(other_path)
                        candidate_vecs.append(other_vector)
                if valid_candidates:
                    matrix = np.stack(candidate_vecs)
                    dense_scores = np.dot(matrix, current_vector)
            
            if valid_candidates:
                
                for idx, other_path in enumerate(valid_candidates):
                    dense_score = float(dense_scores[idx])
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
            for other_path in candidate_paths:
                if other_path == rel_path:
                    continue
                
                if is_dense_embeddings:
                    other_vector = similarity_vectors.get(other_path)
                    if other_vector is None:
                        continue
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
    parser.add_argument("--cache-dir", default=None, help="Directory for LanceDB cache (overrides default .obsidian-linker inside the vault)")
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
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size for SentenceTransformers encoding. Lower this (e.g. 16) if you run out of memory (default: 64)")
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
    
    dense_matrix = None
    path_to_idx = None
    if run_similarity and is_dense_embeddings and HAS_NUMPY and similarity_vectors:
        all_paths_list = list(similarity_vectors.keys())
        path_to_idx = {p: i for i, p in enumerate(all_paths_list)}
        dense_matrix = np.stack([similarity_vectors[p] for p in all_paths_list])
    
    for rel_path in note_paths:
        content = read_note_content(vault_path, rel_path)
        if not content:
            continue
            
        current_folder = os.path.dirname(rel_path)
        new_content = content
        mentions_added = 0
        
        is_welcome = is_subject_welcome_note(rel_path)
        media_base_link = get_media_base_link(vault_path, rel_path)
        is_book = media_base_link is not None
        use_cross_folder = args.cross_folder
        
        # 1. Mentions linking
        if run_mentions and not is_book:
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
        if (run_similarity or is_book) and (rel_path in similarity_vectors or is_book):
            if is_book:
                related_links = [media_base_link]
            else:
                if is_welcome:
                    top_scores = []
                else:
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
                        dense_matrix=dense_matrix,
                        path_to_idx=path_to_idx,
                    )

                related_links = []
                pinned_titles = set()

                if is_welcome and grade9_welcome_title:
                    related_links.append(f"[[{grade9_welcome_title}]]")
                    pinned_titles.add(grade9_welcome_title.lower())

                welcome_note_path = None
                temp_folder = current_folder
                while temp_folder:
                    if temp_folder in folder_welcome_notes:
                        welcome_note_path = folder_welcome_notes[temp_folder]
                        break
                    parent = os.path.dirname(temp_folder)
                    if parent == temp_folder:
                        break
                    temp_folder = parent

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
    # If cache directory not provided, default to an env var or the vault's .obsidian-linker folder
    if not args.cache_dir:
        args.cache_dir = os.getenv("LANCEDB_CACHE_DIR") or str(Path(args.vault).resolve() / ".obsidian-linker")
    vault_path = Path(args.vault).resolve()
    
    if args.restore:
        restore_backups(vault_path)
        return
    
    print(f"Scanning vault at: {vault_path}")
    if args.folder:
        print(f"Restricting scan to subfolder: {args.folder}")
    note_paths = scan_vault(vault_path, args.exclude, args.folder)
    
    # Scan all sibling Media category folders (Books, Anime, Games, Movies)
    SIBLING_MEDIA_DIRS = [
        vault_path.parent / "Media" / "Books" / "Books",
        vault_path.parent / "Media" / "Anime" / "Anime",
        vault_path.parent / "Media" / "Games" / "Games",
        vault_path.parent / "Media" / "Movies" / "Movies",
        vault_path.parent / "Media" / "Musics" / "Musics",
        # Legacy path for backward compatibility
        vault_path.parent / "Media" / "Book Search" / "Books",
    ]
    total_sibling_count = 0
    for sibling_dir in SIBLING_MEDIA_DIRS:
        if sibling_dir.exists() and sibling_dir.is_dir():
            print(f"Detected sibling media folder at: {sibling_dir}")
            dir_count = 0
            for root, dirs, files in os.walk(sibling_dir):
                dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ['node_modules', 'venv', 'env', '.backup-linker']]
                for file in files:
                    if file.endswith('.md'):
                        file_path = Path(root) / file
                        try:
                            rel_path = os.path.relpath(file_path, vault_path).replace('\\', '/')
                            if rel_path not in note_paths:
                                note_paths.append(rel_path)
                                dir_count += 1
                        except ValueError:
                            pass
            if dir_count > 0:
                print(f"  Added {dir_count} notes from {sibling_dir.name}.")
                total_sibling_count += dir_count

    total_notes = len(note_paths)
    print(f"Found {total_notes} notes in total (vault + {total_sibling_count} sibling media notes).")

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
    
    metadata_cache = MetadataCache(vault_path, args.cache_dir)
    try:
        if run_similarity:
            print("Extracting note tags and metadata...")
            content_hashes = {}
        changed_note_paths = []
        for p in note_paths:
            file_path = vault_path / p
            disk_mtime = 0.0
            try:
                disk_mtime = os.path.getmtime(file_path)
            except OSError:
                pass
            
            cached = metadata_cache.get_cached_metadata(p, disk_mtime)
            if cached is not None:
                # Unchanged note – use cached tags and content hash
                note_tags[p] = cached["tags"]
                content_hashes[p] = cached["content_hash"]
            else:
                # Changed or new note – will need full processing
                changed_note_paths.append(p)
                content = read_note_content(vault_path, p)
                note_tags[p] = extract_metadata(content)
                text = prepare_text_for_embedding(p, content)
                h = _content_hash(text)
                content_hashes[p] = h
                
                # Save to cache
                title = Path(p).stem
                words_count = len(re.findall(r'[a-z0-9]{2,}', content.lower())) if content else 0
                metadata_cache.save_metadata(p, title, note_tags[p], h, disk_mtime, words_count, content)
        
        # Preload all notes into cache and build global TF-IDF DF/IDF
        _preload_notes(vault_path, note_paths)
        _build_tfidf_df(vault_path, note_paths)
        # Compute TF‑IDF vectors only for changed notes (lazy via _tfidf_vector)
        tfidf_vectors = {p: _tfidf_vector(p) if p in changed_note_paths else {} for p in note_paths}
        
        similarity_vectors, is_dense_embeddings, used_lancedb = compute_similarity_vectors(
            note_paths, vault_path, args.tfidf, batch_size=args.batch_size, content_hashes=content_hashes, cache_dir_override=args.cache_dir
        )
        
        if HAS_LANCEDB and is_dense_embeddings and used_lancedb and not args.tfidf:
            lance_db = metadata_cache.store
        
        modified_count, total_mentions_added = process_notes(
            vault_path, note_paths, all_base_names, notes_by_folder, folder_welcome_notes,
            folder_linking_data, global_linking_data, note_tags, tfidf_vectors,
            similarity_vectors, is_dense_embeddings, lance_db, grade9_welcome_title, args
        )
    finally:
        metadata_cache.close()
    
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

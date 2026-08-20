#!/usr/bin/env python3
"""
MCP Server — bridges OpenCode to the Obsidian Local REST API + vector brain.

Configuration:
  - Set OBSIDIAN_LINKER_TOKEN env var, or add "token" to config.json
  - Set OBSIDIAN_LINKER_SSL_VERIFY=1 to enable SSL verification
"""

from __future__ import annotations

import json
import logging
import os
import sys
import urllib.parse
import urllib.request
import urllib.error
import ssl
from pathlib import Path

from utils import load_embedding_model

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONFIG_PATH = Path(__file__).parent / "config.json"

def _load_config() -> dict:
    try:
        if CONFIG_PATH.exists():
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}

_config = _load_config()

API_BASE = os.environ.get("OBSIDIAN_LINKER_API_BASE", "http://127.0.0.1:27123")
TOKEN = os.environ.get("OBSIDIAN_LINKER_TOKEN") or _config.get("token", "")

if not TOKEN:
    logging.warning(
        "No API token configured. Set OBSIDIAN_LINKER_TOKEN env var or add "
        "'token' to config.json. API calls will fail without authentication."
    )

# SSL verification — disabled by default for localhost REST API,
# but configurable via env var for remote setups.
SSL_VERIFY = os.environ.get("OBSIDIAN_LINKER_SSL_VERIFY", "").lower() in ("1", "true", "yes")
SSL_CTX = ssl.create_default_context()
if not SSL_VERIFY:
    SSL_CTX.check_hostname = False
    SSL_CTX.verify_mode = ssl.CERT_NONE

def vault_path() -> Path:
    cfg = _config
    return Path(cfg.get("vault", ".")).resolve()

# ---------------------------------------------------------------------------
# Load obsidian-linker helpers for vector brain
# ---------------------------------------------------------------------------

HAS_VECTORS = False
_linker = None
try:
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("_ol", str(Path(__file__).parent / "obsidian_linker.py"))
    _linker = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_linker)
    HAS_VECTORS = True
except Exception:
    pass

# ---------------------------------------------------------------------------
# Cached model to avoid re-loading on every query
# ---------------------------------------------------------------------------

def _get_model(model_name: str):
    """Return a process-wide cached SentenceTransformer instance (see utils)."""
    return load_embedding_model(model_name)


# ---------------------------------------------------------------------------
# Lazy-loaded imports for hybrid search & reranker
# ---------------------------------------------------------------------------

_hybrid_search = None
_reranker = None


def _get_hybrid_search():
    global _hybrid_search
    if _hybrid_search is None:
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location("_hs", str(Path(__file__).parent / "hybrid_search.py"))
        _hybrid_search = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_hybrid_search)
    return _hybrid_search


def _get_reranker():
    global _reranker
    if _reranker is None:
        from rerank import rerank_chunks as _rc
        _reranker = _rc
    return _reranker


# ---------------------------------------------------------------------------
# LLM config
# ---------------------------------------------------------------------------

def _llm_config() -> dict:
    cfg = _config
    llm_cfg = cfg.get("llm", {})
    return {
        "provider": llm_cfg.get("provider", "ollama"),
        "endpoint": llm_cfg.get("endpoint", "http://127.0.0.1:11434"),
        "model": llm_cfg.get("model", "llama3.2"),
        "api_key": llm_cfg.get("api_key", ""),
    }


def _ask_llm(query: str, context: str) -> str:
    """Send query + context to an LLM and return the generated answer."""
    llm = _llm_config()
    system = (
        "You are a knowledgeable assistant with access to the user's personal Obsidian notes. "
        "Answer the question based ONLY on the context provided. "
        "If the context lacks sufficient information, say so clearly. "
        "Cite the source filenames when possible."
    )
    user = f"Context from notes:\n{context}\n\nQuestion: {query}"

    if llm["provider"] == "ollama":
        data = json.dumps({
            "model": llm["model"], "system": system, "prompt": user, "stream": False,
        }).encode()
        req = urllib.request.Request(
            f"{llm['endpoint'].rstrip('/')}/api/generate",
            data=data, headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read()).get("response", "")
        except Exception as e:
            return f"[LLM error: {e}]"

    if llm["provider"] == "openai":
        data = json.dumps({
            "model": llm["model"],
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }).encode()
        headers = {"Content-Type": "application/json"}
        if llm["api_key"]:
            headers["Authorization"] = f"Bearer {llm['api_key']}"
        req = urllib.request.Request(
            f"{llm['endpoint'].rstrip('/')}/v1/chat/completions",
            data=data, headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"]
        except Exception as e:
            return f"[LLM error: {e}]"

    return f"[Unknown LLM provider: {llm['provider']}]"


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def api_call(method: str, path: str, data=None, raw_body: bool = False) -> dict:
    """
    Call the Obsidian Local REST API.

    By default `data` is JSON-encoded and sent as `application/json` (used for
    PATCH instructions and structured payloads). When `raw_body=True`, `data`
    is sent as plain markdown text (`Content-Type: text/markdown`) — the
    format PUT/POST note endpoints require; JSON-encoding note content there
    would corrupt the note.
    """
    url = f"{API_BASE}{path}"
    headers = {
        "Authorization": f"Bearer {TOKEN}",
        "Accept": "application/json",
    }
    body = None
    if data is not None:
        if raw_body:
            body = data.encode("utf-8") if isinstance(data, str) else data
            headers["Content-Type"] = "text/markdown; charset=utf-8"
        else:
            body = json.dumps(data).encode() if not isinstance(data, bytes) else data
            headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, context=SSL_CTX, timeout=10) as r:
            payload = r.read()
            if not payload:
                return {}  # e.g. 204 No Content
            try:
                return json.loads(payload)
            except json.JSONDecodeError:
                # Note-content endpoints return raw markdown, not JSON —
                # surface it under "content" so read/move callers can use it.
                return {"content": payload.decode("utf-8", errors="replace")}
    except urllib.error.HTTPError as e:
        return {"error": e.code, "body": e.read().decode()}
    except urllib.error.URLError as e:
        return {"error": "connection_failed", "body": str(e.reason)}


# ---------------------------------------------------------------------------
# Vector-based intelligent retrieval (uses pre-computed cache)
# ---------------------------------------------------------------------------

def _scan_vault_notes(vault: Path) -> list[str]:
    """Scan vault for markdown notes, reusing linker helper when available."""
    if _linker is not None:
        try:
            return _linker.scan_vault(str(vault))
        except Exception:
            pass
    # Fallback: manual scan
    notes = []
    exclude = {".obsidian", ".obsidian-linker", ".backup-linker", "node_modules", "venv", "env"}
    for root, dirs, files in os.walk(vault):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in exclude]
        for f in files:
            if f.endswith(".md"):
                notes.append(Path(root, f).relative_to(vault).as_posix())
    return notes


def _load_cached_vectors(vault: Path) -> tuple[dict, bool]:
    """Load pre-computed vectors from the LanceDB cache without recomputing."""
    import numpy as np
    cache_dir = vault / ".obsidian-linker"
    lance_dir = cache_dir / "lance_vectors"

    if lance_dir.exists() and HAS_VECTORS and _linker is not None:
        try:
            store = _linker.LanceStore(lance_dir)
            cache = store.load_embeddings()
            if cache:
                logging.info("Loaded %d vectors from LanceDB cache", len(cache))
                return cache, True
        except Exception as e:
            logging.debug("LanceDB cache load failed: %s", e)
    return {}, False


def semantic_search(query: str, top_k: int = 5) -> list[dict]:
    """Semantic search using pre-computed vector cache (fast) or compute on-the-fly (slow)."""
    if not HAS_VECTORS or _linker is None:
        return [{"error": "Vector dependencies not installed (sentence-transformers / numpy)"}]

    import numpy as np
    vault = vault_path()
    notes = _scan_vault_notes(vault)
    if not notes:
        return []

    # Fast path: load pre-computed vectors from cache
    cached, has_cache = _load_cached_vectors(vault)
    if has_cache and cached:
        # Encode query only (not all documents)
        model = _get_model(_linker.EMBEDDING_MODEL)
        qvec = model.encode(
            [_linker.prepare_text_for_embedding("query", query)],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0].astype(np.float32)

        scores = []
        for p, data in cached.items():
            vec = data["vector"]
            sim = float(np.dot(qvec, vec))
            scores.append((p, sim))
        scores.sort(key=lambda x: -x[1])

        results = []
        for p, sim in scores[:top_k]:
            content = ""
            try:
                content = (vault / p).read_text(encoding="utf-8")[:300]
            except Exception:
                pass
            results.append({"path": p, "similarity": round(sim, 3), "snippet": content})
        return results

    # Slow path: compute vectors on-the-fly (no cache available)
    logging.warning("No vector cache found — computing embeddings on-the-fly (slow)")
    try:
        vectors, is_dense, _ = _linker.compute_similarity_vectors(notes, str(vault), batch_size=32)
    except Exception:
        return [{"error": "Could not compute vectors"}]
    if not vectors or not is_dense:
        return [{"error": "No vector embeddings available. Run obsidian_linker.py first to build the cache."}]

    model = _get_model(_linker.EMBEDDING_MODEL)
    qvec = model.encode(
        [_linker.prepare_text_for_embedding("query", query)],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0].astype(np.float32)

    scores = []
    for p, vec in vectors.items():
        sim = float(np.dot(qvec, vec))
        scores.append((p, sim))
    scores.sort(key=lambda x: -x[1])

    results = []
    for p, sim in scores[:top_k]:
        content = ""
        try:
            content = (vault / p).read_text(encoding="utf-8")[:300]
        except Exception:
            pass
        results.append({"path": p, "similarity": round(sim, 3), "snippet": content})
    return results


def find_related(rel_path: str, top_k: int = 5) -> list[dict]:
    """Find semantically related notes using pre-computed vector cache."""
    if not HAS_VECTORS or _linker is None:
        return [{"error": "Vector dependencies not installed"}]

    import numpy as np
    vault = vault_path()

    cached, has_cache = _load_cached_vectors(vault)
    if has_cache and cached:
        if rel_path not in cached:
            return [{"error": f"Note not found in cache: {rel_path}"}]

        qvec = cached[rel_path]["vector"]
        scores = []
        for p, data in cached.items():
            if p == rel_path:
                continue
            sim = float(np.dot(qvec, data["vector"]))
            scores.append((p, sim))
        scores.sort(key=lambda x: -x[1])
        return [{"path": p, "similarity": round(s, 3)} for p, s in scores[:top_k]]

    # Fallback: compute on-the-fly
    notes = _scan_vault_notes(vault)
    if rel_path not in notes:
        return [{"error": f"Note not found: {rel_path}"}]

    try:
        vectors, is_dense, _ = _linker.compute_similarity_vectors(notes, str(vault), batch_size=32)
    except Exception:
        return []
    if not vectors or not is_dense:
        return []

    qvec = vectors[rel_path]
    scores = []
    for p, vec in vectors.items():
        if p == rel_path:
            continue
        sim = float(np.dot(qvec, vec))
        scores.append((p, sim))
    scores.sort(key=lambda x: -x[1])
    return [{"path": p, "similarity": round(s, 3)} for p, s in scores[:top_k]]


def ask(query: str, top_k: int = 5) -> dict:
    """Full RAG: hybrid retrieve -> rerank -> LLM generate."""
    vault = vault_path()
    hs = _get_hybrid_search()

    docs = hs.hybrid_retrieve(query, top_k=top_k * 2)
    if not docs:
        return {"answer": "No relevant notes found.", "sources": []}

    try:
        rerank_chunks = _get_reranker()
        docs = rerank_chunks(query, docs, keep=top_k)
    except Exception:
        docs = docs[:top_k]

    context_parts = []
    sources = []
    for doc in docs:
        fp = doc.metadata.get("source", "unknown")
        snippet = doc.page_content[:600]
        context_parts.append(f"--- {fp} ---\n{snippet}")
        sources.append({"path": fp, "score": round(doc.metadata.get("rrf_score", 0), 3)})

    answer = _ask_llm(query, "\n\n".join(context_parts))
    return {"answer": answer, "sources": sources}


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "list_notes",
        "description": "List files in a vault directory",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Vault directory path (default: /)"}
        }}
    },
    {
        "name": "read_note",
        "description": "Read a note's full content",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Vault-relative path"}
        }, "required": ["path"]}
    },
    {
        "name": "write_note",
        "description": "Create a new note",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Vault-relative path"},
            "content": {"type": "string", "description": "Markdown content"},
            "overwrite": {"type": "boolean", "description": "Overwrite if exists (default false)"}
        }, "required": ["path", "content"]}
    },
    {
        "name": "append_note",
        "description": "Append content to the end of a note",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Vault-relative path"},
            "content": {"type": "string", "description": "Content to append"}
        }, "required": ["path", "content"]}
    },
    {
        "name": "patch_note",
        "description": "Surgically edit a specific heading, block, or frontmatter field",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Vault-relative path"},
            "target_type": {"type": "string", "enum": ["heading", "block", "frontmatter"], "description": "What to target"},
            "target": {"type": "string", "description": "Target name. For headings, '/' separates nested heading levels (e.g. 'Section/Subsection'); a heading whose text itself contains '/' cannot be addressed this way. Block refs and frontmatter keys are plain strings."},
            "operation": {"type": "string", "enum": ["append", "prepend", "replace"], "description": "What to do"},
            "content": {"type": "string", "description": "Content to apply"}
        }, "required": ["path", "target_type", "target", "operation", "content"]}
    },
    {
        "name": "search_notes",
        "description": "Full-text search across notes (keyword-based)",
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Search query"}
        }, "required": ["query"]}
    },
    {
        "name": "semantic_search",
        "description": "Intelligent semantic search — finds notes by meaning using vector embeddings",
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Natural language query"},
            "top_k": {"type": "integer", "description": "Number of results (default 5)"}
        }, "required": ["query"]}
    },
    {
        "name": "find_related",
        "description": "Find semantically related notes using vector similarity",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Vault-relative path"},
            "top_k": {"type": "integer", "description": "Number of results (default 5)"}
        }, "required": ["path"]}
    },
    {
        "name": "brain_query",
        "description": "Intelligent knowledge retrieval: semantically searches + reads top results + returns combined context",
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What you want to know"},
            "top_k": {"type": "integer", "description": "Notes to retrieve (default 3)"}
        }, "required": ["query"]}
    },
    {
        "name": "get_tags",
        "description": "List all tags with usage counts",
        "inputSchema": {"type": "object", "properties": {}}
    },
    {
        "name": "get_commands",
        "description": "List available Obsidian commands",
        "inputSchema": {"type": "object", "properties": {}}
    },
    {
        "name": "execute_command",
        "description": "Execute an Obsidian command by ID",
        "inputSchema": {"type": "object", "properties": {
            "command_id": {"type": "string", "description": "Command ID (use get_commands to list them)"}
        }, "required": ["command_id"]}
    },
    {
        "name": "open_file",
        "description": "Open a file in the Obsidian UI",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Vault-relative path"}
        }, "required": ["path"]}
    },
    {
        "name": "get_active_note",
        "description": "Get the path and content of the note currently open in Obsidian",
        "inputSchema": {"type": "object", "properties": {}}
    },
    {
        "name": "delete_note",
        "description": "Delete a note from the vault",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Vault-relative path"}
        }, "required": ["path"]}
    },
    {
        "name": "move_note",
        "description": "Move or rename a note",
        "inputSchema": {"type": "object", "properties": {
            "from": {"type": "string", "description": "Current vault-relative path"},
            "to": {"type": "string", "description": "New vault-relative path"}
        }, "required": ["from", "to"]}
    },
    {
        "name": "get_document_map",
        "description": "List headings, block references, and frontmatter fields in a note",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Vault-relative path"}
        }, "required": ["path"]}
    },
    {
        "name": "get_periodic_note",
        "description": "Get today's periodic note (daily, weekly, monthly, quarterly, yearly)",
        "inputSchema": {"type": "object", "properties": {
            "period": {"type": "string", "enum": ["daily", "weekly", "monthly", "quarterly", "yearly"], "description": "Note period"},
            "content": {"type": "boolean", "description": "Return content (default false)"}
        }, "required": ["period"]}
    },
    {
        "name": "run_auto_linker",
        "description": "Run obsidian_linker.py to auto-connect notes: wrap plain-text mentions in [[wikilinks]] and add Related Notes sections based on semantic similarity",
        "inputSchema": {"type": "object", "properties": {
            "mode": {"type": "string", "enum": ["mentions", "similarity", "both"], "description": "What to link (default: both)"},
            "dry_run": {"type": "boolean", "description": "Preview without writing (default: false)"},
            "folder": {"type": "string", "description": "Limit to a specific subfolder"},
            "threshold": {"type": "number", "description": "Similarity threshold 0-1 (default: 0.35)"}
        }}
    },
    {
        "name": "ask",
        "description": "Ask a question about your notes — retrieves relevant content and generates an answer using AI",
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Your question"},
            "top_k": {"type": "integer", "description": "Number of notes to retrieve (default 5)"}
        }, "required": ["query"]}
    },
]


def call_tool(name: str, args: dict) -> list:
    try:
        if name == "list_notes":
            p = args.get("path", "/")
            r = api_call("GET", f"/vault/{p.lstrip('/')}")
            return [{"type": "text", "text": json.dumps(r, indent=2)}]

        if name == "read_note":
            r = api_call("GET", f"/vault/{args['path']}")
            return [{"type": "text", "text": r.get("content", json.dumps(r, indent=2))}]

        if name == "write_note":
            method = "PUT" if args.get("overwrite") else "POST"
            r = api_call(method, f"/vault/{args['path']}", args.get("content", ""), raw_body=True)
            return [{"type": "text", "text": json.dumps(r, indent=2)}]

        if name == "append_note":
            r = api_call("POST", f"/vault/{args['path']}", args["content"], raw_body=True)
            return [{"type": "text", "text": json.dumps(r, indent=2)}]

        if name == "patch_note":
            # Modern markdown-patch 2.0 format: the whole instruction is a JSON
            # body. Heading targets are arrays of heading texts (top level down);
            # block ids and frontmatter keys are plain strings. Frontmatter
            # payloads ride in `value` (a JSON string), not `content`.
            target = args["target"]
            if args["target_type"] == "heading":
                target = target.split("/") if "/" in target else [target]
            instruction = {
                "targetType": args["target_type"],
                "target": target,
                "operation": args["operation"],
            }
            if args["target_type"] == "frontmatter":
                instruction["value"] = args["content"]
            else:
                instruction["content"] = args["content"]
            r = api_call("PATCH", f"/vault/{args['path']}", instruction)
            return [{"type": "text", "text": json.dumps(r, indent=2)}]

        if name == "search_notes":
            r = api_call("POST", f"/search/simple/?query={urllib.parse.quote(args['query'])}")
            return [{"type": "text", "text": json.dumps(r, indent=2)}]

        if name == "semantic_search":
            results = semantic_search(args["query"], args.get("top_k", 5))
            return [{"type": "text", "text": json.dumps(results, indent=2)}]

        if name == "find_related":
            results = find_related(args["path"], args.get("top_k", 5))
            return [{"type": "text", "text": json.dumps(results, indent=2)}]

        if name == "ask":
            result = ask(args["query"], args.get("top_k", 5))
            answer_text = f"## Answer\n\n{result['answer']}\n\n## Sources\n"
            for s in result.get("sources", []):
                answer_text += f"- {s['path']} (score: {s['score']:.3f})\n"
            if not result.get("sources"):
                answer_text = result["answer"]
            return [{"type": "text", "text": answer_text}]

        if name == "brain_query":
            vpath = vault_path()
            results = semantic_search(args["query"], args.get("top_k", 3))
            combined = []
            for r in results:
                if "error" in r:
                    return [{"type": "text", "text": json.dumps(results, indent=2)}]
                fp = vpath / r["path"]
                content = fp.read_text(encoding="utf-8") if fp.exists() else ""
                combined.append({
                    "path": r["path"],
                    "similarity": r["similarity"],
                    "content": content,
                })
            return [{"type": "text", "text": json.dumps(combined, indent=2)}]

        if name == "get_tags":
            r = api_call("GET", "/tags/")
            return [{"type": "text", "text": json.dumps(r, indent=2)}]

        if name == "get_commands":
            r = api_call("GET", "/commands/")
            return [{"type": "text", "text": json.dumps(r, indent=2)}]

        if name == "execute_command":
            r = api_call("POST", f"/commands/{args['command_id']}/")
            return [{"type": "text", "text": json.dumps(r, indent=2)}]

        if name == "open_file":
            r = api_call("POST", f"/open/{args['path']}")
            return [{"type": "text", "text": json.dumps(r, indent=2)}]

        if name == "get_active_note":
            r = api_call("GET", "/active/")
            if isinstance(r, dict) and "content" in r:
                text = f"--- {r.get('path', 'unknown')} ---\n{r['content']}"
            else:
                text = json.dumps(r, indent=2)
            return [{"type": "text", "text": text}]

        if name == "delete_note":
            r = api_call("DELETE", f"/vault/{args['path']}")
            return [{"type": "text", "text": json.dumps(r, indent=2)}]

        if name == "move_note":
            # The REST API has no dedicated file-move endpoint (that's MCP-only),
            # so move = read content -> write to destination -> delete source,
            # using only documented endpoints.
            content = api_call("GET", f"/vault/{args['from']}")
            if "error" in content:
                return [{"type": "text", "text": json.dumps(content, indent=2)}]
            if "content" not in content:
                return [{"type": "text", "text": f"Cannot move: not a note file. Got: {json.dumps(content, indent=2)}"}]
            text = content["content"]
            written = api_call("PUT", f"/vault/{args['to']}", text, raw_body=True)
            if "error" in written:
                return [{"type": "text", "text": json.dumps(written, indent=2)}]
            deleted = api_call("DELETE", f"/vault/{args['from']}")
            result = {"moved": args["from"], "to": args["to"], "delete": deleted}
            return [{"type": "text", "text": json.dumps(result, indent=2)}]

        if name == "get_document_map":
            r = api_call("GET", f"/vault/{args['path']}")
            if isinstance(r, dict) and "content" in r:
                import re
                lines = r["content"].splitlines()
                headings = [l.strip() for l in lines if l.strip().startswith("#")]
                frontmatter = {}
                if lines and lines[0].strip() == "---":
                    for l in lines[1:]:
                        if l.strip() == "---":
                            break
                        if ":" in l:
                            k, v = l.split(":", 1)
                            frontmatter[k.strip()] = v.strip()
                result = {"headings": headings, "frontmatter_keys": list(frontmatter.keys())}
            else:
                result = r
            return [{"type": "text", "text": json.dumps(result, indent=2)}]

        if name == "get_periodic_note":
            r = api_call("GET", f"/periodic/{args['period']}/?content={'true' if args.get('content') else 'false'}")
            txt = r.get("content", json.dumps(r, indent=2)) if args.get("content") else json.dumps(r, indent=2)
            return [{"type": "text", "text": txt}]

        if name == "run_auto_linker":
            vpath = vault_path()
            cmd = [sys.executable, str(Path(__file__).parent / "obsidian_linker.py"), "--vault", str(vpath)]
            cmd += ["--cross-folder"]
            if args.get("mode"):
                cmd += ["--mode", args["mode"]]
            if args.get("dry_run"):
                cmd += ["--dry-run"]
            if args.get("folder"):
                cmd += ["--folder", args["folder"]]
            if args.get("threshold"):
                cmd += ["--similarity-threshold", str(args["threshold"])]
            import subprocess
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            output = result.stdout + result.stderr
            return [{"type": "text", "text": output}]

        return [{"type": "text", "text": f"Unknown tool: {name}"}]
    except Exception as e:
        return [{"type": "text", "text": f"Error: {e}"}]


# ---------------------------------------------------------------------------
# JSON-RPC handler
# ---------------------------------------------------------------------------

def handle(req: dict) -> dict:
    rid = req.get("id")
    method = req.get("method", "")
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
            "serverInfo": {"name": "obsidian-brain", "version": "2.1.0"}}}
    if method in ("notifications/initialized",):
        return {"jsonrpc": "2.0", "id": rid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = req.get("params", {})
        result = call_tool(params.get("name", ""), params.get("arguments", {}))
        return {"jsonrpc": "2.0", "id": rid, "result": {"content": result}}
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Unknown: {method}"}}


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,  # Log to stderr so stdout stays clean for JSON-RPC
    )
    buf = ""
    MAX_BUF = 10 * 1024 * 1024  # 10 MB safety cap
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        buf += line
        # Safety: prevent unbounded buffer growth from garbled input
        if len(buf) > MAX_BUF:
            logging.error("Input buffer exceeded %d bytes — resetting", MAX_BUF)
            buf = ""
            continue
        try:
            req = json.loads(buf)
            buf = ""
        except json.JSONDecodeError:
            continue
        try:
            resp = handle(req)
            # Notifications (no "id") don't require a response per JSON-RPC spec
            if req.get("id") is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            logging.error("Unhandled error processing request: %s", exc)
            rid = req.get("id")
            if rid is not None:
                err_resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": str(exc)}}
                sys.stdout.write(json.dumps(err_resp) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    main()

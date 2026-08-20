"""
AST-based chunker for Python source files.
Each chunk is a function or class definition with optional parent metadata.
"""

import ast
from pathlib import Path
from typing import List, Tuple, Optional

from models import Document


def _node_range(node: ast.AST) -> Tuple[int, int]:
    return (node.lineno, getattr(node, "end_lineno", node.lineno))


def _collect_chunks(tree: ast.Module, source: str) -> List[Tuple[str, Optional[str]]]:
    lines = source.splitlines()
    chunks: List[Tuple[str, Optional[str]]] = []
    stack: List[Tuple[ast.AST, Optional[str]]] = [(tree, None)]
    while stack:
        node, parent = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start, end = _node_range(child)
                chunk = "\n".join(lines[start - 1 : end])
                chunks.append((chunk, parent))
                stack.append((child, child.name))
            else:
                stack.append((child, parent))
    return chunks


def ast_chunk_and_meta(source: str, source_path: str) -> List[Document]:
    """Parse Python source and extract function/class chunks with metadata."""
    tree = ast.parse(source)
    raw = _collect_chunks(tree, source)
    docs: List[Document] = []
    for idx, (chunk, parent) in enumerate(raw):
        meta = {"source": Path(source_path).as_posix(), "chunk_id": f"{Path(source_path).name}#c{idx}"}
        if parent:
            meta["parent"] = parent
        docs.append(Document(page_content=chunk, metadata=meta))
    return docs

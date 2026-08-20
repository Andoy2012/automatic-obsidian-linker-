"""
Shared data models for the Obsidian Linker project.
"""

from dataclasses import dataclass


@dataclass(repr=False)
class Document:
    """Lightweight document container for search results and chunking."""

    page_content: str
    metadata: dict

    def __repr__(self):
        return f"Document(page_content={self.page_content[:50]!r}..., metadata={self.metadata})"

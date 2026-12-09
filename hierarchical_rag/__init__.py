"""Public API for hierarchical retrieval."""

from .src.index import ingest, retrieve

__all__ = ["ingest", "retrieve"]

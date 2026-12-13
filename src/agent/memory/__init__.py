"""Memory package for wikiAgent.

Provides a lightweight, offline-first SQLite-backed memo store with
semantic similarity lookup using sentence-transformers.
"""

from .sqlite_store import MemoStore

__all__ = ["MemoStore"]

"""Shared, lazily created objects for the API and the MCP server: database, store and toolkit.

The store is the SQLite cache in front of live SEC data, or in front of saved filings when
AGENT_FIXTURES_DIR is set. Your existing Q&A (`routes.filings.rag`) gets the persistent embedding
store, so each filing is embedded once instead of on every question.
"""

import os
from pathlib import Path
from typing import Optional

from agent.store import FixtureFilingStore, SECFilingStore, SQLiteFilingStore
from agent.toolkit import FilingToolkit
from db import Database
from db.database import EmbeddingStore

_database: Optional[Database] = None
_toolkit: Optional[FilingToolkit] = None


def get_database() -> Database:
    global _database
    if _database is None:
        _database = Database()
    return _database


def get_toolkit() -> FilingToolkit:
    global _toolkit
    if _toolkit is None:
        from routes import filings

        fixtures = os.getenv("AGENT_FIXTURES_DIR")
        inner = FixtureFilingStore(Path(fixtures)) if fixtures else SECFilingStore()
        filings.rag.embedding_store = EmbeddingStore(get_database())
        _toolkit = FilingToolkit(SQLiteFilingStore(inner, get_database()), filings.rag)
    return _toolkit


def reset() -> None:
    """Forget the shared objects (tests, and after changing environment variables)."""
    global _database, _toolkit
    _database = _toolkit = None

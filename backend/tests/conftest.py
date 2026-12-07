import os
import tempfile
from pathlib import Path

import pytest

# Never touch the real database in ~/.sec-dashboard during tests.
os.environ["SEC_DASHBOARD_DB"] = str(Path(tempfile.mkdtemp(prefix="sec-test-")) / "default.db")

from agent.store import FixtureFilingStore
from agent.toolkit import FilingToolkit
from rag import FilingRAG

FIXTURES = Path(__file__).parent / "fixtures" / "data"

# Accession numbers of the synthetic filings (see tests/fixtures/make_fixtures.py).
ACME = {2023: "0009990001-24-000010", 2024: "0009990001-25-000010", 2025: "0009990001-26-000010"}
GLBX = {2023: "0009990002-23-000020", 2024: "0009990002-24-000020", 2025: "0009990002-25-000020"}


class OfflineSEC:
    """Stands in for SECClient so retrieval never calls Ollama; dense search falls back to term overlap."""

    async def embed_ollama(self, text: str, model: str = "") -> list[float]:
        raise ConnectionError("Ollama is not used in tests")

    async def embed_batch(self, texts: list[str], model: str = "") -> list[list[float]]:
        raise ConnectionError("Ollama is not used in tests")

    async def ask_ollama(self, prompt: str, model: str = "") -> dict:
        raise ConnectionError("Ollama is not used in tests")


@pytest.fixture
def store() -> FixtureFilingStore:
    return FixtureFilingStore(FIXTURES)


@pytest.fixture
def rag() -> FilingRAG:
    return FilingRAG(OfflineSEC())


@pytest.fixture
def toolkit(store, rag) -> FilingToolkit:
    return FilingToolkit(store, rag)


class CountingStore(FixtureFilingStore):
    """Fixture store that counts calls, to prove the database answers repeat requests."""

    def __init__(self, root):
        super().__init__(root)
        self.calls = []

    async def available_years(self, company):
        self.calls.append(("years", company))
        return await super().available_years(company)

    async def get_filing(self, company, fiscal_year=None):
        self.calls.append(("filing", company, fiscal_year))
        return await super().get_filing(company, fiscal_year)

    async def get_company_facts(self, company):
        self.calls.append(("facts", company))
        return await super().get_company_facts(company)


@pytest.fixture
def database(tmp_path):
    from db import Database

    return Database(tmp_path / "test.db")


@pytest.fixture
def sql_store(database):
    from agent.store import SQLiteFilingStore

    return SQLiteFilingStore(CountingStore(FIXTURES), database)


@pytest.fixture
def sql_toolkit(sql_store, rag) -> FilingToolkit:
    return FilingToolkit(sql_store, rag)

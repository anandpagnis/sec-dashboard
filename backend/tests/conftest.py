from pathlib import Path

import pytest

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

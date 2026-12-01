import pytest

from agent.retriever import FilingRetriever, normalize_section

from .conftest import ACME


async def test_retriever_wraps_existing_hybrid_search(store, rag):
    filing = await store.get_filing("ACME", 2025)
    docs = await FilingRetriever(rag=rag, filing=filing, k=3).ainvoke("What risk factors mention tariffs?")
    assert 0 < len(docs) <= 3
    meta = docs[0].metadata
    assert meta["accession"] == ACME[2025] and meta["year"] == 2025 and meta["company"] == "ACME"
    assert meta["locator"] and meta["section"]
    assert [d.metadata["rank"] for d in docs] == list(range(1, len(docs) + 1))


async def test_retriever_section_filter(store, rag):
    filing = await store.get_filing("ACME", 2025)
    docs = await FilingRetriever(rag=rag, filing=filing, section="risk factors").ainvoke("competition")
    assert docs and all(d.metadata["section_key"] == "risk_factors" for d in docs)


def test_sync_invoke_works_outside_an_event_loop(store, rag):
    import asyncio

    filing = asyncio.run(store.get_filing("ACME", 2025))
    docs = FilingRetriever(rag=rag, filing=filing, k=2).invoke("net sales")
    assert len(docs) == 2


def test_normalize_section():
    assert normalize_section("MD&A") == "mda"
    assert normalize_section(None) is None
    with pytest.raises(ValueError):
        normalize_section("exhibits")

"""LangChain adapter around the existing hybrid retrieval in ``rag.FilingRAG``.

Nothing about ranking changes: chunking, BM25, dense embeddings, reciprocal rank fusion,
reranking and small-to-big expansion all run exactly as they do for ``/api/ask``.
The adapter only turns chunks into LangChain ``Document`` objects with source metadata.

The existing retrieval is per filing, so a retriever is bound to one filing.
"""

import asyncio
from typing import Optional

from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from models import FilingDetail
from rag import FilingRAG

from .store import fiscal_year_of

SECTION_KEYS = {
    "business": "business",
    "risk_factors": "risk_factors",
    "risk factors": "risk_factors",
    "risks": "risk_factors",
    "mda": "mda",
    "md&a": "mda",
    "management's discussion and analysis": "mda",
    "quantitative": "quantitative",
    "market risk": "quantitative",
    "financials": "financials",
    "financial statements": "financials",
    "financial_tables": "financial_tables",
    "tables": "financial_tables",
}


def normalize_section(section: Optional[str]) -> Optional[str]:
    if not section:
        return None
    key = SECTION_KEYS.get(section.strip().lower().replace("’", "'"))
    if key is None:
        allowed = sorted(set(SECTION_KEYS.values()))
        raise ValueError(f"Unknown section '{section}'. Use one of: {', '.join(allowed)}.")
    return key


class FilingRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    rag: FilingRAG
    filing: FilingDetail
    k: int = 5
    section: Optional[str] = None

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        chunks = self.rag.ingest(self.filing)
        section_key = normalize_section(self.section)
        if section_key:
            chunks = [c for c in chunks if c.section_key == section_key]
        if not chunks:
            return []
        query_class = self.rag.classify(query)
        selected, _trace = await self.rag.retrieve(query, self.filing, chunks, query_class)
        year = fiscal_year_of(self.filing)
        return [
            Document(
                page_content=chunk.text,
                metadata={
                    "rank": rank,
                    "accession": self.filing.accession_number,
                    "company": self.filing.ticker or self.filing.company_name,
                    "company_name": self.filing.company_name,
                    "year": year,
                    "section": chunk.section,
                    "section_key": chunk.section_key,
                    "subsection": chunk.subsection,
                    "chunk_type": chunk.chunk_type,
                    "locator": chunk.citation_id,
                    "line_start": chunk.line_start,
                    "line_end": chunk.line_end,
                },
            )
            for rank, chunk in enumerate(selected[: self.k], start=1)
        ]

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # The async path does not use the run manager, so none is passed.
            return asyncio.run(self._aget_relevant_documents(query, run_manager=None))  # type: ignore[arg-type]
        raise RuntimeError("FilingRetriever.invoke cannot run inside an event loop; use ainvoke instead.")

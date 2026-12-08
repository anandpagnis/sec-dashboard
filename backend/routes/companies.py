"""Company data as web API resources, served from the SQLite cache in front of SEC data.

GET /api/companies/{ticker}/metrics?metric=revenue&years=2023,2024,2025[&denominator=revenue]
GET /api/companies/{ticker}/risk-changes[?from_year=2023&to_year=2025]
GET /api/companies/{ticker}/section-change?section=mda[&from_year=&to_year=]
GET /api/companies/{ticker}/facts[?tag=Revenues&limit=50&offset=0]      (paginated)
GET /api/companies/{ticker}/brief[?fiscal_year=2025&sections=core,changes,activity&summary=true]
GET /api/companies/{ticker}/brief.md

Errors share one format (see app.py): {"detail": "...", "error": {"code", "message", "request_id"}}.
"""

from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import PlainTextResponse

import deps
from agent.brief import CompanyBrief, brief_to_markdown, build_brief
from agent.nlp import section_change
from agent.toolkit import FilingToolkit, ToolInputError

router = APIRouter(prefix="/companies", tags=["companies"])
SECTIONS = ("business", "risk_factors", "mda", "quantitative", "financials")


def toolkit() -> FilingToolkit:
    return deps.get_toolkit()


def _years(raw: Optional[str]) -> list[int]:
    if not raw:
        return []
    try:
        years = sorted({int(y) for y in raw.split(",") if y.strip()})
    except ValueError as exc:
        raise ToolInputError("years must be a comma-separated list such as 2023,2024,2025") from exc
    if len(years) > 10:
        raise ToolInputError("Ask for at most 10 years at a time.")
    return years


async def _default_years(kit: FilingToolkit, ticker: str, from_year: Optional[int], to_year: Optional[int]) -> tuple[int, int]:
    available = await kit.store.available_years(ticker)
    if not available:
        raise ToolInputError(f"No 10-K filings found for {ticker}.")
    to_year = to_year or available[-1]
    from_year = from_year or next((y for y in available if y >= to_year - 2), available[0])
    return from_year, to_year


@router.get("/{ticker}/metrics")
async def metrics(ticker: str, metric: str = Query(..., min_length=1), years: Optional[str] = None,
                  denominator: Optional[str] = None, kit: FilingToolkit = Depends(toolkit)):
    """A reported metric, or metric divided by denominator, per fiscal year with changes."""
    chosen = _years(years)
    if len(chosen) < 2:
        available = await kit.store.available_years(ticker)
        chosen = sorted(set(chosen) | set(available[-3:]))
    out = await kit.compare_periods(ticker, metric, chosen, denominator)
    return out.result.model_dump(mode="json", exclude_none=True)


@router.get("/{ticker}/risk-changes")
async def risk_changes(ticker: str, from_year: Optional[int] = None, to_year: Optional[int] = None,
                       kit: FilingToolkit = Depends(toolkit)):
    start, end = await _default_years(kit, ticker, from_year, to_year)
    return (await kit.compare_risk_factors(ticker, start, end)).result.model_dump(mode="json")


@router.get("/{ticker}/section-change")
async def section_change_endpoint(ticker: str, section: str = Query("risk_factors"), from_year: Optional[int] = None,
                                  to_year: Optional[int] = None, kit: FilingToolkit = Depends(toolkit)):
    if section not in SECTIONS:
        raise ToolInputError(f"section must be one of {', '.join(SECTIONS)}")
    start, end = await _default_years(kit, ticker, from_year, to_year if to_year else None)
    if from_year is None:
        available = await kit.store.available_years(ticker)
        earlier = [y for y in available if y < end]
        start = earlier[-1] if earlier else start
    old, new = await kit.store.get_filing(ticker, start), await kit.store.get_filing(ticker, end)
    return {"company": ticker.upper(), "section": section, "from_year": start, "to_year": end,
            **section_change(getattr(old, section), getattr(new, section))}


@router.get("/{ticker}/facts")
async def facts(ticker: str, tag: Optional[str] = None, limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
                kit: FilingToolkit = Depends(toolkit)):
    """Stored XBRL values, newest first, one page at a time."""
    cik = await kit.store.ensure_facts(ticker)
    items, total = kit.store.db.facts_page(cik, tag, limit, offset)
    return {"company": ticker.upper(), "items": items, "total": total, "limit": limit, "offset": offset,
            "next_offset": offset + limit if offset + limit < total else None}


def _sections(raw: Optional[str]) -> tuple[str, ...]:
    from agent.brief import SECTIONS

    chosen = tuple(s.strip() for s in (raw or ",".join(SECTIONS)).split(",") if s.strip())
    unknown = [s for s in chosen if s not in SECTIONS]
    if unknown:
        raise ToolInputError(f"Unknown brief section(s): {', '.join(unknown)}. Use {', '.join(SECTIONS)}.")
    return chosen


async def _brief(ticker: str, summary: bool, kit: FilingToolkit, fiscal_year: Optional[int] = None,
                 sections: Optional[str] = None) -> CompanyBrief:
    from routes import filings

    model = None
    if summary:
        from agent.llm import chat_model_from_env

        model = chat_model_from_env()

    async def fetch(url: str) -> str:
        return (await filings.sec._get(url)).text

    return await build_brief(kit, ticker, model=model, fetch=fetch, frames_client=filings.sec,
                             fiscal_year=fiscal_year, sections=_sections(sections))


@router.get("/{ticker}/brief", response_model=CompanyBrief)
async def brief(ticker: str, summary: bool = False, fiscal_year: Optional[int] = None, sections: Optional[str] = None,
                kit: FilingToolkit = Depends(toolkit)):
    """A one-page snapshot of the 10-K for `fiscal_year` (default: latest). Ask for `sections=core` first for
    the fast figures, then `sections=changes,activity`. `summary=true` adds a checked model summary."""
    return await _brief(ticker, summary, kit, fiscal_year, sections)


@router.get("/{ticker}/brief.md", response_class=PlainTextResponse)
async def brief_markdown(ticker: str, summary: bool = False, fiscal_year: Optional[int] = None,
                         kit: FilingToolkit = Depends(toolkit)):
    content = brief_to_markdown(await _brief(ticker, summary, kit, fiscal_year))
    return PlainTextResponse(content, media_type="text/markdown",
                             headers={"Content-Disposition": f'attachment; filename="{ticker.upper()}-brief.md"'})

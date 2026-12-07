"""Load filings by company and fiscal year.

The existing retrieval works on one parsed filing at a time, and the API receives the
whole filing from the browser. The agent instead needs to open several filings
(several years, several companies) on its own, so it goes through a store.

Fiscal year rule used everywhere in the agent: the calendar year in which the
reporting period ends (``report_date`` for filings, ``end`` for XBRL values).
"""

import asyncio
import difflib
import json
from pathlib import Path
from typing import Optional, Protocol

from models import FilingDetail

from .algorithms import LRUCache


class FilingNotFound(LookupError):
    pass


def fiscal_year_of(filing: FilingDetail) -> Optional[int]:
    if filing.report_date and len(filing.report_date) >= 4 and filing.report_date[:4].isdigit():
        return int(filing.report_date[:4])
    return None


class FilingStore(Protocol):
    async def available_years(self, company: str) -> list[int]: ...

    async def get_filing(self, company: str, fiscal_year: Optional[int] = None) -> FilingDetail: ...

    async def get_company_facts(self, company: str) -> dict: ...

    async def company_info(self, company: str) -> dict: ...

    async def submissions(self, company: str) -> dict: ...


class FixtureFilingStore:
    """Reads saved filings from disk: ``<root>/<TICKER>/<fiscal_year>.json`` holds a
    ``FilingDetail`` and ``<root>/<TICKER>/companyfacts.json`` holds the SEC companyfacts payload."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self._filings: dict[tuple[str, int], FilingDetail] = {}
        self._facts: dict[str, dict] = {}

    def _company_dir(self, company: str) -> Path:
        path = self.root / company.upper().strip()
        if not path.is_dir():
            known = sorted(p.name for p in self.root.iterdir() if p.is_dir())
            raise FilingNotFound(f"No filings for company '{company}'. Known companies: {', '.join(known)}.")
        return path

    async def available_years(self, company: str) -> list[int]:
        return sorted(int(p.stem) for p in self._company_dir(company).glob("*.json") if p.stem.isdigit())

    async def get_filing(self, company: str, fiscal_year: Optional[int] = None) -> FilingDetail:
        years = await self.available_years(company)
        if not years:
            raise FilingNotFound(f"No 10-K filings saved for '{company}'.")
        year = fiscal_year if fiscal_year is not None else years[-1]
        if year not in years:
            raise FilingNotFound(f"No 10-K for '{company}' fiscal year {year}. Available years: {years}.")
        key = (company.upper().strip(), year)
        if key not in self._filings:
            path = self._company_dir(company) / f"{year}.json"
            self._filings[key] = FilingDetail.model_validate_json(path.read_text())
        return self._filings[key]

    async def get_company_facts(self, company: str) -> dict:
        key = company.upper().strip()
        if key not in self._facts:
            path = self._company_dir(company) / "companyfacts.json"
            if not path.exists():
                raise FilingNotFound(f"No XBRL company facts saved for '{company}'.")
            self._facts[key] = json.loads(path.read_text())
        return self._facts[key]

    async def suggest(self, text: str) -> list[str]:
        known = sorted(p.name for p in self.root.iterdir() if p.is_dir())
        names = {}
        for ticker in known:
            subs = self.root / ticker / "submissions.json"
            names[ticker] = json.loads(subs.read_text()).get("name", "") if subs.exists() else ""
        by_name = [t for t, n in names.items() if text.lower() in n.lower()]
        return list(dict.fromkeys(by_name + difflib.get_close_matches(text.upper(), known, n=3, cutoff=0.4)))[:3]

    async def submissions(self, company: str) -> dict:
        path = self._company_dir(company) / "submissions.json"
        return json.loads(path.read_text()) if path.exists() else {"filings": {"recent": {}}}

    async def company_info(self, company: str) -> dict:
        subs = await self.submissions(company)
        filing = await self.get_filing(company)
        return {"cik": filing.cik, "ticker": company.upper(), "name": subs.get("name") or filing.company_name,
                "sic_description": subs.get("sicDescription"), "fiscal_year_end": subs.get("fiscalYearEnd"),
                "exchanges": subs.get("exchanges", [])}


class SECFilingStore:
    """Live store: reuses the existing route functions so filings are fetched and parsed
    exactly as the dashboard does it. Parsed filings are kept in a bounded least-recently-used cache
    (a 10-K can be several megabytes of text); wrap in SQLiteFilingStore to keep them on disk."""

    def __init__(self, max_filings_in_memory: int = 12):
        self._records: dict[str, list] = {}
        self._cik: dict[str, str] = {}
        self._info: dict[str, dict] = {}
        self._filings: LRUCache[str, FilingDetail] = LRUCache(max_filings_in_memory)
        self._facts: LRUCache[str, dict] = LRUCache(4)

    async def _company(self, company: str):
        from routes import filings as routes

        key = company.upper().strip()
        if key not in self._records:
            try:
                info = await routes.search_company(key)
            except Exception as exc:  # HTTPException for unknown tickers
                raise FilingNotFound(f"Could not find company '{company}': {getattr(exc, 'detail', exc)}") from exc
            self._cik[key] = info.cik
            self._records[key] = info.filings_10k
            self._info[key] = {"cik": info.cik, "ticker": key, "name": info.name, "sic_description": info.sic_description,
                               "fiscal_year_end": info.fiscal_year_end, "exchanges": info.exchanges}
        return key, self._cik[key], self._records[key]

    async def company_info(self, company: str) -> dict:
        key, _, _ = await self._company(company)
        return self._info[key]

    async def suggest(self, text: str) -> list[str]:
        from routes import filings as routes

        mapping = await routes._load_ticker_map()
        by_name = [t for t, info in mapping.items() if text.lower() in info.get("title", "").lower()][:3]
        return list(dict.fromkeys(by_name + difflib.get_close_matches(text.upper(), list(mapping), n=3, cutoff=0.6)))[:3]

    async def submissions(self, company: str) -> dict:
        from routes import filings as routes

        _, cik, _ = await self._company(company)
        return await routes.sec.get_company_submissions(cik)

    async def available_years(self, company: str) -> list[int]:
        _, _, records = await self._company(company)
        years = {int(r.report_date[:4]) for r in records if r.report_date and r.report_date[:4].isdigit()}
        return sorted(years)

    async def get_filing(self, company: str, fiscal_year: Optional[int] = None) -> FilingDetail:
        from routes import filings as routes

        key, cik, records = await self._company(company)
        years = await self.available_years(company)
        if not years:
            raise FilingNotFound(f"No 10-K filings found for '{company}'.")
        year = fiscal_year if fiscal_year is not None else years[-1]
        matches = [r for r in records if r.report_date and r.report_date.startswith(str(year))]
        if not matches:
            raise FilingNotFound(f"No 10-K for '{company}' fiscal year {year}. Available years: {years}.")
        # Prefer the original 10-K over an amendment, then the latest filed.
        record = sorted(matches, key=lambda r: (r.form == "10-K", r.filing_date or ""), reverse=True)[0]
        filing = self._filings.get(record.accession_number)
        if filing is None:
            filing = await routes.get_filing_detail(cik, record.accession_number, ticker=key)
            self._filings.put(record.accession_number, filing)
        return filing

    async def get_company_facts(self, company: str) -> dict:
        from routes import filings as routes

        key, cik, _ = await self._company(company)
        facts = self._facts.get(key)
        if facts is None:
            facts = await routes.sec.get_company_facts(cik)
            self._facts.put(key, facts)
        return facts


class SQLiteFilingStore:
    """Keeps filings, fiscal-year lists and XBRL facts in the SQLite database, and asks the wrapped
    store only for what is missing or older than `max_age_hours`. A second look at the same company
    makes no SEC requests; tools query the facts with SQL (see FilingToolkit)."""

    def __init__(self, inner: FilingStore, db, max_age_hours: float = 24):
        self.inner, self.db, self.max_age_hours = inner, db, max_age_hours
        self.hits = self.misses = 0

    def _count(self, hit: bool) -> None:
        if hit:
            self.hits += 1
        else:
            self.misses += 1

    async def available_years(self, company: str) -> list[int]:
        cached = self.db.cached_years(company, self.max_age_hours)
        self._count(cached is not None)
        if cached is not None:
            return cached
        years = await self.inner.available_years(company)
        info = await self.inner.company_info(company)
        self.db.save_years(str(int(info["cik"])), company, years)
        return years

    async def get_filing(self, company: str, fiscal_year: Optional[int] = None) -> FilingDetail:
        year = fiscal_year if fiscal_year is not None else (await self.available_years(company) or [None])[-1]
        cached = self.db.load_filing(company, year) if year is not None else None
        self._count(cached is not None)
        if cached is not None:
            return cached
        filing = await self.inner.get_filing(company, year)
        self.db.save_filing(filing, fiscal_year_of(filing))
        return filing

    async def ensure_facts(self, company: str) -> str:
        """Import the company's XBRL facts if missing or stale; returns its CIK."""
        row = self.db.company(company)
        if row is not None and self.db.facts_fresh(row["cik"], self.max_age_hours):
            self._count(True)
            return row["cik"]
        self._count(False)
        facts = await self.inner.get_company_facts(company)
        cik = str(int(facts.get("cik")))
        await asyncio.to_thread(self.db.load_facts, cik, company.upper(), facts)
        return cik

    async def get_company_facts(self, company: str) -> dict:
        return await self.inner.get_company_facts(company)

    async def company_info(self, company: str) -> dict:
        info = await self.inner.company_info(company)
        self.db.upsert_company(str(int(info["cik"])), company, name=info.get("name"),
                               sic_description=info.get("sic_description"), fiscal_year_end=info.get("fiscal_year_end"))
        return info

    async def submissions(self, company: str) -> dict:
        return await self.inner.submissions(company)

    async def suggest(self, text: str) -> list[str]:
        return await self.inner.suggest(text)

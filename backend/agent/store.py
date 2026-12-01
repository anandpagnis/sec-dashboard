"""Load filings by company and fiscal year.

The existing retrieval works on one parsed filing at a time, and the API receives the
whole filing from the browser. The agent instead needs to open several filings
(several years, several companies) on its own, so it goes through a store.

Fiscal year rule used everywhere in the agent: the calendar year in which the
reporting period ends (``report_date`` for filings, ``end`` for XBRL values).
"""

import json
from pathlib import Path
from typing import Optional, Protocol

from models import FilingDetail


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


class SECFilingStore:
    """Live store: reuses the existing route functions so filings are fetched and parsed
    exactly as the dashboard does it. Results are cached in memory."""

    def __init__(self):
        self._records: dict[str, list] = {}
        self._cik: dict[str, str] = {}
        self._filings: dict[str, FilingDetail] = {}
        self._facts: dict[str, dict] = {}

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
        return key, self._cik[key], self._records[key]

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
        if record.accession_number not in self._filings:
            self._filings[record.accession_number] = await routes.get_filing_detail(cik, record.accession_number, ticker=key)
        return self._filings[record.accession_number]

    async def get_company_facts(self, company: str) -> dict:
        from routes import filings as routes

        key, cik, _ = await self._company(company)
        if key not in self._facts:
            self._facts[key] = await routes.sec.get_company_facts(cik)
        return self._facts[key]

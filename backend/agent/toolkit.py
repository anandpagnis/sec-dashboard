"""The agent's tools as plain async functions.

The LangChain tools (``agent.tools``) and the MCP server (``mcp_server``) both wrap these,
so both expose identical behavior. Every function returns a typed result plus the
``Evidence`` items the verify step is allowed to trust. Arithmetic happens here, in Python,
never in the model.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date
from difflib import SequenceMatcher
from typing import Any, Optional

from pydantic import BaseModel

from models import FilingDetail
from rag import FilingRAG
from sec_client import SECClient

from .numbers import parse_cell, source_values
from .retriever import FilingRetriever, normalize_section
from .schemas import (
    Evidence,
    LineItem,
    MetricValue,
    Operand,
    Passage,
    PeriodChange,
    PeriodComparison,
    PeriodValue,
    RatioResult,
    RiskFactorDiff,
    RiskHeading,
    SearchResult,
    StatementResult,
)
from .store import FilingNotFound, FilingStore, fiscal_year_of

PASSAGE_CHARS = 2000
TABLE_CHARS = 6000

STATEMENT_TITLES = {
    "income": "Income Statement",
    "balance": "Balance Sheet",
    "cash_flow": "Cash Flow Statement",
}
STATEMENT_ALIASES = {
    "income": "income", "income statement": "income", "operations": "income", "statement of operations": "income",
    "balance": "balance", "balance sheet": "balance", "financial position": "balance",
    "cash flow": "cash_flow", "cash_flow": "cash_flow", "cash flows": "cash_flow", "cash flow statement": "cash_flow",
}

# Friendly names for common XBRL tags. Companies switch tags over the years, so each
# alias tries its tags in order and uses the first one that has a value for the year.
XBRL_ALIASES: dict[str, list[str]] = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "stockholders_equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "long_term_debt": ["LongTermDebt", "LongTermDebtNoncurrent"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "research_and_development": ["ResearchAndDevelopmentExpense"],
    "eps_diluted": ["EarningsPerShareDiluted"],
}
TAXONOMIES = ("us-gaap", "ifrs-full", "dei")
RISK_MATCH_THRESHOLD = 0.85


class ToolInputError(ValueError):
    """Raised for bad input or missing data. The message is shown to the model so it can recover."""


@dataclass
class ToolOutput:
    result: BaseModel
    evidence: list[Evidence] = field(default_factory=list)


def _short_id(payload: Any) -> str:
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:8]


def _company_label(filing: FilingDetail, fallback: str) -> str:
    return (filing.ticker or fallback).upper()


# ---------------------------------------------------------------------------
# Risk factor headings
# ---------------------------------------------------------------------------

def extract_risk_headings(text: str) -> list[tuple[str, int]]:
    """Find risk factor headings in a parsed Item 1A section.

    In 10-K filings each risk factor starts with a one-sentence heading on its own line,
    followed by a longer paragraph. A line counts as a heading when it is 40 to 400
    characters, is not several sentences, and the next non-empty line is a much longer
    paragraph. Returns (heading, line number) with 1-based line numbers, matching the
    line numbers used in retrieval locators.
    """
    lines = (text or "").split("\n")
    headings = []
    for i, line in enumerate(lines):
        s = line.strip()
        if not 40 <= len(s) <= 400 or re.match(r"item\s+1a", s, re.I) or s.count(". ") > 1:
            continue
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j >= len(lines):
            continue
        if len(lines[j].strip()) >= max(300, 1.5 * len(s)):
            headings.append((s, i + 1))
    return headings


def _norm_heading(s: str) -> str:
    s = s.lower().replace("’", "'")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s)).strip()


def _best_match(target: str, pool: list[str]) -> float:
    best = 0.0
    for candidate in pool:
        matcher = SequenceMatcher(None, target, candidate)
        if matcher.real_quick_ratio() < RISK_MATCH_THRESHOLD or matcher.quick_ratio() < RISK_MATCH_THRESHOLD:
            continue
        best = max(best, matcher.ratio())
        if best == 1.0:
            break
    return best


# ---------------------------------------------------------------------------
# The toolkit
# ---------------------------------------------------------------------------

class FilingToolkit:
    def __init__(self, store: FilingStore, rag: Optional[FilingRAG] = None):
        self.store = store
        self.rag = rag or FilingRAG(SECClient())

    async def _filing(self, company: str, fiscal_year: Optional[int]) -> FilingDetail:
        try:
            return await self.store.get_filing(company, fiscal_year)
        except FilingNotFound as exc:
            raise ToolInputError(str(exc)) from exc

    # -- search_filing -----------------------------------------------------

    async def search_filing(
        self, company: str, question: str, fiscal_year: Optional[int] = None, section: Optional[str] = None, k: int = 5
    ) -> ToolOutput:
        try:
            section_key = normalize_section(section)
        except ValueError as exc:
            raise ToolInputError(str(exc)) from exc
        filing = await self._filing(company, fiscal_year)
        year = fiscal_year_of(filing)
        label = _company_label(filing, company)
        retriever = FilingRetriever(rag=self.rag, filing=filing, k=max(1, min(k, 8)), section=section_key)
        docs = await retriever.ainvoke(question)

        passages, evidence = [], []
        for doc in docs:
            text = doc.page_content[:PASSAGE_CHARS]
            meta = doc.metadata
            passages.append(Passage(
                rank=meta["rank"], accession=filing.accession_number, company=label, fiscal_year=year,
                section=meta["section"], locator=meta["locator"], text=text,
            ))
            evidence.append(Evidence(
                accession=filing.accession_number, locator=meta["locator"], kind="passage",
                company=label, fiscal_year=year, text=text, values=source_values(text),
            ))
        result = SearchResult(
            company=label, fiscal_year=year, accession=filing.accession_number,
            query=question, section_filter=section_key, passages=passages,
        )
        return ToolOutput(result, evidence)

    # -- get_financial_statement --------------------------------------------

    async def get_financial_statement(self, company: str, statement: str, fiscal_year: Optional[int] = None) -> ToolOutput:
        kind = STATEMENT_ALIASES.get(statement.strip().lower())
        if kind is None:
            raise ToolInputError(f"Unknown statement '{statement}'. Use 'income', 'balance' or 'cash_flow'.")
        filing = await self._filing(company, fiscal_year)
        title = STATEMENT_TITLES[kind]
        tables = [(ix, t) for ix, t in enumerate(filing.financial_tables) if t.title == title]
        if not tables:
            titles = sorted({t.title for t in filing.financial_tables})
            raise ToolInputError(
                f"No table titled '{title}' in {company.upper()} fiscal {fiscal_year_of(filing)}. "
                f"Available tables: {', '.join(titles) or 'none'}. Try search_filing or get_xbrl_metric."
            )
        ix, table = max(tables, key=lambda item: len(item[1].rows))
        locator = table.citation_id or f"financial_tables:T{ix + 1}"
        line_items = [
            LineItem(label=row[0], cells=row[1:], values=[parse_cell(c) for c in row[1:]])
            for row in table.rows if row
        ]
        unit_match = re.search(r"in (thousands|millions|billions)", f"{table.raw_title or ''} {table.normalized_text[:400]}", re.I)
        text = table.normalized_text[:TABLE_CHARS]
        label = _company_label(filing, company)
        year = fiscal_year_of(filing)
        result = StatementResult(
            company=label, fiscal_year=year, accession=filing.accession_number, statement=kind,
            title=table.raw_title or table.title, locator=locator,
            unit_hint=unit_match.group(1).lower() if unit_match else None, line_items=line_items,
        )
        values = [v for item in line_items for v in item.values if v is not None]
        evidence = [Evidence(
            accession=filing.accession_number, locator=locator, kind="table", company=label,
            fiscal_year=year, text=text, values=values,
        )]
        return ToolOutput(result, evidence)

    # -- get_xbrl_metric ------------------------------------------------------

    async def _facts(self, company: str) -> dict:
        try:
            return await self.store.get_company_facts(company)
        except FilingNotFound as exc:
            raise ToolInputError(str(exc)) from exc

    @staticmethod
    def _candidate_tags(tag: str) -> list[tuple[Optional[str], str]]:
        cleaned = tag.strip()
        alias = XBRL_ALIASES.get(cleaned.lower().replace(" ", "_").replace("-", "_"))
        if alias:
            return [(None, t) for t in alias]
        if ":" in cleaned:
            taxonomy, name = cleaned.split(":", 1)
            return [(taxonomy, name)]
        return [(None, cleaned)]

    @staticmethod
    def _select_annual(entries: list[dict], fiscal_year: int) -> Optional[dict]:
        picked = []
        for e in entries:
            if e.get("form") not in ("10-K", "10-K/A") or e.get("val") is None or not e.get("end"):
                continue
            try:
                end = date.fromisoformat(e["end"])
                if end.year != fiscal_year:
                    continue
                if e.get("start"):
                    days = (end - date.fromisoformat(e["start"])).days
                    if not 300 <= days <= 380:
                        continue
            except ValueError:
                continue
            picked.append(e)
        if not picked:
            return None
        # The latest period end in the year, then the most recently filed value (picks up restatements).
        return max(picked, key=lambda e: (e["end"], e.get("filed") or "", e.get("form") == "10-K"))

    async def _metric(self, company: str, tag: str, fiscal_year: int) -> MetricValue:
        facts = (await self._facts(company)).get("facts", {})
        tried = []
        for taxonomy, name in self._candidate_tags(tag):
            for tax in ([taxonomy] if taxonomy else TAXONOMIES):
                concept = facts.get(tax, {}).get(name)
                if not concept:
                    continue
                units = concept.get("units", {})
                unit = next((u for u in ("USD", "USD/shares", "pure", "shares") if u in units), next(iter(units), None))
                if unit is None:
                    continue
                tried.append(f"{tax}:{name}")
                entry = self._select_annual(units[unit], fiscal_year)
                if entry:
                    return MetricValue(
                        company=company.upper(), tag=f"{tax}:{name}", fiscal_year=fiscal_year, value=float(entry["val"]),
                        unit=unit, start=entry.get("start"), end=entry["end"], accession=entry.get("accn", ""),
                        form=entry.get("form", ""), filed=entry.get("filed"),
                        locator=f"xbrl:{tax}:{name}:FY{fiscal_year}",
                    )
        if tried:
            raise ToolInputError(f"{company.upper()} reports {', '.join(tried)} but has no annual 10-K value for fiscal {fiscal_year}.")
        names = sorted({n for tax in TAXONOMIES for n in facts.get(tax, {})})
        wanted = self._candidate_tags(tag)[0][1].lower()
        close = [n for n in names if wanted in n.lower()][:8]
        hint = f" Similar tags: {', '.join(close)}." if close else ""
        aliases = ", ".join(sorted(XBRL_ALIASES))
        raise ToolInputError(f"{company.upper()} has no XBRL tag '{tag}'.{hint} Friendly names you can use: {aliases}.")

    @staticmethod
    def _metric_evidence(m: MetricValue) -> Evidence:
        return Evidence(
            accession=m.accession, locator=m.locator, kind="xbrl", company=m.company,
            fiscal_year=m.fiscal_year, values=[m.value],
        )

    async def get_xbrl_metric(self, company: str, tag: str, fiscal_year: int) -> ToolOutput:
        metric = await self._metric(company, tag, fiscal_year)
        return ToolOutput(metric, [self._metric_evidence(metric)])

    # -- compute_ratio --------------------------------------------------------

    async def compute_ratio(self, numerator: Operand | dict, denominator: Operand | dict, label: str = "ratio") -> ToolOutput:
        num = Operand.model_validate(numerator)
        den = Operand.model_validate(denominator)
        if den.value == 0:
            raise ToolInputError("The denominator is zero, so the ratio is undefined.")
        value = num.value / den.value
        locator = f"computed:ratio:{_short_id([num.model_dump(), den.model_dump(), label])}"
        result = RatioResult(
            label=label, value=value, formula=f"{num.value} / {den.value}",
            numerator=num, denominator=den, locator=locator,
        )
        evidence = [Evidence(accession="computed", locator=locator, kind="computed", values=[value], inputs=[num, den])]
        return ToolOutput(result, evidence)

    # -- compare_periods ------------------------------------------------------

    async def compare_periods(
        self, company: str, metric: str, periods: list[int], denominator: Optional[str] = None
    ) -> ToolOutput:
        years = sorted({int(p) for p in periods})
        if len(years) < 2:
            raise ToolInputError("Give at least two fiscal years to compare.")
        values: list[PeriodValue] = []
        evidence: list[Evidence] = []
        missing = []
        for year in years:
            try:
                num = await self._metric(company, metric, year)
                den = await self._metric(company, denominator, year) if denominator else None
            except ToolInputError as exc:
                missing.append(f"{year}: {exc}")
                continue
            if den is not None and den.value == 0:
                raise ToolInputError(f"The denominator is zero for fiscal {year}.")
            value = num.value / den.value if den else num.value
            values.append(PeriodValue(fiscal_year=year, value=value, numerator=num, denominator=den))
            evidence.append(self._metric_evidence(num))
            if den:
                evidence.append(self._metric_evidence(den))
        if missing:
            raise ToolInputError("Missing data. " + " | ".join(missing))

        is_ratio = denominator is not None
        pairs = list(zip(values, values[1:]))
        if len(values) > 2:
            pairs.append((values[0], values[-1]))
        changes = []
        for a, b in pairs:
            diff = b.value - a.value
            changes.append(PeriodChange(
                from_year=a.fiscal_year, to_year=b.fiscal_year, abs_change=diff,
                pct_change=(diff / abs(a.value) * 100) if a.value else None,
                points_change=diff * 100 if is_ratio else None,
            ))
        locator = f"computed:compare:{_short_id([company.upper(), metric, denominator, years])}"
        computed_values = [v.value for v in values]
        for c in changes:
            computed_values += [c.abs_change] + [x for x in (c.pct_change, c.points_change) if x is not None]
        inputs = [Operand(value=e.values[0], accession=e.accession, locator=e.locator) for e in evidence]
        evidence.append(Evidence(accession="computed", locator=locator, kind="computed", company=company.upper(),
                                 values=computed_values, inputs=inputs))
        result = PeriodComparison(
            company=company.upper(), metric=metric, denominator=denominator, is_ratio=is_ratio,
            periods=values, changes=changes, locator=locator,
        )
        return ToolOutput(result, evidence)

    # -- compare_risk_factors -------------------------------------------------

    async def compare_risk_factors(self, company: str, from_year: int, to_year: int) -> ToolOutput:
        old = await self._filing(company, from_year)
        new = await self._filing(company, to_year)
        old_heads = extract_risk_headings(old.risk_factors)
        new_heads = extract_risk_headings(new.risk_factors)
        if not old_heads or not new_heads:
            raise ToolInputError(
                "Could not find risk factor headings in one of the filings. Use search_filing with section 'risk_factors' instead."
            )
        old_norm = [_norm_heading(h) for h, _ in old_heads]
        new_norm = [_norm_heading(h) for h, _ in new_heads]

        def heading(h: str, line: int, filing: FilingDetail, year: int) -> RiskHeading:
            return RiskHeading(heading=h, fiscal_year=year, accession=filing.accession_number, locator=f"risk_factors:L{line}-L{line}")

        added = [heading(h, line, new, to_year) for (h, line), n in zip(new_heads, new_norm) if _best_match(n, old_norm) < RISK_MATCH_THRESHOLD]
        removed = [heading(h, line, old, from_year) for (h, line), n in zip(old_heads, old_norm) if _best_match(n, new_norm) < RISK_MATCH_THRESHOLD]
        label = _company_label(new, company)
        result = RiskFactorDiff(
            company=label, from_year=from_year, to_year=to_year,
            from_accession=old.accession_number, to_accession=new.accession_number,
            added=added, removed=removed, unchanged_count=len(new_heads) - len(added),
            match_threshold=RISK_MATCH_THRESHOLD,
        )
        evidence = [
            Evidence(accession=h.accession, locator=h.locator, kind="risk_heading", company=label,
                     fiscal_year=h.fiscal_year, text=h.heading, values=source_values(h.heading))
            for h in added + removed
        ]
        return ToolOutput(result, evidence)

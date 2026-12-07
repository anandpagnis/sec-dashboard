"""The agent's tools as plain async functions.

The LangChain tools (``agent.tools``) and the MCP server (``mcp_server``) both wrap these,
so both expose identical behavior. Every function returns a typed result plus the
``Evidence`` items the verify step is allowed to trust. Arithmetic happens here, in Python,
never in the model.
"""

import asyncio
import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from difflib import SequenceMatcher
from typing import Any, Optional

from pydantic import BaseModel

from models import FilingDetail
from rag import FilingRAG
from sec_client import SECClient

from .algorithms import hungarian
from .nlp import cosine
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
    QueryResult,
    RatioResult,
    RiskFactorDiff,
    RiskHeading,
    RiskRewording,
    SearchResult,
    StatementResult,
)
from .store import FilingNotFound, FilingStore, SQLiteFilingStore, fiscal_year_of

PASSAGE_CHARS = 900   # small prompts keep an 8,192-token context enough on a laptop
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

# A table is a given statement when its row labels include one phrase from every group. Titles alone
# mislead: segment tables are titled "results of operations", and HTML breaks words ("INC OME STATEMENTS").
STATEMENT_ROWS = {
    "income": [("revenue", "net sales"), ("net income", "net earnings", "net loss"),
               ("operating income", "income before", "cost of revenue", "cost of sales", "gross margin", "gross profit")],
    "balance": [("total assets",), ("total liabilities", "total current liabilities"),
                ("stockholders' equity", "shareholders' equity", "total equity")],
    "cash_flow": [("operating activities", "operations"), ("investing",), ("financing",)],
}


def statement_score(table, kind: str) -> float:
    """How likely a parsed table is the full income, balance or cash flow statement; 0 means it is not."""
    labels = " | ".join(row[0].lower().replace("’", "'") for row in table.rows if row)
    if not all(any(phrase in labels for phrase in group) for group in STATEMENT_ROWS[kind]):
        return 0.0
    title = re.sub(r"\s+", "", f"{table.raw_title or ''} {table.title}".lower())
    score = 1.0 + min(len(table.rows), 60) / 60
    if "statement" in title or "balancesheet" in title:
        score += 1.0
    if "consolidated" in title:
        score += 0.5
    if "segment" in title or "segment" in labels or "quarter" in title:
        score -= 1.5
    if kind == "income" and "per share" in labels:
        score += 0.5
    return max(score, 0.01)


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
# Calibrated on real 10-K risk sections (Apple, Microsoft, NVIDIA, fiscal 2024 against 2026).
HEADING_SEQUENCE_MATCH = 0.85   # nearly the same heading text
HEADING_OVERLAP_MATCH = 0.6     # same topic words in the heading
PARAGRAPH_MATCH = 0.3           # TF-IDF cosine of the paragraphs; unrelated pairs scored at most 0.21
UNCHANGED = 0.9                 # heading sequence similarity at or above this counts as unchanged
# Embedding cosine for "same meaning"; not yet calibrated: run `python -m evals.risk_matching --embeddings`.
EMBEDDING_MATCH = float(os.getenv("RISK_EMBEDDING_MATCH", 0.85))


class ToolInputError(ValueError):
    """Raised for bad input or missing data. The message is shown to the model so it can recover."""


@dataclass
class ToolOutput:
    result: BaseModel
    evidence: list[Evidence] = field(default_factory=list)


def _short_id(payload: Any) -> str:
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:8]


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_QUERY_STOPWORDS = {"what", "which", "how", "did", "does", "the", "and", "for", "from", "with", "that", "this",
                    "were", "was", "are", "is", "its", "their", "change", "changed", "between", "during", "year"}


def focus_passage(text: str, question: str, max_chars: int = PASSAGE_CHARS) -> str:
    """The contiguous run of sentences that best matches the question, at most `max_chars` long.

    The run is copied verbatim from the passage, so quotes taken from it still verify against the filing.
    """
    if len(text) <= max_chars:
        return text
    terms = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 2 and w not in _QUERY_STOPWORDS}
    spans, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    spans = [(a, b) for a, b in spans if b > a]
    scores = [len(terms & set(re.findall(r"[a-z0-9]+", text[a:b].lower()))) for a, b in spans]
    best, best_score = (0, min(len(text), max_chars)), -1
    for i in range(len(spans)):
        total, j = 0, i
        while j < len(spans) and spans[j][1] - spans[i][0] <= max_chars:
            total += scores[j]
            j += 1
        if j > i and total > best_score:
            best, best_score = (spans[i][0], spans[j - 1][1]), total
    return text[best[0]:best[1]] if best_score >= 0 else text[:max_chars]


def _company_label(filing: FilingDetail, fallback: str) -> str:
    return (filing.ticker or fallback).upper()


# ---------------------------------------------------------------------------
# Risk factor headings
# ---------------------------------------------------------------------------

# Sentences that open with a connective continue an argument; real risk headings stand alone.
_CONNECTIVES = (
    "such ", "therefore", "although", "additionally", "however", "further", "furthermore", "moreover", "also ",
    "these ", "this ", "those ", "some ", "for ", "in ", "over ", "when ", "while ", "accordingly", "consequently",
    "similarly", "specifically", "finally", "thus", "despite", "even ", "as a result",
)
# Words that carry no topic in risk language ("could materially adversely affect the Company's business").
_RISK_STOPWORDS = set("""
a an and or of to in on for with by be is are as at from that which this these such other including has have been
will would not any its it our we us the company companys could may can might adversely adverse affect affects affected
material materially impact impacts impacted results operations financial condition business significant significantly
negatively harm also more than their there they if
""".split())


def _risk_blocks(text: str) -> list[tuple[str, int, str]]:
    """(heading, 1-based line number, the paragraph under it) for each risk factor heading.

    In 10-K filings each risk factor starts with a one-sentence heading on its own line, followed
    by a longer paragraph. A line counts as a heading when it is 40 to 400 characters, starts with a
    capital letter, is not several sentences, does not open with a connective ("Such", "Therefore",
    "In addition"...), and the next non-empty line is a much longer paragraph. Line numbers match the
    ones used in retrieval locators.
    """
    lines = (text or "").split("\n")
    blocks = []
    for i, line in enumerate(lines):
        s = line.strip()
        if not 40 <= len(s) <= 400 or not s[0].isupper() or s.count(". ") > 1:
            continue
        if re.match(r"item\s+1a", s, re.I) or s.lower().startswith(_CONNECTIVES):
            continue
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines) and len(lines[j].strip()) >= max(300, 1.5 * len(s)):
            blocks.append((s, i + 1, lines[j].strip()))
    return blocks


def extract_risk_headings(text: str) -> list[tuple[str, int]]:
    """(heading, 1-based line number) for each risk factor heading. See _risk_blocks."""
    return [(heading, line) for heading, line, _ in _risk_blocks(text)]


def _words(text: str) -> list[str]:
    text = text.lower().replace("’", "'").replace("'s", "")
    return [w for w in re.findall(r"[a-z0-9]+", text) if w not in _RISK_STOPWORDS]


def _norm_heading(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower().replace("’", "'"))).strip()


def _heading_similarity(a: str, b: str) -> tuple[float, float]:
    """(character sequence similarity, topic-word overlap score) of two headings."""
    seq = SequenceMatcher(None, _norm_heading(a), _norm_heading(b)).ratio()
    wa, wb = set(_words(a)), set(_words(b))
    if min(len(wa), len(wb)) < 3:
        return seq, 0.0
    shared = len(wa & wb)
    containment = shared / min(len(wa), len(wb))
    jaccard = shared / len(wa | wb)
    return seq, (0.5 * containment + 0.5 * jaccard) if containment >= 0.6 else 0.0


def _tfidf_similarity(old_bodies: list[str], new_bodies: list[str], max_words: int = 120) -> list[list[float]]:
    """Cosine similarity of TF-IDF vectors for every (old, new) paragraph pair.

    Inverse document frequency is computed over all paragraphs of both years, so wording that
    appears under most risks (legal boilerplate) gets no weight and only topic words count.
    """
    docs = [Counter(_words(b)[:max_words]) for b in old_bodies + new_bodies]
    n = len(docs)
    df = Counter(w for d in docs for w in d)
    vectors = []
    for d in docs:
        v = {w: c * math.log(n / df[w]) for w, c in d.items() if df[w] < n}
        length = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vectors.append({w: x / length for w, x in v.items()})
    k = len(old_bodies)
    return [
        [sum(x * vectors[k + j].get(w, 0.0) for w, x in vectors[i].items()) for j in range(len(new_bodies))]
        for i in range(k)
    ]


def match_risks(
    old: list[tuple[str, int, str]],
    new: list[tuple[str, int, str]],
    method: str = "optimal",
    vectors: Optional[tuple[list[list[float]], list[list[float]]]] = None,
) -> list[tuple[int, int, float, float]]:
    """One-to-one matches between two years' risk factors: (old index, new index, heading similarity,
    paragraph similarity), ordered by new index.

    Two risks can match when their headings are worded alike, the paragraphs under them are alike
    (TF-IDF), or, when embeddings are given, their meaning is alike. Among allowed pairs, "optimal" uses
    the Hungarian algorithm to maximize total similarity; "greedy" takes the strongest pairs first.
    """
    paragraph = _tfidf_similarity([b for _, _, b in old], [b for _, _, b in new])
    score: list[list[Optional[float]]] = [[None] * len(new) for _ in old]
    detail = {}
    for i, (ha, _, _) in enumerate(old):
        for j, (hb, _, _) in enumerate(new):
            seq, overlap = _heading_similarity(ha, hb)
            meaning = cosine(vectors[0][i], vectors[1][j]) if vectors else 0.0
            if (seq >= HEADING_SEQUENCE_MATCH or overlap >= HEADING_OVERLAP_MATCH
                    or paragraph[i][j] >= PARAGRAPH_MATCH or meaning >= EMBEDDING_MATCH):
                score[i][j] = max(seq, overlap, paragraph[i][j], meaning)
                detail[(i, j)] = (seq, paragraph[i][j])
    if method == "greedy":
        pairs, used_old, used_new = [], set(), set()
        for _, i, j in sorted(((s, i, j) for i, row in enumerate(score) for j, s in enumerate(row) if s is not None), reverse=True):
            if i not in used_old and j not in used_new:
                used_old.add(i)
                used_new.add(j)
                pairs.append((i, j))
    else:
        pairs = [(i, j) for i, j in hungarian([[-(s or 0.0) for s in row] for row in score]) if score[i][j] is not None]
    return sorted(((i, j, *detail[(i, j)]) for i, j in pairs), key=lambda m: m[1])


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
            text = focus_passage(doc.page_content, question)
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

    async def get_financial_statement(
        self, company: str, statement: str, fiscal_year: Optional[int] = None, rows: Optional[list[str]] = None
    ) -> ToolOutput:
        kind = STATEMENT_ALIASES.get(statement.strip().lower())
        if kind is None:
            raise ToolInputError(f"Unknown statement '{statement}'. Use 'income', 'balance' or 'cash_flow'.")
        filing = await self._filing(company, fiscal_year)
        scored = [(statement_score(t, kind), ix, t) for ix, t in enumerate(filing.financial_tables)]
        scored = [item for item in scored if item[0] > 0]
        if not scored:  # fall back to the parser's title for the table
            scored = [(0.01, ix, t) for ix, t in enumerate(filing.financial_tables) if t.title == STATEMENT_TITLES[kind]]
        if not scored:
            titles = sorted({t.title for t in filing.financial_tables})
            raise ToolInputError(
                f"No {STATEMENT_TITLES[kind].lower()} table found in {company.upper()} fiscal {fiscal_year_of(filing)}. "
                f"Available tables: {', '.join(titles) or 'none'}. Try search_filing or get_xbrl_metric."
            )
        _, ix, table = max(scored, key=lambda item: (item[0], -item[1]))
        locator = table.citation_id or f"financial_tables:T{ix + 1}"
        wanted = [r.lower() for r in rows or []]
        kept = [row for i, row in enumerate(table.rows) if row and (
            not wanted or i == 0 or any(w in row[0].lower() for w in wanted))]  # keep the header row
        line_items = [LineItem(label=row[0], cells=row[1:], values=[parse_cell(c) for c in row[1:]]) for row in kept]
        unit_match = re.search(r"in (thousands|millions|billions)", f"{table.raw_title or ''} {table.normalized_text[:400]}", re.I)
        text = "\n".join(" | ".join(row) for row in kept)[:TABLE_CHARS]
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

    @staticmethod
    def _pick_unit(units) -> Optional[str]:
        units = list(units)
        return next((u for u in ("USD", "USD/shares", "pure", "shares") if u in units), units[0] if units else None)

    def _missing_tag_error(self, company: str, tag: str, tried: list[str], fiscal_year: int, names: list[str]) -> ToolInputError:
        if tried:
            return ToolInputError(f"{company.upper()} reports {', '.join(tried)} but has no annual 10-K value for fiscal {fiscal_year}.")
        wanted = self._candidate_tags(tag)[0][1].lower()
        close = [n for n in names if wanted in n.lower()][:8]
        hint = f" Similar tags: {', '.join(close)}." if close else ""
        aliases = ", ".join(sorted(XBRL_ALIASES))
        return ToolInputError(f"{company.upper()} has no XBRL tag '{tag}'.{hint} Friendly names you can use: {aliases}.")

    async def _metric_sql(self, company: str, tag: str, fiscal_year: int) -> MetricValue:
        """Same rules as _metric, answered by SQL over the stored facts (see Database.annual_value)."""
        try:
            cik = await self.store.ensure_facts(company)
        except FilingNotFound as exc:
            raise ToolInputError(str(exc)) from exc
        db, tried = self.store.db, []
        for taxonomy, name in self._candidate_tags(tag):
            for tax in ([taxonomy] if taxonomy else TAXONOMIES):
                unit = self._pick_unit(db.units(cik, tax, name))
                if unit is None:
                    continue
                tried.append(f"{tax}:{name}")
                row = db.annual_value(cik, tax, name, unit, fiscal_year)
                if row:
                    return MetricValue(
                        company=company.upper(), tag=f"{tax}:{name}", fiscal_year=fiscal_year, value=row["value"], unit=unit,
                        start=row["period_start"] or None, end=row["period_end"], accession=row["accession"],
                        form=row["form"], filed=row["filed"], locator=f"xbrl:{tax}:{name}:FY{fiscal_year}",
                    )
        raise self._missing_tag_error(company, tag, tried, fiscal_year, db.tags(cik))

    async def _metric(self, company: str, tag: str, fiscal_year: int) -> MetricValue:
        if isinstance(self.store, SQLiteFilingStore):
            return await self._metric_sql(company, tag, fiscal_year)
        facts = (await self._facts(company)).get("facts", {})
        tried = []
        for taxonomy, name in self._candidate_tags(tag):
            for tax in ([taxonomy] if taxonomy else TAXONOMIES):
                concept = facts.get(tax, {}).get(name)
                if not concept:
                    continue
                units = concept.get("units", {})
                unit = self._pick_unit(units)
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
        names = sorted({n for tax in TAXONOMIES for n in facts.get(tax, {})})
        raise self._missing_tag_error(company, tag, tried, fiscal_year, names)

    @staticmethod
    def _metric_evidence(m: MetricValue) -> Evidence:
        return Evidence(
            accession=m.accession, locator=m.locator, kind="xbrl", company=m.company,
            fiscal_year=m.fiscal_year, values=[m.value],
        )

    async def get_xbrl_metric(self, company: str, tag: str, fiscal_year: int) -> ToolOutput:
        metric = await self._metric(company, tag, fiscal_year)
        return ToolOutput(metric, [self._metric_evidence(metric)])

    # -- query_database (needs SQLiteFilingStore) -----------------------------

    async def query_database(self, companies: list[str], sql: str) -> ToolOutput:
        if not isinstance(self.store, SQLiteFilingStore):
            raise ToolInputError("The database is not enabled; use get_xbrl_metric or compare_periods instead.")
        for company in companies:
            try:
                await self.store.ensure_facts(company)
            except FilingNotFound as exc:
                raise ToolInputError(str(exc)) from exc
        try:
            columns, rows = await asyncio.to_thread(self.store.db.run_readonly_query, sql)
        except ValueError as exc:
            raise ToolInputError(f"{exc} Query the annual_facts view with a single SELECT.") from exc
        evidence = [
            Evidence(accession=str(r["accession"]), locator=str(r["locator"]), kind="xbrl", company=r.get("company"),
                     fiscal_year=r.get("fiscal_year"), values=[float(r["value"])])
            for r in rows
            if r.get("accession") and r.get("locator") and isinstance(r.get("value"), (int, float))
        ]
        return ToolOutput(QueryResult(sql=sql, columns=columns, rows=rows, citable=bool(evidence)), evidence)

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

    async def _risk_vectors(self, old_blocks, new_blocks):
        """Embeddings of each risk (heading plus the start of its paragraph), or None without Ollama."""
        texts = [f"{h}. {body[:300]}" for h, _, body in old_blocks + new_blocks]
        try:
            vectors = await self.rag._embed_many(texts, os.getenv("LOCAL_EMBED_MODEL", "nomic-embed-text"))
        except Exception:
            return None
        if not all(vectors):
            return None
        return vectors[:len(old_blocks)], vectors[len(old_blocks):]

    async def compare_risk_factors(self, company: str, from_year: int, to_year: int) -> ToolOutput:
        old = await self._filing(company, from_year)
        new = await self._filing(company, to_year)
        old_blocks, new_blocks = _risk_blocks(old.risk_factors), _risk_blocks(new.risk_factors)
        if not old_blocks or not new_blocks:
            raise ToolInputError(
                "Could not find risk factor headings in one of the filings. Use search_filing with section 'risk_factors' instead."
            )

        def heading(block: tuple[str, int, str], filing: FilingDetail, year: int) -> RiskHeading:
            text, line, _ = block
            return RiskHeading(heading=text, fiscal_year=year, accession=filing.accession_number, locator=f"risk_factors:L{line}-L{line}")

        matches = match_risks(old_blocks, new_blocks, vectors=await self._risk_vectors(old_blocks, new_blocks))
        matched_old, matched_new = {i for i, *_ in matches}, {j for _, j, *_ in matches}
        reworded = [
            RiskRewording(
                before=heading(old_blocks[i], old, from_year), after=heading(new_blocks[j], new, to_year),
                heading_similarity=round(seq, 2), paragraph_similarity=round(para, 2),
            )
            for i, j, seq, para in matches if seq < UNCHANGED
        ]
        added = [heading(b, new, to_year) for j, b in enumerate(new_blocks) if j not in matched_new]
        removed = [heading(b, old, from_year) for i, b in enumerate(old_blocks) if i not in matched_old]
        label = _company_label(new, company)
        result = RiskFactorDiff(
            company=label, from_year=from_year, to_year=to_year,
            from_accession=old.accession_number, to_accession=new.accession_number,
            added=added, removed=removed, reworded=reworded, unchanged_count=len(matches) - len(reworded),
        )
        shown = added + removed + [h for r in reworded for h in (r.before, r.after)]
        evidence = [
            Evidence(accession=h.accession, locator=h.locator, kind="risk_heading", company=label,
                     fiscal_year=h.fiscal_year, text=h.heading, values=source_values(h.heading))
            for h in shown
        ]
        return ToolOutput(result, evidence)

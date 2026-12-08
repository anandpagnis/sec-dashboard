"""One-click Company Brief: a cited one-page snapshot built almost entirely without the model.

Sections come from free SEC data: reported figures (SQL over stored XBRL facts), recent quarters, the
company's size rank among all filers (SEC frames), risk factor changes, how much key sections changed,
tone (when the Loughran-McDonald word list is installed), recent 8-K events and insider (Form 4)
filings. The only model call is an optional summary, checked by the same citation check as the agent.
"""

import asyncio
import re
from collections.abc import Awaitable, Callable
from datetime import date, datetime, timezone
from typing import Optional

from bs4 import BeautifulSoup
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .nlp import section_change, tone
from .prompts import prompts
from .schemas import AgentAnswer, Evidence, Operand, VerificationReport
from .store import FilingNotFound, SQLiteFilingStore
from .toolkit import FilingToolkit, ToolInputError, _short_id
from .verify import verify_answer

BRIEF_METRICS = ("revenue", "gross_profit", "operating_income", "net_income", "operating_cash_flow",
                 "total_liabilities", "stockholders_equity")
RATIOS = {  # name: (numerator, denominator)
    "gross_margin": ("gross_profit", "revenue"),
    "operating_margin": ("operating_income", "revenue"),
    "net_margin": ("net_income", "revenue"),
    "liabilities_to_equity": ("total_liabilities", "stockholders_equity"),
}
EIGHT_K_ITEMS = {
    "1.01": "Entered a material agreement", "1.02": "Ended a material agreement", "1.03": "Bankruptcy or receivership",
    "1.05": "Material cybersecurity incident", "2.01": "Completed an acquisition or disposal",
    "2.02": "Results of operations (earnings release)", "2.03": "New financial obligation",
    "2.04": "Obligation accelerated", "2.05": "Exit or restructuring costs", "2.06": "Material impairment",
    "3.01": "Delisting notice", "3.02": "Unregistered sale of shares", "3.03": "Change to shareholder rights",
    "4.01": "Changed auditor", "4.02": "Earlier financial statements no longer reliable", "5.01": "Change in control",
    "5.02": "Director or officer change, or pay arrangement", "5.03": "Bylaws or fiscal year changed",
    "5.07": "Shareholder vote results", "7.01": "Regulation FD disclosure", "8.01": "Other events",
    "9.01": "Financial statements and exhibits",
}
BRIEF_TASK = (
    "Write a short research summary of this company from the facts below: performance trend, margins, "
    "balance sheet, and notable new risks. 3 to 5 claims. Use only the facts listed; if none is a new risk "
    "factor, leave risks out.\n"
    "Each fact has an ID in brackets. Cite a fact by its ID: set accession to \"fact\" and section_or_tag to "
    "the ID, for example F3. For a new risk factor, also quote a few words of its heading exactly. "
    "Write numbers as the facts show them; you may round (for example $416.2 billion or 47%). "
    "Give each figure on its own, not as a range. "
    "Keep numbers out of the one-sentence summary and put them in the claims."
)

Fetch = Callable[[str], Awaitable[str]]


class CompanyBrief(BaseModel):
    company: str
    name: Optional[str] = None
    generated_at: str
    profile: dict = Field(default_factory=dict)
    years: list[int] = Field(default_factory=list)
    trends: list[dict] = Field(default_factory=list, description="One row per fiscal year.")
    sources: dict = Field(default_factory=dict, description="metric -> XBRL tag used.")
    quarters: list[dict] = Field(default_factory=list)
    size_rank: Optional[dict] = None
    risk_changes: Optional[dict] = None
    section_changes: dict = Field(default_factory=dict)
    tone: Optional[dict] = None
    events: list[dict] = Field(default_factory=list)
    insiders: Optional[dict] = None
    summary: Optional[AgentAnswer] = None
    summary_verification: Optional[VerificationReport] = None
    notes: list[str] = Field(default_factory=list, description="Sections left out, and why.")


def _filing_url(cik: str, accession: str, document: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{document}"


def _recent(submissions: dict) -> list[dict]:
    recent = (submissions.get("filings") or {}).get("recent") or {}
    keys = list(recent)
    return [dict(zip(keys, values)) for values in zip(*(recent[k] for k in keys))] if keys else []


def recent_events(submissions: dict, cik: str, limit: int = 8, today: Optional[date] = None) -> list[dict]:
    """8-K filings from the last year, with their item codes described in plain words."""
    today = today or date.today()
    out = []
    for row in _recent(submissions):
        if row.get("form") not in ("8-K", "8-K/A") or not row.get("filingDate"):
            continue
        if (today - date.fromisoformat(row["filingDate"])).days > 365:
            continue
        codes = [c.strip() for c in (row.get("items") or "").split(",") if c.strip()]
        out.append({
            "date": row["filingDate"], "form": row["form"], "accession": row["accessionNumber"],
            "items": [{"code": c, "description": EIGHT_K_ITEMS.get(c, "Other item")} for c in codes if c != "9.01"],
            "url": _filing_url(cik, row["accessionNumber"], row.get("primaryDocument") or ""),
        })
    return sorted(out, key=lambda e: e["date"], reverse=True)[:limit]


def parse_form4(xml: str) -> dict:
    """Owner and open-market purchases (code P) and sales (code S) from one Form 4 XML document."""
    soup = BeautifulSoup(xml, "xml")
    owner = soup.find("rptOwnerName")
    bought = sold = 0.0
    for tx in soup.find_all("nonDerivativeTransaction"):
        code = (tx.find("transactionCode").get_text(strip=True) if tx.find("transactionCode") else "")
        shares_tag = tx.find("transactionShares")
        try:
            shares = float(shares_tag.find("value").get_text(strip=True)) if shares_tag and shares_tag.find("value") else 0.0
        except ValueError:
            shares = 0.0
        if code == "P":
            bought += shares
        elif code == "S":
            sold += shares
    return {"owner": owner.get_text(strip=True) if owner else None, "shares_bought": bought, "shares_sold": sold}


async def insider_activity(submissions: dict, cik: str, fetch: Optional[Fetch], parse_latest: int = 5,
                           today: Optional[date] = None) -> dict:
    today = today or date.today()
    forms = [r for r in _recent(submissions) if r.get("form") == "4" and r.get("filingDate")]
    age = lambda r: (today - date.fromisoformat(r["filingDate"])).days  # noqa: E731
    latest = sorted(forms, key=lambda r: r["filingDate"], reverse=True)[:parse_latest]

    async def read(row: dict) -> dict:
        document = re.sub(r"^xsl[^/]*/", "", row.get("primaryDocument") or "")  # raw XML, not the styled page
        entry = {"date": row["filingDate"], "accession": row["accessionNumber"], "url": _filing_url(cik, row["accessionNumber"], document)}
        if fetch is not None and document.endswith(".xml"):
            try:
                entry.update(parse_form4(await fetch(entry["url"])))
            except Exception:  # one unreadable form should not drop the section
                entry["error"] = "could not read this filing"
        return entry

    details = list(await asyncio.gather(*(read(row) for row in latest)))  # fetched in parallel, within the rate limit
    parsed = [d for d in details if "shares_bought" in d]
    return {
        "filings_last_90_days": sum(1 for r in forms if age(r) <= 90),
        "filings_last_365_days": sum(1 for r in forms if age(r) <= 365),
        "parsed": len(parsed),
        "shares_bought": sum(d["shares_bought"] for d in parsed),
        "shares_sold": sum(d["shares_sold"] for d in parsed),
        "latest": details,
    }


SECTIONS = ("core", "changes", "activity")


async def build_brief(toolkit: FilingToolkit, company: str, model: Optional[BaseChatModel] = None,
                      fetch: Optional[Fetch] = None, frames_client=None, years_back: int = 5,
                      today: Optional[date] = None, fiscal_year: Optional[int] = None,
                      sections: tuple[str, ...] = SECTIONS) -> CompanyBrief:
    """Build the brief for the 10-K of `fiscal_year` (default: the latest).

    Sections, which run in parallel and can be requested separately so the fast part shows first:
    core (profile, five-year figures, quarters, size rank), changes (risk factors and wording against the
    previous year's 10-K), activity (8-K events, insider filings).
    """
    store = toolkit.store
    company = company.upper().strip()
    brief = CompanyBrief(company=company, generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    try:
        available = await store.available_years(company)  # also warms the company lookup the other parts share
    except FilingNotFound as exc:
        raise ToolInputError(str(exc)) from exc
    if not available:
        raise ToolInputError(f"No 10-K filings found for {company}.")
    last = max((y for y in available if fiscal_year is None or y <= fiscal_year), default=available[-1])
    previous = max((y for y in available if y < last), default=None)
    brief.years = list(range(last - years_back + 1, last + 1))
    evidence: list[Evidence] = []
    try:
        brief.profile = await store.company_info(company)
        brief.name = brief.profile.get("name")
    except Exception as exc:
        brief.notes.append(f"Profile unavailable: {exc}")
    cik = str(int(brief.profile.get("cik"))) if brief.profile.get("cik") else None

    async def core() -> None:
        values: dict[str, dict[int, object]] = {m: {} for m in BRIEF_METRICS}
        for metric in BRIEF_METRICS:
            for year in brief.years:
                try:
                    m = await toolkit._metric(company, metric, year)
                except ToolInputError:
                    continue
                values[metric][year] = m
                brief.sources.setdefault(metric, m.tag)
                evidence.append(toolkit._metric_evidence(m))
        for year in brief.years:
            row: dict = {"fiscal_year": year}
            for metric in BRIEF_METRICS:
                m = values[metric].get(year)
                row[metric] = m.value if m else None
                row[f"{metric}_source"] = {"accession": m.accession, "locator": m.locator} if m else None
            for name, (num, den) in RATIOS.items():
                a, b = values[num].get(year), values[den].get(year)
                if a and b and b.value:
                    ratio = a.value / b.value
                    locator = f"computed:brief:{_short_id([company, name, year])}"
                    row[name] = ratio
                    row[f"{name}_source"] = {"accession": "computed", "locator": locator}
                    inputs = [Operand(value=x.value, accession=x.accession, locator=x.locator) for x in (a, b)]
                    evidence.append(Evidence(accession="computed", locator=locator, kind="computed", company=company,
                                             fiscal_year=year, values=[ratio], inputs=inputs))
                else:
                    row[name] = None
            prev, cur = values["revenue"].get(year - 1), values["revenue"].get(year)
            row["revenue_growth_pct"] = (cur.value - prev.value) / abs(prev.value) * 100 if cur and prev and prev.value else None
            brief.trends.append(row)
        brief.trends = [r for r in brief.trends if any(r[m] is not None for m in BRIEF_METRICS)]
        if not brief.trends:
            brief.notes.append("No reported XBRL figures found for these years.")
        if isinstance(store, SQLiteFilingStore) and cik and "revenue" in brief.sources:
            taxonomy, tag = brief.sources["revenue"].split(":", 1)
            brief.quarters = store.db.recent_quarters(cik, taxonomy, tag, "USD")
            if frames_client is not None:
                brief.size_rank = await _size_rank(store, frames_client, taxonomy, tag, cik, last)
                if brief.size_rank is None:
                    brief.notes.append("Size rank unavailable: no SEC frames data for this metric and year.")
        elif not isinstance(store, SQLiteFilingStore):
            brief.notes.append("Quarters and size rank need the database store.")

    async def changes() -> None:
        if previous is None:
            brief.notes.append("No earlier 10-K to compare with.")
            return
        new_filing, old_filing = await asyncio.gather(store.get_filing(company, last), store.get_filing(company, previous))
        try:
            diff = await toolkit.compare_risk_factors(company, previous, last)
            brief.risk_changes = diff.result.model_dump(mode="json")
            evidence.extend(diff.evidence)
        except ToolInputError as exc:
            brief.notes.append(f"Risk factor comparison unavailable: {exc}")
        for section in ("risk_factors", "mda"):
            if getattr(old_filing, section) and getattr(new_filing, section):
                brief.section_changes[section] = {"from_year": previous, "to_year": last,
                                                  **section_change(getattr(old_filing, section), getattr(new_filing, section))}
        tone_new, tone_old = tone(new_filing.mda), tone(old_filing.mda)
        if tone_new is None:
            brief.notes.append("Tone needs the Loughran-McDonald word list (see agent/nlp.py).")
        else:
            brief.tone = {"section": "mda", "years": [previous, last], "previous": tone_old, "latest": tone_new}

    async def activity() -> None:
        if not cik:
            return
        try:
            subs = await store.submissions(company)
            brief.events = recent_events(subs, cik, today=today)
            brief.insiders = await insider_activity(subs, cik, fetch, today=today)
        except Exception as exc:
            brief.notes.append(f"Recent filings unavailable: {exc}")

    parts = {"core": core, "changes": changes, "activity": activity}
    await asyncio.gather(*(parts[name]() for name in SECTIONS if name in sections))

    # Optional summary: one model call, then the citation check.
    if model is not None:
        brief.summary, brief.summary_verification = await _summarize(model, brief, evidence)
    return brief


async def _size_rank(store: SQLiteFilingStore, client, taxonomy: str, tag: str, cik: str, year: int) -> Optional[dict]:
    """Rank in the recent calendar year with the most filers (the current year fills in slowly).
    Frames already stored in the database are reused."""
    counts = {}
    for period_year in (year, year - 1):
        period = f"CY{period_year}"
        if not store.db.frames_count(taxonomy, tag, "USD", period):
            frames = await client.get_frames(taxonomy, tag, "USD", period)
            if frames and frames.get("data"):
                await asyncio.to_thread(store.db.save_frames, taxonomy, tag, "USD", period, frames)
        counts[period] = store.db.frames_count(taxonomy, tag, "USD", period)
    for period in sorted(counts, key=counts.get, reverse=True):
        rank = store.db.frame_rank(taxonomy, tag, "USD", period, cik) if counts[period] else None
        if rank:
            return {"metric": f"{taxonomy}:{tag}", "period": period, **rank,
                    "note": "Among companies that report this XBRL tag for this calendar period."}
    return None


MARGINS = ("gross_margin", "operating_margin", "net_margin")
_FACT_ID = re.compile(r"^\[?(F\d+)\]?$", re.I)


def brief_facts(brief: CompanyBrief) -> tuple[str, dict[str, dict]]:
    """The facts the summary model sees, one per line, each with a short ID such as F3.

    The model cites an ID instead of copying accession numbers and long XBRL tag names, which it got
    wrong in live tests (for example shortening RevenueFromContractWithCustomerExcludingAssessedTax).
    Returns the text and a map from ID to {"accession", "locator", "figure"}.
    """
    lines = [f"Company: {brief.name or brief.company} ({brief.company})"]
    sources: dict[str, dict] = {}

    def add(text: str, src: dict, figure: bool) -> None:
        key = f"F{len(sources) + 1}"
        sources[key] = {"accession": src["accession"], "locator": src["locator"], "figure": figure}
        lines.append(f"[{key}] {text}")

    for row in brief.trends[-3:]:
        for metric in BRIEF_METRICS + tuple(RATIOS):
            value = row.get(metric)
            if value is None or not row.get(f"{metric}_source"):
                continue
            if metric in MARGINS:
                # One decimal: shown with two (34.15%), the model rounded again to 34.2% though the value is 34.146%.
                shown = f"{value * 100:.1f}%"
            elif metric in RATIOS:
                shown = f"{value:.2f}"
            else:
                shown = f"${value:,.0f}"
            add(f"FY{row['fiscal_year']} {metric.replace('_', ' ')}: {shown}", row[f"{metric}_source"], figure=True)
    if brief.risk_changes:
        for h in brief.risk_changes.get("added", [])[:5]:
            add(f"New risk factor in FY{h['fiscal_year']}: {h['heading']}", h, figure=False)
    return "\n".join(lines), sources


def resolve_fact_ids(answer: AgentAnswer, sources: dict[str, dict]) -> AgentAnswer:
    """Replaces fact IDs in citations with the real accession and locator, so the check and the page see
    real sources. A figure citation drops the model's value: the numbers in the claim text are checked
    against the cited figure anyway, and the model often restates a ratio as a percent there."""
    claims = []
    for claim in answer.claims:
        citations = []
        for c in claim.citations:
            match = _FACT_ID.match(c.section_or_tag.strip()) or _FACT_ID.match(c.accession.strip())
            src = sources.get(match.group(1).upper()) if match else None
            if src:
                c = c.model_copy(update={"accession": src["accession"], "section_or_tag": src["locator"],
                                         "value": None if src["figure"] else c.value})
            citations.append(c)
        claims.append(claim.model_copy(update={"citations": citations}))
    return answer.model_copy(update={"claims": claims})


async def _summarize(model: BaseChatModel, brief: CompanyBrief, evidence: list[Evidence]):
    writer = model.with_structured_output(AgentAnswer)
    facts, sources = brief_facts(brief)
    try:
        answer = await writer.ainvoke([SystemMessage(prompts()["writer"]),
                                       HumanMessage(f"{BRIEF_TASK}\n\nFacts:\n{facts}")])
    except Exception as exc:
        brief.notes.append(f"Summary unavailable: {exc}")
        return None, None
    if isinstance(answer, AgentAnswer):
        answer = resolve_fact_ids(answer, sources)
    report = verify_answer(answer if isinstance(answer, AgentAnswer) else None, evidence)
    if not report.passed:
        brief.notes.append("The model's summary failed the citation check, so only its verified claims are shown.")
        if isinstance(answer, AgentAnswer):
            answer = AgentAnswer(summary="Summary withheld: it did not pass the citation check.",
                                 claims=[answer.claims[i] for i in report.verified_claim_indexes], enough_evidence=False)
    return answer, report


def _money(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    sign = "-" if value < 0 else ""
    value = abs(value)
    for size, word in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if value >= size:
            return f"{sign}${value / size:.1f} {word}"
    return f"{sign}${value:,.0f}"


def _pct(value: Optional[float], fraction: bool = True) -> str:
    return "n/a" if value is None else f"{value * 100 if fraction else value:.1f}%"


def brief_to_markdown(brief: CompanyBrief) -> str:
    p = brief.profile
    out = [f"# {brief.name or brief.company} ({brief.company})", "",
           f"Industry: {p.get('sic_description') or 'n/a'} · Fiscal year ends: {p.get('fiscal_year_end') or 'n/a'} · "
           f"Generated {brief.generated_at}", ""]
    if brief.summary:
        out += ["## Summary", "", brief.summary.summary, ""] + [f"- {c.text}" for c in brief.summary.claims] + [""]
    if brief.trends:
        out += ["## Five-year trend", "", "| Fiscal year | Revenue | Growth | Gross margin | Operating margin | Net income | Liabilities / equity |",
                "| --- | --- | --- | --- | --- | --- | --- |"]
        for r in brief.trends:
            le = "n/a" if r.get("liabilities_to_equity") is None else f"{r['liabilities_to_equity']:.2f}"
            out.append(f"| {r['fiscal_year']} | {_money(r['revenue'])} | {_pct(r['revenue_growth_pct'], False)} | "
                       f"{_pct(r['gross_margin'])} | {_pct(r['operating_margin'])} | {_money(r['net_income'])} | {le} |")
        out.append("")
    if brief.quarters:
        out += ["## Recent quarters (revenue)", ""] + [f"- Quarter ending {q['period_end']}: {_money(q['value'])}" for q in brief.quarters] + [""]
    if brief.size_rank:
        s = brief.size_rank
        out += ["## Size", "", f"Revenue rank {s['position']} of {s['total']} ({s['period']}); {s['note']}", ""]
    if brief.risk_changes:
        rc = brief.risk_changes
        out += [f"## Risk factors, fiscal {rc['from_year']} to {rc['to_year']}", "",
                f"{len(rc['added'])} added, {len(rc['removed'])} removed, {len(rc['reworded'])} reworded, {rc['unchanged_count']} unchanged.", ""]
        out += [f"- Added: {h['heading']}" for h in rc["added"]] + [f"- Removed: {h['heading']}" for h in rc["removed"]] + [""]
    for section, change in brief.section_changes.items():
        title = "Risk factors" if section == "risk_factors" else "Management's discussion"
        out.append(f"- {title} wording changed {change['change_score'] * 100:.0f}% from fiscal {change['from_year']} to "
                   f"{change['to_year']}; rising terms: {', '.join(change['rising_terms'][:6])}")
    if brief.section_changes:
        out.append("")
    if brief.events:
        out += ["## Recent events (8-K)", ""]
        out += [f"- {e['date']}: {'; '.join(i['description'] for i in e['items']) or 'Filing'} ({e['url']})" for e in brief.events] + [""]
    if brief.insiders:
        i = brief.insiders
        out += ["## Insider filings (Form 4)", "", f"{i['filings_last_90_days']} in the last 90 days, {i['filings_last_365_days']} in the last year. "
                f"Of the latest {i['parsed']} read: {i['shares_bought']:,.0f} shares bought and {i['shares_sold']:,.0f} sold on the open market.", ""]
    if brief.notes:
        out += ["## Notes", ""] + [f"- {n}" for n in brief.notes] + [""]
    out.append("Sources: SEC EDGAR filings and XBRL data. Research support, not investment advice.")
    return "\n".join(out)

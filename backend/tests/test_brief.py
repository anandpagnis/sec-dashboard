import re
from datetime import date

import pytest

from agent.brief import brief_facts, brief_to_markdown, build_brief, parse_form4, recent_events

from .conftest import ACME
from .fakes import ScriptedChatModel, final_answer

FORM4 = """<?xml version="1.0"?><ownershipDocument>
<reportingOwner><reportingOwnerId><rptOwnerName>Doe Jane</rptOwnerName></reportingOwnerId></reportingOwner>
<nonDerivativeTable>
 <nonDerivativeTransaction><transactionCoding><transactionCode>S</transactionCode></transactionCoding>
  <transactionAmounts><transactionShares><value>1000</value></transactionShares></transactionAmounts></nonDerivativeTransaction>
 <nonDerivativeTransaction><transactionCoding><transactionCode>P</transactionCode></transactionCoding>
  <transactionAmounts><transactionShares><value>250</value></transactionShares></transactionAmounts></nonDerivativeTransaction>
 <nonDerivativeTransaction><transactionCoding><transactionCode>M</transactionCode></transactionCoding>
  <transactionAmounts><transactionShares><value>99</value></transactionShares></transactionAmounts></nonDerivativeTransaction>
</nonDerivativeTable></ownershipDocument>"""
TODAY = date(2026, 3, 15)


class FakeFrames:
    def __init__(self):
        self.requests = []

    async def get_frames(self, taxonomy, tag, unit, period):
        self.requests.append(period)
        if period != "CY2025":
            return {"data": [{"cik": "9990001", "entityName": "Acme", "val": 1.0, "accn": "x"}]}  # a thin, incomplete year
        values = [("9990001", 12.4e9), ("1", 50e9), ("2", 20e9), ("3", 13e9), ("4", 9e9), ("5", 1e9)]
        return {"data": [{"cik": c, "entityName": f"Company {c}", "val": v, "accn": "x"} for c, v in values]}


async def fake_fetch(url):
    return FORM4


async def test_brief_builds_every_section_without_the_model(sql_toolkit):
    brief = await build_brief(sql_toolkit, "acme", fetch=fake_fetch, frames_client=FakeFrames(), today=TODAY)
    assert brief.company == "ACME" and brief.name == "Acme Devices Inc."
    years = {r["fiscal_year"]: r for r in brief.trends}
    assert sorted(years) == [2021, 2022, 2023, 2024, 2025]
    assert years[2025]["revenue"] == 12_400_000_000
    assert years[2025]["gross_margin"] == pytest.approx(0.44)
    assert years[2025]["liabilities_to_equity"] == pytest.approx(1.25)
    assert years[2025]["revenue_growth_pct"] == pytest.approx((12400 - 11500) / 11500 * 100)
    assert years[2025]["revenue_source"] == {"accession": ACME[2025], "locator": "xbrl:us-gaap:Revenues:FY2025"}
    assert brief.quarters[0]["value"] == 3_100_000_000
    assert brief.size_rank["position"] == 4 and brief.size_rank["total"] == 6
    assert (brief.risk_changes["from_year"], brief.risk_changes["to_year"]) == (2024, 2025)  # against last year's 10-K
    assert len(brief.risk_changes["added"]) == 1 and "artificial intelligence" in brief.risk_changes["added"][0]["heading"]
    assert 0 < brief.section_changes["risk_factors"]["change_score"] < 1
    assert brief.events[0]["items"][0]["description"] == "Results of operations (earnings release)"
    assert brief.insiders["filings_last_90_days"] == 3
    assert brief.insiders["shares_bought"] == 250 * brief.insiders["parsed"]
    assert brief.summary is None and any("Tone needs" in n for n in brief.notes)


async def test_brief_summary_passes_the_citation_check(sql_toolkit):
    claim = {"text": "Revenue reached $12.4 billion in fiscal 2025.",
             "citations": [{"accession": ACME[2025], "section_or_tag": "xbrl:us-gaap:Revenues:FY2025", "value": 12_400_000_000}]}
    model = ScriptedChatModel(replies=[final_answer("Revenue reached $12.4 billion.", [claim])])
    brief = await build_brief(sql_toolkit, "ACME", model=model, today=TODAY)
    assert brief.summary_verification.passed and brief.summary.claims[0].text == claim["text"]
    assert "Revenue | 2025" not in brief_to_markdown(brief)  # sanity: table rows are formatted
    facts = str(model.calls[0][-1].content)
    assert "] FY2025 revenue: $12,400,000,000" in facts and "[F1]" in facts


def _fact_claims(facts: str, write) -> list[dict]:
    """One claim per figure fact, citing it by ID the way the prompt asks; write(shown) gives the claim's number."""
    found = re.findall(r"\[(F\d+)\] FY(\d{4}) ([a-z ]+): (\S+)", facts)
    return [{"text": f"In fiscal {year} the {label} was {write(shown)}.",
             "citations": [{"accession": "fact", "section_or_tag": key, "value": 0.123}]}  # a stray value is ignored
            for key, year, label, shown in found]


async def test_summary_cites_facts_by_id_and_may_round(sql_toolkit):
    """Live models shortened long XBRL tag names and wrote ratios as percents; citing an ID avoids both."""
    plain = await build_brief(sql_toolkit, "ACME", today=TODAY, sections=("core",))
    facts, sources = brief_facts(plain)
    assert sources["F1"]["locator"].startswith("xbrl:") and "%" in facts

    def rounded(shown: str) -> str:  # $12,400,000,000 -> $12.4 billion; 44.00% -> 44.0%; 1.25 stays
        if shown.startswith("$"):
            return f"${float(shown[1:].replace(',', '')) / 1e9:.1f} billion"
        return f"{float(shown[:-1]):.1f}%" if shown.endswith("%") else shown

    claims = _fact_claims(facts, rounded)
    model = ScriptedChatModel(replies=[final_answer("A summary of the figures.", claims)])
    brief = await build_brief(sql_toolkit, "ACME", model=model, today=TODAY, sections=("core",))
    assert brief.summary_verification.passed, brief.summary_verification.failures
    first = brief.summary.claims[0].citations[0]
    assert (first.accession, first.section_or_tag, first.value) == (sources["F1"]["accession"], sources["F1"]["locator"], None)


async def test_summary_with_a_wrong_number_still_fails(sql_toolkit):
    plain = await build_brief(sql_toolkit, "ACME", today=TODAY, sections=("core",))
    facts, _ = brief_facts(plain)
    claims = _fact_claims(facts, lambda shown: "$99.9 billion")
    model = ScriptedChatModel(replies=[final_answer("A summary of the figures.", claims)])
    brief = await build_brief(sql_toolkit, "ACME", model=model, today=TODAY, sections=("core",))
    assert not brief.summary_verification.passed and brief.summary.claims == []


async def test_brief_withholds_a_summary_that_fails_the_check(sql_toolkit):
    claim = {"text": "Revenue reached $99 billion.", "citations": [
        {"accession": ACME[2025], "section_or_tag": "xbrl:us-gaap:Revenues:FY2025", "value": 12_400_000_000}]}
    model = ScriptedChatModel(replies=[final_answer("Revenue reached $99 billion.", [claim])])
    brief = await build_brief(sql_toolkit, "ACME", model=model, today=TODAY)
    assert not brief.summary_verification.passed and brief.summary.claims == []
    assert brief.summary.summary.startswith("Summary withheld")


async def test_markdown_export(sql_toolkit):
    md = brief_to_markdown(await build_brief(sql_toolkit, "GLBX", today=TODAY))
    assert md.startswith("# Globex Industrial Corp. (GLBX)")
    assert "| 2025 | $22.1 billion | 5.0% |" in md and "## Risk factors, fiscal 2024 to 2025" in md
    assert "not investment advice" in md


def test_parse_form4_counts_open_market_trades_only():
    assert parse_form4(FORM4) == {"owner": "Doe Jane", "shares_bought": 250.0, "shares_sold": 1000.0}


def test_recent_events_keep_the_last_year():
    subs = {"filings": {"recent": {"form": ["8-K", "8-K", "10-K"], "filingDate": ["2026-01-02", "2024-01-02", "2025-11-01"],
                                   "accessionNumber": ["a-1", "a-2", "a-3"], "primaryDocument": ["x.htm", "y.htm", "z.htm"],
                                   "items": ["5.02,9.01", "8.01", ""]}}}
    events = recent_events(subs, "1", today=TODAY)
    assert len(events) == 1 and events[0]["items"] == [{"code": "5.02", "description": "Director or officer change, or pay arrangement"}]


async def test_size_rank_uses_the_fuller_year_and_reuses_stored_frames(sql_toolkit):
    frames = FakeFrames()
    first = await build_brief(sql_toolkit, "ACME", frames_client=frames, today=TODAY)
    assert first.size_rank["period"] == "CY2025" and first.size_rank["total"] == 6
    asked = len(frames.requests)
    await build_brief(sql_toolkit, "ACME", frames_client=frames, today=TODAY)
    assert len(frames.requests) == asked  # second brief reads frames from the database


async def test_brief_is_anchored_to_the_opened_filing(sql_toolkit):
    brief = await build_brief(sql_toolkit, "ACME", fiscal_year=2024, today=TODAY)
    assert brief.trends[-1]["fiscal_year"] == 2024
    assert (brief.risk_changes["from_year"], brief.risk_changes["to_year"]) == (2023, 2024)


async def test_sections_can_be_requested_separately(sql_toolkit, sql_store):
    core = await build_brief(sql_toolkit, "ACME", sections=("core",), today=TODAY)
    assert core.trends and core.risk_changes is None and core.events == []
    calls_before = list(sql_store.inner.calls)
    rest = await build_brief(sql_toolkit, "ACME", sections=("changes", "activity"), today=TODAY)
    assert rest.trends == [] and rest.risk_changes and rest.events
    assert not any(c[0] == "facts" for c in sql_store.inner.calls[len(calls_before):])  # figures were not fetched again

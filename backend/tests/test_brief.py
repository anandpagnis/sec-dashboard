from datetime import date

import pytest

from agent.brief import brief_to_markdown, build_brief, parse_form4, recent_events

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
    assert len(brief.risk_changes["added"]) == 2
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
    assert "FY2025:" in facts and "xbrl:us-gaap:Revenues:FY2025" in facts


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
    assert "| 2025 | $22.1 billion | 5.0% |" in md and "## Risk factors, fiscal 2023 to 2025" in md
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

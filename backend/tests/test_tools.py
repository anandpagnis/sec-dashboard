import json

import pytest

from agent.schemas import Operand
from agent.toolkit import ToolInputError, extract_risk_headings
from agent.tools import TOOL_NAMES, build_tools

from .conftest import ACME, GLBX


async def test_search_filing_returns_sourced_passages(toolkit):
    out = await toolkit.search_filing("ACME", "gross margin percentage", fiscal_year=2025, section="mda")
    assert out.result.passages, "expected at least one passage"
    for passage, evidence in zip(out.result.passages, out.evidence):
        assert passage.accession == ACME[2025]
        assert passage.locator.startswith("mda:L")
        assert evidence.locator == passage.locator and evidence.text == passage.text
    assert any("Gross margin percentage was 44.0% in 2025" in p.text for p in out.result.passages)


async def test_search_filing_defaults_to_latest_year(toolkit):
    out = await toolkit.search_filing("GLBX", "cybersecurity")
    assert out.result.fiscal_year == 2025 and out.result.accession == GLBX[2025]


async def test_search_filing_rejects_unknown_section_and_year(toolkit):
    with pytest.raises(ToolInputError, match="Unknown section"):
        await toolkit.search_filing("ACME", "x", 2025, section="footnotes")
    with pytest.raises(ToolInputError, match="Available years"):
        await toolkit.search_filing("ACME", "x", 2019)


async def test_get_financial_statement(toolkit):
    out = await toolkit.get_financial_statement("ACME", "income statement", 2025)
    result = out.result
    assert result.locator == "financial_tables:T1" and result.unit_hint == "millions"
    net_sales = next(item for item in result.line_items if item.label == "Net sales")
    assert net_sales.values == [12400, 11500, 10000]
    assert 5456 in out.evidence[0].values


async def test_get_financial_statement_missing_table(toolkit):
    with pytest.raises(ToolInputError, match="Available tables"):
        await toolkit.get_financial_statement("ACME", "cash_flow", 2025)


async def test_get_xbrl_metric_ignores_quarterly_values(toolkit):
    out = await toolkit.get_xbrl_metric("ACME", "us-gaap:Revenues", 2025)
    m = out.result
    assert m.value == 12_400_000_000 and m.form == "10-K" and m.accession == ACME[2025]
    assert m.locator == "xbrl:us-gaap:Revenues:FY2025"


async def test_get_xbrl_metric_resolves_friendly_names(toolkit):
    out = await toolkit.get_xbrl_metric("GLBX", "revenue", 2024)
    assert out.result.tag == "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
    assert out.result.value == 21_000_000_000
    assert out.result.end == "2024-06-30"


async def test_get_xbrl_metric_unknown_tag_suggests_names(toolkit):
    with pytest.raises(ToolInputError, match="Friendly names"):
        await toolkit.get_xbrl_metric("ACME", "Goodwill", 2025)


async def test_compute_ratio_records_inputs(toolkit):
    num = Operand(value=6_500_000_000, accession=ACME[2025], locator="xbrl:us-gaap:Liabilities:FY2025")
    den = Operand(value=5_200_000_000, accession=ACME[2025], locator="xbrl:us-gaap:StockholdersEquity:FY2025")
    out = await toolkit.compute_ratio(num, den, "debt-to-equity")
    assert out.result.value == pytest.approx(1.25)
    assert out.result.locator.startswith("computed:ratio:")
    assert out.evidence[0].inputs == [num, den]


async def test_compute_ratio_rejects_zero(toolkit):
    zero = Operand(value=0, accession="a", locator="b")
    with pytest.raises(ToolInputError):
        await toolkit.compute_ratio(zero, zero)


async def test_compare_periods_ratio(toolkit):
    out = await toolkit.compare_periods("ACME", "gross_profit", [2025, 2023, 2024], denominator="revenue")
    r = out.result
    assert [p.fiscal_year for p in r.periods] == [2023, 2024, 2025]
    assert [round(p.value, 4) for p in r.periods] == [0.40, 0.42, 0.44]
    overall = r.changes[-1]
    assert (overall.from_year, overall.to_year) == (2023, 2025)
    assert overall.points_change == pytest.approx(4.0)
    assert out.evidence[-1].kind == "computed" and len(out.evidence[-1].inputs) == 6


async def test_compare_periods_plain_metric(toolkit):
    out = await toolkit.compare_periods("GLBX", "revenue", [2024, 2025])
    change = out.result.changes[0]
    assert change.abs_change == 1_050_000_000 and change.pct_change == pytest.approx(5.0)
    assert change.points_change is None


async def test_compare_periods_reports_missing_years(toolkit):
    with pytest.raises(ToolInputError, match="2019"):
        await toolkit.compare_periods("ACME", "revenue", [2019, 2025])


async def test_compare_risk_factors(toolkit):
    out = await toolkit.compare_risk_factors("ACME", 2023, 2025)
    added = [h.heading for h in out.result.added]
    removed = [h.heading for h in out.result.removed]
    assert len(added) == 2 and any("tariffs" in h for h in added) and any("artificial intelligence" in h for h in added)
    assert len(removed) == 1 and "enterprise resource planning" in removed[0]
    # The reworded "economic conditions" heading counts as the same risk.
    assert out.result.unchanged_count == 3
    assert all(h.accession == ACME[2025] for h in out.result.added)


def test_extract_risk_headings_skips_category_titles():
    text = "Macroeconomic and Industry Risks\n\nA heading that is long enough to count as a risk.\n" + "x" * 400
    assert extract_risk_headings(text) == [("A heading that is long enough to count as a risk.", 3)]


async def test_langchain_tools_return_content_and_evidence(toolkit):
    tools = {t.name: t for t in build_tools(toolkit)}
    assert tuple(tools) == TOOL_NAMES
    call = {"name": "get_xbrl_metric", "args": {"company": "ACME", "tag": "gross_profit", "fiscal_year": 2024},
            "id": "1", "type": "tool_call"}
    message = await tools["get_xbrl_metric"].ainvoke(call)
    assert json.loads(message.content)["value"] == 4_830_000_000
    assert message.artifact["evidence"][0]["locator"] == "xbrl:us-gaap:GrossProfit:FY2024"


async def test_langchain_tools_turn_bad_input_into_error_text(toolkit):
    tool = {t.name: t for t in build_tools(toolkit)}["get_xbrl_metric"]
    call = {"name": "get_xbrl_metric", "args": {"company": "NOPE", "tag": "revenue", "fiscal_year": 2024},
            "id": "1", "type": "tool_call"}
    message = await tool.ainvoke(call)
    assert message.content.startswith("Error:") and message.artifact["evidence"] == []


async def test_compute_ratio_tool_accepts_nested_inputs(toolkit):
    tool = {t.name: t for t in build_tools(toolkit)}["compute_ratio"]
    args = {"numerator": {"value": 3, "accession": "a", "locator": "x"},
            "denominator": {"value": 4, "accession": "a", "locator": "y"}, "label": "test"}
    message = await tool.ainvoke({"name": "compute_ratio", "args": args, "id": "1", "type": "tool_call"})
    assert json.loads(message.content)["value"] == 0.75

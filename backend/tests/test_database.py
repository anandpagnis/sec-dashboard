import json

import pytest

from agent.toolkit import ToolInputError
from agent.tools import build_tools
from db import Database

from .conftest import ACME, GLBX

CASES = [("ACME", "revenue", 2025), ("ACME", "us-gaap:GrossProfit", 2023), ("ACME", "total_liabilities", 2024),
         ("GLBX", "revenue", 2024), ("GLBX", "stockholders_equity", 2025), ("GLBX", "net_income", 2021)]


@pytest.mark.parametrize("company,tag,year", CASES)
async def test_sql_answers_match_python_answers(toolkit, sql_toolkit, company, tag, year):
    from_json = (await toolkit.get_xbrl_metric(company, tag, year)).result
    from_sql = (await sql_toolkit.get_xbrl_metric(company, tag, year)).result
    assert from_sql == from_json


async def test_sql_comparisons_match(toolkit, sql_toolkit):
    args = ("ACME", "gross_profit", [2023, 2024, 2025], "revenue")
    assert (await sql_toolkit.compare_periods(*args)).result == (await toolkit.compare_periods(*args)).result


async def test_sql_errors_match(toolkit, sql_toolkit):
    for kit in (toolkit, sql_toolkit):
        with pytest.raises(ToolInputError, match="Friendly names"):
            await kit.get_xbrl_metric("ACME", "Goodwill", 2025)
        with pytest.raises(ToolInputError, match="no annual 10-K value"):
            await kit.get_xbrl_metric("ACME", "revenue", 2019)


async def test_second_look_at_a_company_makes_no_requests(sql_store, sql_toolkit):
    await sql_toolkit.get_xbrl_metric("ACME", "revenue", 2025)
    await sql_toolkit.search_filing("ACME", "gross margin", 2025)
    first = list(sql_store.inner.calls)
    assert ("facts", "ACME") in first and ("filing", "ACME", 2025) in first
    await sql_toolkit.get_xbrl_metric("ACME", "revenue", 2024)
    await sql_toolkit.search_filing("ACME", "risk factors", 2025)
    await sql_toolkit.get_xbrl_metric("ACME", "revenue", 2025)
    assert sql_store.inner.calls == first
    assert sql_store.hits >= 3


async def test_filings_survive_a_restart(sql_store, database):
    from agent.store import SQLiteFilingStore
    from tests.conftest import FIXTURES, CountingStore

    filing = await sql_store.get_filing("GLBX", 2024)
    fresh = SQLiteFilingStore(CountingStore(FIXTURES), Database(database.path))
    assert (await fresh.get_filing("GLBX", 2024)) == filing and fresh.inner.calls == []


def test_migrations_apply_once(database):
    assert database.migrate() == []
    with database.connect() as conn:
        versions = [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version")]
    assert versions == ["001_init", "002_annual_facts_view"]


def test_import_is_idempotent(database):
    facts = json.load(open("tests/fixtures/data/ACME/companyfacts.json"))
    assert database.load_facts("9990001", "ACME", facts) > 0
    assert database.load_facts("9990001", "ACME", facts) == 0


async def test_yearly_series_uses_lag_for_changes(sql_store, database):
    await sql_store.ensure_facts("GLBX")
    series = database.yearly_series("GLBX", "us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax", "USD", 2023, 2025)
    assert [r["fiscal_year"] for r in series] == [2023, 2024, 2025]
    assert series[0]["change"] is None and series[2]["pct_change"] == pytest.approx(5.0)
    assert series[2]["accession"] == GLBX[2025]


async def test_query_tool_returns_citable_rows(sql_toolkit):
    tool = {t.name: t for t in build_tools(sql_toolkit)}["query_financial_database"]
    sql = ("SELECT company, fiscal_year, value, accession, locator FROM annual_facts "
           "WHERE tag = 'StockholdersEquity' AND company = 'ACME' AND fiscal_year >= 2024 ORDER BY fiscal_year")
    message = await tool.ainvoke({"name": tool.name, "args": {"companies": ["ACME"], "sql": sql}, "id": "1", "type": "tool_call"})
    body = json.loads(message.content)
    assert [r["value"] for r in body["rows"]] == [4_500_000_000, 5_200_000_000] and body["citable"]
    evidence = message.artifact["evidence"]
    assert evidence[1]["locator"] == "xbrl:us-gaap:StockholdersEquity:FY2025" and evidence[1]["accession"] == ACME[2025]


@pytest.mark.parametrize("sql", ["DELETE FROM facts", "SELECT payload FROM filings", "SELECT 1; DROP TABLE facts",
                                 "PRAGMA table_info(facts)", "SELECT * FROM sqlite_master",
                                 "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT count(*) FROM n"])
async def test_query_tool_rejects_unsafe_or_runaway_queries(sql_toolkit, sql):
    with pytest.raises(ToolInputError):
        await sql_toolkit.query_database(["ACME"], sql)


def test_query_tool_only_with_the_database(toolkit, sql_toolkit):
    assert "query_financial_database" not in {t.name for t in build_tools(toolkit)}
    assert "query_financial_database" in {t.name for t in build_tools(sql_toolkit)}


def test_long_queries_are_stopped(database):
    facts = json.load(open("tests/fixtures/data/ACME/companyfacts.json"))
    database.load_facts("9990001", "ACME", facts)
    with pytest.raises(ValueError, match="interrupted"):
        database.run_readonly_query("SELECT count(*) FROM facts a, facts b, facts c, facts d", timeout_seconds=0.05)


def test_queries_with_common_table_expressions_are_allowed(database):
    database.load_facts("9990001", "ACME", json.load(open("tests/fixtures/data/ACME/companyfacts.json")))
    _, rows = database.run_readonly_query(
        "WITH revenue AS (SELECT fiscal_year, value FROM annual_facts WHERE tag = 'Revenues') "
        "SELECT * FROM revenue WHERE fiscal_year >= 2024 ORDER BY fiscal_year")
    assert [r["value"] for r in rows] == [11_500_000_000, 12_400_000_000]

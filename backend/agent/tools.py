"""LangChain tools wrapping ``FilingToolkit``.

Each tool returns ``(content, artifact)``: the content is compact JSON for the model, and
the artifact carries the evidence list the verify step checks against. Bad input and
missing data come back as an error message, so the model can correct itself.
"""

import json
from collections.abc import Awaitable
from typing import Optional

from langchain_core.tools import BaseTool, tool

from .schemas import Operand
from .store import FilingNotFound, SQLiteFilingStore
from .toolkit import FilingToolkit, ToolInputError, ToolOutput

TOOL_NAMES = (
    "search_filing",
    "get_financial_statement",
    "get_xbrl_metric",
    "compute_ratio",
    "compare_periods",
    "compare_risk_factors",
)


async def _run(name: str, call: Awaitable[ToolOutput]) -> tuple[str, dict]:
    try:
        out = await call
    except (ToolInputError, FilingNotFound) as exc:
        return f"Error: {exc}", {"tool": name, "evidence": [], "error": str(exc)}
    content = json.dumps(out.result.model_dump(mode="json", exclude_none=True), separators=(",", ":"))
    return content, {"tool": name, "evidence": [e.model_dump(mode="json") for e in out.evidence]}


def build_tools(toolkit: FilingToolkit, extra: Optional[list[BaseTool]] = None) -> list[BaseTool]:
    # Short descriptions on purpose: every word is re-sent with each model call.
    @tool(response_format="content_and_artifact")
    async def search_filing(
        company: str, question: str, fiscal_year: Optional[int] = None, section: Optional[str] = None
    ) -> tuple[str, dict]:
        """Search a company's 10-K for passages. section: business, risk_factors, mda, quantitative,
        financials or financial_tables. fiscal_year defaults to the latest."""
        return await _run("search_filing", toolkit.search_filing(company, question, fiscal_year, section))

    @tool(response_format="content_and_artifact")
    async def get_financial_statement(
        company: str, statement: str, fiscal_year: Optional[int] = None, rows: Optional[list[str]] = None
    ) -> tuple[str, dict]:
        """Statement table from a 10-K. statement: income, balance or cash_flow. rows: optional row
        names to keep, for example ["net sales", "net income"]."""
        return await _run("get_financial_statement", toolkit.get_financial_statement(company, statement, fiscal_year, rows))

    @tool(response_format="content_and_artifact")
    async def get_xbrl_metric(company: str, tag: str, fiscal_year: int) -> tuple[str, dict]:
        """One annual reported value. tag: an XBRL tag or revenue, gross_profit, operating_income, net_income,
        total_assets, total_liabilities, stockholders_equity, long_term_debt, cash, operating_cash_flow."""
        return await _run("get_xbrl_metric", toolkit.get_xbrl_metric(company, tag, fiscal_year))

    @tool(response_format="content_and_artifact")
    async def compute_ratio(numerator: Operand, denominator: Operand, label: str = "ratio") -> tuple[str, dict]:
        """Divide two values from tool results (pass value, accession and locator as returned). Returns a fraction."""
        return await _run("compute_ratio", toolkit.compute_ratio(numerator, denominator, label))

    @tool(response_format="content_and_artifact")
    async def compare_periods(
        company: str, metric: str, periods: list[int], denominator: Optional[str] = None
    ) -> tuple[str, dict]:
        """A metric, or metric divided by denominator (gross margin: gross_profit / revenue), across fiscal
        years, with absolute, percent and percentage point changes."""
        return await _run("compare_periods", toolkit.compare_periods(company, metric, periods, denominator))

    @tool(response_format="content_and_artifact")
    async def compare_risk_factors(company: str, from_year: int, to_year: int) -> tuple[str, dict]:
        """Risk factors added, removed or reworded between two 10-K filings."""
        return await _run("compare_risk_factors", toolkit.compare_risk_factors(company, from_year, to_year))

    @tool(response_format="content_and_artifact")
    async def query_financial_database(companies: list[str], sql: str) -> tuple[str, dict]:
        """Run one read-only SELECT over the view annual_facts(company, taxonomy, tag, unit, fiscal_year,
        period_start, period_end, value, accession, form, filed, locator): each company's latest annual
        reported values. companies: tickers to load first. Select accession, locator and value so rows can
        be cited. Tags are XBRL names such as Revenues, GrossProfit, NetIncomeLoss, Liabilities,
        StockholdersEquity. Example: SELECT company, fiscal_year, value, accession, locator FROM annual_facts
        WHERE tag = 'NetIncomeLoss' AND company IN ('AAPL', 'MSFT') ORDER BY company, fiscal_year"""
        return await _run("query_financial_database", toolkit.query_database(companies, sql))

    tools = [search_filing, get_financial_statement, get_xbrl_metric, compute_ratio, compare_periods, compare_risk_factors]
    if isinstance(toolkit.store, SQLiteFilingStore):
        tools.append(query_financial_database)
    return tools + (extra or [])

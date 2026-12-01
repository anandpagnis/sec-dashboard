"""LangChain tools wrapping ``FilingToolkit``.

Each tool returns ``(content, artifact)``: the content is compact JSON for the model, and
the artifact carries the evidence list the verify step checks against. Bad input and
missing data come back as an error message, so the model can correct itself.
"""

import json
from typing import Awaitable, Optional

from langchain_core.tools import BaseTool, tool

from .schemas import Operand
from .store import FilingNotFound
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


def build_tools(toolkit: FilingToolkit) -> list[BaseTool]:
    @tool(response_format="content_and_artifact")
    async def search_filing(
        company: str, question: str, fiscal_year: Optional[int] = None, section: Optional[str] = None
    ) -> tuple[str, dict]:
        """Search one company's 10-K for passages relevant to a question.

        Args:
            company: Ticker symbol, for example "AAPL".
            question: What to look for, in plain words.
            fiscal_year: Fiscal year of the 10-K (the year the reporting period ends). Defaults to the latest.
            section: Optional filter: business, risk_factors, mda, quantitative, financials or financial_tables.

        Returns passages, each with accession number, section, locator and text.
        """
        return await _run("search_filing", toolkit.search_filing(company, question, fiscal_year, section))

    @tool(response_format="content_and_artifact")
    async def get_financial_statement(company: str, statement: str, fiscal_year: Optional[int] = None) -> tuple[str, dict]:
        """Get a financial statement table from a company's 10-K.

        Args:
            company: Ticker symbol.
            statement: "income", "balance" or "cash_flow".
            fiscal_year: Fiscal year of the 10-K. Defaults to the latest.

        Returns line items with their cell text and parsed values, plus the table's locator and unit hint.
        """
        return await _run("get_financial_statement", toolkit.get_financial_statement(company, statement, fiscal_year))

    @tool(response_format="content_and_artifact")
    async def get_xbrl_metric(company: str, tag: str, fiscal_year: int) -> tuple[str, dict]:
        """Get one annual value a company reported in XBRL.

        Args:
            company: Ticker symbol.
            tag: An XBRL tag such as "us-gaap:GrossProfit", or a friendly name: revenue, cost_of_revenue,
                gross_profit, operating_income, net_income, total_assets, total_liabilities,
                stockholders_equity, long_term_debt, cash, operating_cash_flow, research_and_development, eps_diluted.
            fiscal_year: The year the fiscal period ends.

        Returns value, unit, period dates, the tag used and the accession number of the source filing.
        """
        return await _run("get_xbrl_metric", toolkit.get_xbrl_metric(company, tag, fiscal_year))

    @tool(response_format="content_and_artifact")
    async def compute_ratio(numerator: Operand, denominator: Operand, label: str = "ratio") -> tuple[str, dict]:
        """Divide two sourced values. Use this instead of doing arithmetic yourself.

        Args:
            numerator: The value with the accession number and locator of the tool result it came from.
            denominator: The value with the accession number and locator of the tool result it came from.
            label: What the ratio is, for example "debt-to-equity FY2025".

        Returns the ratio (as a fraction, not a percent), the formula and the inputs.
        """
        return await _run("compute_ratio", toolkit.compute_ratio(numerator, denominator, label))

    @tool(response_format="content_and_artifact")
    async def compare_periods(
        company: str, metric: str, periods: list[int], denominator: Optional[str] = None
    ) -> tuple[str, dict]:
        """Compare an XBRL metric, or a ratio of two metrics, across fiscal years.

        Args:
            company: Ticker symbol.
            metric: XBRL tag or friendly name (see get_xbrl_metric).
            periods: Fiscal years to compare, for example [2023, 2024, 2025].
            denominator: Optional second tag. When given, the metric compared is metric / denominator,
                for example metric "gross_profit" with denominator "revenue" gives gross margin.

        Returns the value per year with sources, and absolute, percent and (for ratios) percentage point changes.
        """
        return await _run("compare_periods", toolkit.compare_periods(company, metric, periods, denominator))

    @tool(response_format="content_and_artifact")
    async def compare_risk_factors(company: str, from_year: int, to_year: int) -> tuple[str, dict]:
        """List risk factor headings added or removed between two of a company's 10-K filings.

        Args:
            company: Ticker symbol.
            from_year: The earlier fiscal year.
            to_year: The later fiscal year.

        Returns the added and removed headings, each with its accession number and locator.
        """
        return await _run("compare_risk_factors", toolkit.compare_risk_factors(company, from_year, to_year))

    return [search_filing, get_financial_statement, get_xbrl_metric, compute_ratio, compare_periods, compare_risk_factors]

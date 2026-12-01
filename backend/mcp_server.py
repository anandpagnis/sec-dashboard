"""Read-only MCP server exposing the agent's filing tools over stdio.

Run from backend/:   python mcp_server.py
Set AGENT_FIXTURES_DIR to serve the saved test filings instead of live SEC data.
See the README for Claude Desktop and Cursor configuration.
"""

import os
from pathlib import Path
from typing import Optional

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from agent.schemas import Operand
from agent.store import FixtureFilingStore, SECFilingStore
from agent.toolkit import FilingToolkit, ToolOutput

mcp = FastMCP("sec-filings")
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=True)
_toolkit: Optional[FilingToolkit] = None


def get_toolkit() -> FilingToolkit:
    global _toolkit
    if _toolkit is None:
        fixtures = os.getenv("AGENT_FIXTURES_DIR")
        _toolkit = FilingToolkit(FixtureFilingStore(Path(fixtures)) if fixtures else SECFilingStore())
    return _toolkit


def set_toolkit(toolkit: FilingToolkit) -> None:
    global _toolkit
    _toolkit = toolkit


def _result(out: ToolOutput) -> dict:
    return out.result.model_dump(mode="json", exclude_none=True)


@mcp.tool(annotations=READ_ONLY)
async def search_filing(company: str, question: str, fiscal_year: Optional[int] = None, section: Optional[str] = None) -> dict:
    """Search one company's 10-K for passages relevant to a question. Section is optional:
    business, risk_factors, mda, quantitative, financials or financial_tables. Each passage
    comes with its accession number and locator."""
    return _result(await get_toolkit().search_filing(company, question, fiscal_year, section))


@mcp.tool(annotations=READ_ONLY)
async def get_financial_statement(company: str, statement: str, fiscal_year: Optional[int] = None) -> dict:
    """Get the income, balance or cash_flow statement table from a company's 10-K, with its locator."""
    return _result(await get_toolkit().get_financial_statement(company, statement, fiscal_year))


@mcp.tool(annotations=READ_ONLY)
async def get_xbrl_metric(company: str, tag: str, fiscal_year: int) -> dict:
    """Get one annual XBRL value (for example us-gaap:GrossProfit, or a friendly name such as revenue,
    gross_profit, total_liabilities or stockholders_equity) with the accession number of the source filing."""
    return _result(await get_toolkit().get_xbrl_metric(company, tag, fiscal_year))


@mcp.tool(annotations=READ_ONLY)
async def compute_ratio(numerator: Operand, denominator: Operand, label: str = "ratio") -> dict:
    """Divide two sourced values. Returns the ratio as a fraction, the formula and the inputs."""
    return _result(await get_toolkit().compute_ratio(numerator, denominator, label))


@mcp.tool(annotations=READ_ONLY)
async def compare_periods(company: str, metric: str, periods: list[int], denominator: Optional[str] = None) -> dict:
    """Compare an XBRL metric, or metric divided by denominator, across fiscal years, with absolute,
    percent and percentage point changes."""
    return _result(await get_toolkit().compare_periods(company, metric, periods, denominator))


@mcp.tool(annotations=READ_ONLY)
async def compare_risk_factors(company: str, from_year: int, to_year: int) -> dict:
    """List risk factor headings added or removed between two of a company's 10-K filings."""
    return _result(await get_toolkit().compare_risk_factors(company, from_year, to_year))


if __name__ == "__main__":
    mcp.run()  # stdio transport

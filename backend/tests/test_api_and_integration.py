"""Web API endpoints, error format and request IDs; plus an end-to-end test that replays saved SEC
responses through the real routes, parser, SQLite store and tools, with no network."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

import deps
from agent.algorithms import TokenBucket
from agent.service import AgentService
from agent.store import SECFilingStore, SQLiteFilingStore
from agent.toolkit import FilingToolkit
from app import app
from db import Database
from routes import companies, filings
from routes.agent import get_agent_service
from sec_client import SECClient

from .conftest import ACME, FIXTURES
from .fakes import ScriptedChatModel, calls, final_answer, tool_call


@pytest.fixture
def client(sql_toolkit):
    app.dependency_overrides[companies.toolkit] = lambda: sql_toolkit
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_metrics_endpoint(client):
    body = client.get("/api/companies/ACME/metrics", params={"metric": "gross_profit", "denominator": "revenue",
                                                              "years": "2023,2025"}).json()
    assert [round(p["value"], 2) for p in body["periods"]] == [0.40, 0.44]


def test_metrics_endpoint_defaults_to_latest_three_years(client):
    body = client.get("/api/companies/GLBX/metrics", params={"metric": "revenue"}).json()
    assert [p["fiscal_year"] for p in body["periods"]] == [2023, 2024, 2025]


def test_risk_changes_and_section_change(client):
    risks = client.get("/api/companies/ACME/risk-changes").json()
    assert (risks["from_year"], risks["to_year"]) == (2023, 2025) and len(risks["added"]) == 2
    change = client.get("/api/companies/ACME/section-change", params={"section": "risk_factors"}).json()
    assert (change["from_year"], change["to_year"]) == (2024, 2025) and 0 < change["change_score"] < 1


def test_facts_are_paginated(client):
    first = client.get("/api/companies/ACME/facts", params={"tag": "Revenues", "limit": 4}).json()
    assert len(first["items"]) == 4 and first["next_offset"] == 4 and first["total"] > 4
    last = client.get("/api/companies/ACME/facts", params={"tag": "Revenues", "limit": 4, "offset": first["total"] - 1}).json()
    assert len(last["items"]) == 1 and last["next_offset"] is None


class OfflineSECClient:
    """Stands in for the SEC client so the brief makes no network requests."""

    async def get_frames(self, *args, **kwargs):
        return None

    async def _get(self, url, **kwargs):
        raise httpx.ConnectError("no network in tests")


def test_brief_endpoints(client, monkeypatch):
    monkeypatch.setattr(filings, "sec", OfflineSECClient())
    brief = client.get("/api/companies/ACME/brief").json()
    assert brief["company"] == "ACME" and brief["trends"][-1]["fiscal_year"] == 2025
    md = client.get("/api/companies/ACME/brief.md")
    assert md.headers["content-type"].startswith("text/markdown") and md.text.startswith("# Acme Devices Inc.")


def test_errors_share_one_format_and_carry_the_request_id(client):
    bad = client.get("/api/companies/ACME/metrics", params={"metric": "revenue", "years": "twenty"},
                     headers={"X-Request-ID": "req-123"})
    assert bad.status_code == 400 and bad.headers["X-Request-ID"] == "req-123"
    assert bad.json()["error"] == {"code": "bad_request", "message": bad.json()["detail"], "request_id": "req-123"}
    missing = client.get("/api/companies/NOPE/risk-changes")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"
    invalid = client.get("/api/companies/ACME/facts", params={"limit": 0})
    assert invalid.status_code == 422 and invalid.json()["error"]["code"] == "validation_error"


def test_every_response_gets_a_request_id(client):
    assert len(client.get("/").headers["X-Request-ID"]) == 12


def test_health_reports_model_database_and_cache(monkeypatch):
    monkeypatch.setenv("AGENT_FIXTURES_DIR", str(FIXTURES))
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")  # nothing listens here
    deps.reset()
    try:
        body = TestClient(app).get("/health").json()
    finally:
        deps.reset()
    assert body["status"] == "healthy" and body["model"]["reachable"] is False
    assert body["database"]["size_bytes"] > 0 and "hit_rate" in body["cache"]


def test_agent_endpoint_plan_mode_with_resume(store, rag):
    replies = [
        calls(tool_call("ResearchPlan", steps=[{"action": "metric_trend", "company": "ACMEE", "metric": "revenue", "years": [2024, 2025]}])),
        final_answer("Net sales were $12.4 billion in 2025.", [{"text": "Net sales were $12.4 billion in 2025.", "citations": [
            {"accession": ACME[2025], "section_or_tag": "xbrl:us-gaap:Revenues:FY2025", "value": 12_400_000_000}]}]),
    ]
    service = AgentService(ScriptedChatModel(replies=replies), store, rag=rag, default_mode="plan")
    app.dependency_overrides[get_agent_service] = lambda: service
    try:
        client = TestClient(app)
        first = [json.loads(l) for l in client.post("/api/agent/ask", json={"question": "ACMEE revenue?", "thread_id": "p1"}).text.splitlines()]
        assert first[-1]["type"] == "needs_input" and first[-1]["options"] == ["ACME"]
        assert client.post("/api/agent/ask", json={"resume": "ACME"}).status_code == 400  # needs the thread
        second = [json.loads(l) for l in client.post("/api/agent/ask", json={"resume": "ACME", "thread_id": "p1"}).text.splitlines()]
    finally:
        app.dependency_overrides.clear()
    assert second[-1]["type"] == "final" and second[-1]["result"]["status"] == "answered"
    assert "progress" in [e["type"] for e in second]


# ---------------------------------------------------------------------------
# End to end with replayed SEC responses
# ---------------------------------------------------------------------------

def _ten_k_html(filing: dict) -> str:
    def paragraphs(text):
        return "".join(f"<p>{line}</p>" for line in text.split("\n") if line.strip())

    table = filing["financial_tables"][0]
    rows = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in table["rows"])
    return (
        "<html><body><p>Item 1. Business</p>" + paragraphs(filing["business"])
        + "<p>Item 1A. Risk Factors</p>" + paragraphs(filing["risk_factors"])
        + "<p>Item 1B. Unresolved Staff Comments</p><p>None.</p>"
        + "<p>Item 7. Management’s Discussion and Analysis of Financial Condition and Results of Operations</p>"
        + paragraphs(filing["mda"])
        + "<p>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</p>" + paragraphs(filing["quantitative"])
        + "<p>Item 8. Financial Statements and Supplementary Data</p><p>CONSOLIDATED STATEMENTS OF OPERATIONS (in millions)</p>"
        + f"<table>{rows}</table>" + paragraphs(filing["financials"]) + "<p>Item 9. Changes in Accountants</p><p>None.</p>"
        + "</body></html>"
    )


@pytest.fixture
def replayed_sec(monkeypatch):
    saved = {y: json.loads((FIXTURES / "ACME" / f"{y}.json").read_text()) for y in (2023, 2024, 2025)}
    facts = (FIXTURES / "ACME" / "companyfacts.json").read_text()
    recent = {"form": [], "filingDate": [], "reportDate": [], "accessionNumber": [], "primaryDocument": [],
              "primaryDocDescription": [], "size": []}
    for y, f in saved.items():
        for key, value in (("form", "10-K"), ("filingDate", f["filing_date"]), ("reportDate", f["report_date"]),
                           ("accessionNumber", f["accession_number"]), ("primaryDocument", f"acme-{y}.htm"),
                           ("primaryDocDescription", "10-K"), ("size", 1000)):
            recent[key].append(value)
    submissions = {"cik": "0009990001", "name": "Acme Devices Inc.", "tickers": ["ACME"], "exchanges": ["Nasdaq"],
                   "sicDescription": "Electronic Computers", "fiscalYearEnd": "1231", "filings": {"recent": recent, "files": []}}
    served = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        served.append(url)
        if url.endswith("/files/company_tickers.json"):
            return httpx.Response(200, json={"0": {"cik_str": 9990001, "ticker": "ACME", "title": "Acme Devices Inc."}})
        if url.endswith("/submissions/CIK0009990001.json"):
            return httpx.Response(200, json=submissions)
        if url.endswith("/api/xbrl/companyfacts/CIK0009990001.json"):
            return httpx.Response(200, text=facts, headers={"content-type": "application/json"})
        for y, f in saved.items():
            if url.endswith(f"/{f['accession_number'].replace('-', '')}/acme-{y}.htm"):
                return httpx.Response(200, text=_ten_k_html(f))
        return httpx.Response(404)

    sec = SECClient(transport=httpx.MockTransport(handler), limiter=TokenBucket(rate=1000), backoff_seconds=0)
    monkeypatch.setattr(filings, "sec", sec)
    monkeypatch.setattr(filings, "_ticker_map", {})
    return served


async def test_end_to_end_from_sec_responses_to_tools(replayed_sec, rag, tmp_path):
    kit = FilingToolkit(SQLiteFilingStore(SECFilingStore(), Database(tmp_path / "e2e.db")), rag)
    revenue = (await kit.get_xbrl_metric("ACME", "revenue", 2025)).result
    assert revenue.value == 12_400_000_000 and revenue.accession == ACME[2025]
    passages = (await kit.search_filing("ACME", "gross margin percentage", 2025, section="mda")).result.passages
    assert any("Gross margin percentage was 44.0% in 2025" in p.text for p in passages)
    diff = (await kit.compare_risk_factors("ACME", 2023, 2025)).result
    assert len(diff.added) == 2 and len(diff.removed) == 1
    statement = (await kit.get_financial_statement("ACME", "income", 2025, rows=["net sales"])).result
    assert [li.label for li in statement.line_items] == ["Years ended December 31", "Net sales"]

    requests_so_far = len(replayed_sec)
    fresh = FilingToolkit(SQLiteFilingStore(SECFilingStore(), Database(tmp_path / "e2e.db")), rag)
    await fresh.get_xbrl_metric("ACME", "net_income", 2024)
    await fresh.search_filing("ACME", "competition", 2025)
    assert len(replayed_sec) == requests_so_far  # a new process reads everything from the database


def test_brief_sections_and_year_through_the_api(client, monkeypatch):
    monkeypatch.setattr(filings, "sec", OfflineSECClient())
    core = client.get("/api/companies/ACME/brief", params={"sections": "core", "fiscal_year": 2024}).json()
    assert core["trends"][-1]["fiscal_year"] == 2024 and core["risk_changes"] is None
    rest = client.get("/api/companies/ACME/brief", params={"sections": "changes,activity", "fiscal_year": 2024}).json()
    assert rest["risk_changes"]["to_year"] == 2024 and rest["trends"] == []
    assert client.get("/api/companies/ACME/brief", params={"sections": "everything"}).status_code == 400


async def test_opened_filings_are_saved_and_reused(replayed_sec):
    import deps

    deps.reset()
    first = await filings.get_filing_detail("9990001", ACME[2025], ticker="ACME")
    downloads = len(replayed_sec)
    again = await filings.get_filing_detail("9990001", ACME[2025], ticker="ACME")
    assert again == first and len(replayed_sec) == downloads  # no new requests: read from the database
    deps.reset()


async def test_archived_submission_files_are_fetched_once_and_only_when_needed(monkeypatch):
    """Archived submission files never change: fetch each once, and skip them when the filing is recent."""
    def block(accession, year):
        return {"form": ["10-K"], "filingDate": [f"{year + 1}-02-01"], "reportDate": [f"{year}-12-31"],
                "accessionNumber": [accession], "primaryDocument": [f"doc{year}.htm"],
                "primaryDocDescription": ["10-K"], "size": [1]}

    archived = {f"CIK0000000042-submissions-00{i}.json": block(f"0000000042-0{i}-000001", 2010 + i) for i in (1, 2)}
    submissions = {"cik": "42", "name": "Busy Bank", "tickers": ["BUSY"], "exchanges": [], "fiscalYearEnd": "1231",
                   "filings": {"recent": block("0000000042-25-000001", 2024), "files": [{"name": n} for n in archived]}}
    served = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        served.append(url.rsplit("/", 1)[-1])
        if url.endswith("/files/company_tickers.json"):
            return httpx.Response(200, json={"0": {"cik_str": 42, "ticker": "BUSY", "title": "Busy Bank"}})
        if url.endswith("/submissions/CIK0000000042.json"):
            return httpx.Response(200, json=submissions)
        name = url.rsplit("/", 1)[-1]
        return httpx.Response(200, json=archived[name]) if name in archived else httpx.Response(404)

    monkeypatch.setattr(filings, "sec", SECClient(transport=httpx.MockTransport(handler), limiter=TokenBucket(rate=1000)))
    monkeypatch.setattr(filings, "_ticker_map", {})
    monkeypatch.setattr(filings, "_archived_records", {})

    info = await filings.search_company("BUSY")
    assert sorted(f.report_date[:4] for f in info.filings_10k) == ["2011", "2012", "2024"]
    await filings.search_company("BUSY")
    assert sum(name in archived for name in served) == 2  # each archived file once, across both searches

    served.clear()
    record = await filings._find_filing_record("42", submissions, "0000000042-25-000001")
    assert record.primary_document == "doc2024.htm" and served == []  # a recent filing needs no archived files

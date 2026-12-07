import json

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

import mcp_server
from agent.baseline import build_baseline_agent, run_baseline
from agent.service import AgentService
from agent.tools import TOOL_NAMES, build_tools
from app import app
from routes.agent import get_agent_service

from .conftest import ACME
from .fakes import ScriptedChatModel, calls, final_answer, say, tool_call

REVENUE = {"accession": ACME[2025], "section_or_tag": "xbrl:us-gaap:Revenues:FY2025", "value": 12_400_000_000}


def revenue_script(summary: str = "Net sales were $12.4 billion in 2025.") -> list:
    return [
        calls(tool_call("get_xbrl_metric", company="ACME", tag="revenue", fiscal_year=2025)),
        final_answer(summary, [{"text": summary, "citations": [REVENUE]}]),
    ]


# -- create_agent baseline ---------------------------------------------------

async def test_baseline_returns_the_answer_and_measures_it(toolkit):
    model = ScriptedChatModel(replies=revenue_script("Net sales were $13.0 billion in 2025."))
    agent = build_baseline_agent(model, build_tools(toolkit), InMemorySaver())
    result = await run_baseline(agent, "What was ACME revenue in 2025?", "b1")
    # The baseline shows what the model wrote, even though the number is wrong...
    assert result.status == "answered" and "$13.0 billion" in result.answer.summary
    # ...and the same verify step measures it for the evaluation.
    assert not result.verification.passed and result.tool_rounds == 1


async def test_baseline_valid_answer_passes(toolkit):
    agent = build_baseline_agent(ScriptedChatModel(replies=revenue_script()), build_tools(toolkit), InMemorySaver())
    result = await run_baseline(agent, "What was ACME revenue in 2025?", "b1")
    assert result.verification.passed


# -- POST /api/agent/ask ------------------------------------------------------

def client_with(store, rag, replies) -> TestClient:
    service = AgentService(ScriptedChatModel(replies=replies), store, rag=rag)
    app.dependency_overrides[get_agent_service] = lambda: service
    return TestClient(app)


def test_agent_endpoint_streams_ndjson(store, rag):
    client = client_with(store, rag, [revenue_script()[0], say("Done."), revenue_script()[1]])
    try:
        response = client.post("/api/agent/ask", json={"question": "What was ACME revenue in 2025?", "thread_id": "api-1"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[0] == {"type": "start", "thread_id": "api-1"}
    assert [e["type"] for e in events[1:]] == ["tool_call", "tool_result", "draft", "verification", "final"]
    assert events[-1]["result"]["status"] == "answered"


def test_agent_endpoint_without_streaming(store, rag):
    client = client_with(store, rag, [revenue_script()[0], say("Done."), revenue_script()[1]])
    try:
        response = client.post("/api/agent/ask", json={"question": "Revenue?", "stream": False})
    finally:
        app.dependency_overrides.clear()
    body = response.json()
    assert response.status_code == 200 and body["thread_id"]
    assert body["result"]["verification"]["passed"]


def test_agent_endpoint_rejects_blank_question(store, rag):
    client = client_with(store, rag, [])
    try:
        assert client.post("/api/agent/ask", json={"question": "   "}).status_code == 400
    finally:
        app.dependency_overrides.clear()


# -- MCP server ---------------------------------------------------------------

async def test_mcp_server_lists_read_only_tools(toolkit):
    mcp_server.set_toolkit(toolkit)
    tools = await mcp_server.mcp.list_tools()
    assert tuple(t.name for t in tools) == TOOL_NAMES + ("query_financial_database",)
    assert all(t.annotations.readOnlyHint for t in tools)
    ratio = next(t for t in tools if t.name == "compute_ratio")
    assert "numerator" in ratio.inputSchema["properties"]


async def test_mcp_server_calls_a_tool(toolkit):
    mcp_server.set_toolkit(toolkit)
    out = await mcp_server.mcp.call_tool("compare_periods", {
        "company": "ACME", "metric": "gross_profit", "periods": [2023, 2025], "denominator": "revenue",
    })
    content = out[0] if isinstance(out, tuple) else out
    payload = json.loads(content[0].text)
    assert [round(p["value"], 2) for p in payload["periods"]] == [0.40, 0.44]


def test_app_shutdown_closes_sqlite_memory(monkeypatch, tmp_path):
    from routes import agent as agent_routes

    monkeypatch.setenv("AGENT_PROVIDER", "ollama")
    monkeypatch.setenv("AGENT_FIXTURES_DIR", "tests/fixtures/data")
    monkeypatch.setenv("AGENT_CHECKPOINT_DB", str(tmp_path / "memory.sqlite"))
    monkeypatch.setattr(agent_routes, "_service", None)
    with TestClient(app) as client:
        service = client.portal.call(agent_routes.get_agent_service)
        assert type(service.graph.checkpointer).__name__ == "AsyncSqliteSaver"
        assert agent_routes._sqlite_conn is not None
    assert agent_routes._sqlite_conn is None and agent_routes._service is None


def test_unreachable_model_error_says_what_to_do(store, rag, monkeypatch):
    import httpx

    class Unreachable(ScriptedChatModel):
        def _generate(self, *args, **kwargs):
            raise httpx.ConnectError("All connection attempts failed")

    monkeypatch.setenv("AGENT_PROVIDER", "ollama")
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    service = AgentService(Unreachable(replies=[]), store, rag=rag)
    app.dependency_overrides[get_agent_service] = lambda: service
    try:
        events = [json.loads(line) for line in TestClient(app).post("/api/agent/ask", json={"question": "Revenue?"}).text.splitlines()]
    finally:
        app.dependency_overrides.clear()
    assert events[-1]["type"] == "error"
    assert "ollama serve" in events[-1]["message"] and "ollama pull qwen3:8b" in events[-1]["message"]

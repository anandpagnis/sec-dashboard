"""Plan, execute, write: control flow with a scripted model and real tools on the test companies."""

import json

import httpx
import pytest

from agent.service import AgentService

from .conftest import ACME
from .fakes import ScriptedChatModel, calls, final_answer, tool_call

QUESTION = "How did ACME's gross margin change from 2023 to 2025, and what risk factors were added?"
TARIFF = "New tariffs and trade restrictions could increase the Company's costs"


def plan(*steps):
    return calls(tool_call("ResearchPlan", steps=list(steps)))


def judgments(*pairs):
    return calls(tool_call("SupportJudgments", judgments=[{"claim": n, "supported": ok, "reason": ""} for n, ok in pairs]))


MARGIN_STEP = {"action": "ratio_trend", "company": "ACME", "metric": "gross_profit", "denominator": "revenue", "years": [2023, 2025]}
RISK_STEP = {"action": "risk_changes", "company": "ACME", "years": [2023, 2025]}


@pytest.fixture
async def margin_locator(toolkit):
    return (await toolkit.compare_periods("ACME", "gross_profit", [2023, 2025], "revenue")).result.locator


def margin_claim(locator):
    return {"text": "Gross margin rose from 40.0% in 2023 to 44.0% in 2025.",
            "citations": [{"accession": "computed", "section_or_tag": locator, "value": 0.44}]}


def tariff_claim(quote=TARIFF, text="ACME added a risk factor about tariffs."):
    return {"text": text, "citations": [{"accession": ACME[2025], "section_or_tag": "risk_factors:L14-L14", "quote": quote}]}


def service(store, rag, replies):
    model = ScriptedChatModel(replies=replies)
    return AgentService(model, store, rag=rag, default_mode="plan"), model


async def test_plan_execute_write_uses_three_model_calls(store, rag, margin_locator):
    svc, model = service(store, rag, [
        plan(MARGIN_STEP, RISK_STEP),
        final_answer("Gross margin rose from 40.0% to 44.0% and a tariff risk was added.", [margin_claim(margin_locator), tariff_claim()]),
        judgments((2, True)),
    ])
    result = await svc.ask(QUESTION, "t1")
    assert result.status == "answered" and result.mode == "plan"
    assert result.model_calls == 3 and len(model.calls) == 3
    assert result.tool_rounds == 2 and [s["action"] for s in result.plan] == ["ratio_trend", "risk_changes"]
    facts = str(model.calls[1][-1].content)
    assert "Research results" in facts and "Step 1 (ratio trend for ACME)" in facts and "Step 2 (risk changes for ACME)" in facts


async def test_empty_years_default_to_the_latest_three(store, rag):
    svc, model = service(store, rag, [
        plan({"action": "metric_trend", "company": "ACME", "metric": "revenue", "years": []}),
        final_answer("Not needed.", [], enough_evidence=False),
    ])
    await svc.ask("ACME revenue trend?", "t1")
    facts = str(model.calls[1][-1].content)
    assert '"fiscal_year":2023' in facts and '"fiscal_year":2025' in facts


async def test_failed_step_is_reported_to_the_writer(store, rag):
    svc, model = service(store, rag, [
        plan({"action": "metric_trend", "company": "ACME", "metric": "Goodwill", "years": [2024, 2025]}),
        final_answer("ACME does not report goodwill in these filings.", [], enough_evidence=False),
    ])
    result = await svc.ask("What was ACME's goodwill?", "t1")
    assert "FAILED" in str(model.calls[1][-1].content)
    assert result.status == "not_enough_evidence" and result.verification.passed


async def test_unsupported_text_claim_is_retried(store, rag, margin_locator):
    wrong = tariff_claim(text="ACME removed its tariff risk factor.")
    svc, model = service(store, rag, [
        plan(MARGIN_STEP, RISK_STEP),
        final_answer("Draft.", [margin_claim(margin_locator), wrong]),
        judgments((2, False)),
        final_answer("Gross margin rose from 40.0% to 44.0%; a tariff risk was added.", [margin_claim(margin_locator), tariff_claim()]),
        judgments((2, True)),
    ])
    result = await svc.ask(QUESTION, "t1")
    assert result.status == "answered" and result.verify_retries == 1 and result.model_calls == 5
    feedback = str(model.calls[3][-1].content)
    assert "does not support this claim" in feedback


async def test_failing_twice_keeps_only_verified_claims(store, rag, margin_locator):
    bad = tariff_claim(quote="Not a quote from the filing")
    svc, _ = service(store, rag, [
        plan(MARGIN_STEP, RISK_STEP),
        final_answer("Draft.", [margin_claim(margin_locator), bad]),
        final_answer("Draft again.", [margin_claim(margin_locator), bad]),
    ])
    result = await svc.ask(QUESTION, "t1")
    assert result.status == "not_enough_evidence"
    assert [c.text for c in result.answer.claims] == [margin_claim(margin_locator)["text"]]


async def test_unknown_company_pauses_to_ask_then_resumes(store, rag):
    svc, _ = service(store, rag, [
        plan({"action": "metric_trend", "company": "ACMEE", "metric": "revenue", "years": [2024, 2025]}),
        final_answer("Net sales were $12.4 billion in 2025.", [{"text": "Net sales were $12.4 billion in 2025.", "citations": [
            {"accession": ACME[2025], "section_or_tag": "xbrl:us-gaap:Revenues:FY2025", "value": 12_400_000_000}]}]),
    ])
    first = [e async for e in svc.stream("ACMEE revenue?", "t1")]
    assert first[-1]["type"] == "needs_input" and "ACME" in first[-1]["options"]
    second = [e async for e in svc.stream(None, "t1", resume="ACME")]
    final = second[-1]
    assert final["type"] == "final" and final["result"]["status"] == "answered"
    assert final["result"]["plan"][0]["company"] == "ACME"


async def test_stream_includes_progress_messages(store, rag, margin_locator):
    svc, _ = service(store, rag, [
        plan(MARGIN_STEP),
        final_answer("Gross margin rose from 40.0% to 44.0%.", [margin_claim(margin_locator)]),
    ])
    events = [e async for e in svc.stream(QUESTION, "t1")]
    types = [e["type"] for e in events]
    assert types[0] == "plan" and "progress" in types and "step_result" in types
    assert types[-3:] == ["draft", "verification", "final"]


async def test_transient_errors_are_retried(store, rag, margin_locator, monkeypatch):
    svc, _ = service(store, rag, [plan(MARGIN_STEP), final_answer("Gross margin was 44.0% in 2025.", [margin_claim(margin_locator)])])
    real, attempts = svc.toolkit.compare_periods, []

    async def flaky(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ConnectError("SEC hiccup")
        return await real(*args, **kwargs)

    monkeypatch.setattr(svc.toolkit, "compare_periods", flaky)
    result = await svc.ask(QUESTION, "t1")
    assert len(attempts) == 2 and result.status == "answered"


async def test_identical_steps_come_from_the_cache(store, rag, margin_locator, monkeypatch):
    answer = final_answer("Gross margin was 44.0% in 2025.", [margin_claim(margin_locator)])
    svc, _ = service(store, rag, [plan(MARGIN_STEP), answer, plan(MARGIN_STEP), answer])
    real, runs = svc.toolkit.compare_periods, []

    async def counted(*args, **kwargs):
        runs.append(1)
        return await real(*args, **kwargs)

    monkeypatch.setattr(svc.toolkit, "compare_periods", counted)
    await svc.ask("Gross margin?", "t1")
    await svc.ask("And again, worded differently?", "t2")
    assert len(runs) == 1


async def test_follow_up_can_cite_earlier_evidence(store, rag, margin_locator):
    svc, _ = service(store, rag, [
        plan(MARGIN_STEP),
        final_answer("Gross margin was 44.0% in 2025.", [margin_claim(margin_locator)]),
        plan(),  # no new research needed
        final_answer("As found earlier, 44.0%.", [margin_claim(margin_locator)]),
    ])
    await svc.ask(QUESTION, "t1")
    follow_up = await svc.ask("Remind me of the 2025 margin.", "t1")
    assert follow_up.status == "answered" and follow_up.tool_rounds == 0


async def test_prompt_versions_are_selectable(store, rag):
    from agent.prompts import prompts

    assert prompts("v2")["version"] == "v2"
    with pytest.raises(ValueError):
        prompts("v9")
    svc = AgentService(ScriptedChatModel(replies=[]), store, rag=rag, prompt_version="v2")
    assert svc.graphs["plan"] is not None


def test_studio_graph_builds_without_network(monkeypatch):
    import importlib

    monkeypatch.setenv("AGENT_PROVIDER", "ollama")
    studio = importlib.import_module("agent.studio")
    assert {"plan", "execute", "write", "verify", "check_support"} <= set(studio.graph.get_graph().nodes)


async def test_writer_always_sees_citation_labels_even_for_long_results(store, rag, margin_locator):
    from agent.planner import compact_result

    out = await svc_toolkit(store, rag).compare_periods("ACME", "gross_profit", [2021, 2022, 2023, 2024, 2025], "revenue")
    compact = compact_result(out.result)
    assert compact["cite_computed_values_with"]["locator"].startswith("computed:compare:")
    text = json.dumps(compact)
    assert text.index("cite_computed_values_with") < text.index("periods")  # labels come first, so a cut cannot drop them
    assert all(p["numerator"]["locator"].startswith("xbrl:") for p in compact["periods"])


def svc_toolkit(store, rag):
    from agent.toolkit import FilingToolkit

    return FilingToolkit(store, rag)

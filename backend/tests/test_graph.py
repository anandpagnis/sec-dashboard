"""Control-flow tests for the custom graph, driven by a scripted model and real tools on fixtures."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.llm import AgentConfig
from agent.service import AgentService

from .conftest import ACME
from .fakes import ScriptedChatModel, calls, final_answer, say, tool_call

QUESTION = "How did ACME's gross margin change from 2023 to 2025, and what risk factors were added?"
TARIFF_QUOTE = "New tariffs and trade restrictions could increase the Company's costs"


@pytest.fixture
async def margin_locator(toolkit) -> str:
    out = await toolkit.compare_periods("ACME", "gross_profit", [2023, 2025], "revenue")
    return out.result.locator


def research_step() -> AIMessage:
    return calls(
        tool_call("compare_periods", company="ACME", metric="gross_profit", periods=[2023, 2025], denominator="revenue"),
        tool_call("compare_risk_factors", company="ACME", from_year=2023, to_year=2025),
    )


def margin_claim(locator: str) -> dict:
    return {
        "text": "ACME's gross margin rose from 40.0% in 2023 to 44.0% in 2025, up 4.0 percentage points.",
        "citations": [{"accession": "computed", "section_or_tag": locator, "value": 0.44}],
    }


def tariff_claim(quote: str = TARIFF_QUOTE) -> dict:
    return {
        "text": "ACME added a risk factor about tariffs and trade restrictions.",
        "citations": [{"accession": ACME[2025], "section_or_tag": "risk_factors:L14-L14", "quote": quote}],
    }


def make_service(store, rag, replies, **limits) -> tuple[AgentService, ScriptedChatModel]:
    model = ScriptedChatModel(replies=replies)
    return AgentService(model, store, limits=AgentConfig(**limits), rag=rag), model


def sent_texts(model: ScriptedChatModel, call_index: int, kind) -> list[str]:
    return [str(m.content) for m in model.calls[call_index] if isinstance(m, kind)]


async def test_happy_path_answers_with_verified_claims(store, rag, margin_locator):
    service, model = make_service(store, rag, [
        research_step(),
        say("I have the margin change and the new risk factors."),
        final_answer("Gross margin rose from 40.0% to 44.0%; a tariff risk factor was added.",
                     [margin_claim(margin_locator), tariff_claim()]),
    ])
    result = await service.ask(QUESTION, "t1")
    assert result.status == "answered"
    assert result.verification.passed and result.first_draft_verification.passed
    assert result.tool_rounds == 1 and result.verify_retries == 0
    assert len(result.answer.claims) == 2
    assert len(model.calls) == 3


async def test_bad_quote_gets_one_retry_with_feedback(store, rag, margin_locator):
    service, model = make_service(store, rag, [
        research_step(),
        say("Done."),
        final_answer("Draft.", [margin_claim(margin_locator), tariff_claim("New tariffs could double the Company's costs")]),
        say("Corrected the quote."),
        final_answer("Gross margin rose from 40.0% to 44.0%.", [margin_claim(margin_locator), tariff_claim()]),
    ])
    result = await service.ask(QUESTION, "t1")
    assert result.status == "answered"
    assert result.verify_retries == 1
    assert not result.first_draft_verification.passed and result.verification.passed
    feedback = sent_texts(model, 3, HumanMessage)[-1]
    assert "failed verification" in feedback and "Claim 2" in feedback


async def test_failing_twice_answers_not_enough_evidence_with_what_was_found(store, rag, margin_locator):
    bad = tariff_claim("A quote that is not in the filing")
    service, _ = make_service(store, rag, [
        research_step(),
        say("Done."),
        final_answer("Draft.", [margin_claim(margin_locator), bad]),
        say("Still sure."),
        final_answer("Draft again.", [margin_claim(margin_locator), bad]),
    ])
    result = await service.ask(QUESTION, "t1")
    assert result.status == "not_enough_evidence"
    assert result.answer.summary.startswith("Not enough verified evidence")
    assert [c.text for c in result.answer.claims] == [margin_claim(margin_locator)["text"]]
    assert result.verification.failures[0].claim_index == 1


async def test_step_limit_stops_tools_and_closes_pending_calls(store, rag):
    revenue = {"accession": ACME[2025], "section_or_tag": "xbrl:us-gaap:Revenues:FY2025", "value": 12_400_000_000}
    service, model = make_service(store, rag, [
        calls(tool_call("get_xbrl_metric", company="ACME", tag="revenue", fiscal_year=2025)),
        calls(tool_call("get_xbrl_metric", company="ACME", tag="revenue", fiscal_year=2024)),
        calls(tool_call("get_xbrl_metric", company="ACME", tag="revenue", fiscal_year=2023)),
        final_answer("Net sales were $12.4 billion in 2025.",
                     [{"text": "Net sales were $12.4 billion in 2025.", "citations": [revenue]}]),
    ], max_tool_rounds=2)
    result = await service.ask("What was ACME revenue each year?", "t1")
    assert result.stop_reason == "step_limit" and result.tool_rounds == 2
    assert result.status == "answered"
    assert any(text.startswith("Not run: step_limit") for text in sent_texts(model, 3, ToolMessage))


async def test_token_budget_skips_further_model_calls_and_retries(store, rag):
    expensive = calls(tool_call("get_xbrl_metric", company="ACME", tag="revenue", fiscal_year=2025))
    expensive.usage_metadata = {"input_tokens": 90_000, "output_tokens": 20_000, "total_tokens": 110_000}
    service, model = make_service(store, rag, [
        expensive,
        final_answer("Net sales were $99 billion.", [{"text": "Net sales were $99 billion.", "citations": [
            {"accession": ACME[2025], "section_or_tag": "xbrl:us-gaap:Revenues:FY2025", "value": 12_400_000_000}]}]),
    ], max_tokens=100_000)
    result = await service.ask("What was ACME revenue?", "t1")
    assert result.stop_reason == "token_limit"
    assert result.status == "not_enough_evidence" and result.verify_retries == 0
    assert result.input_tokens == 90_000 and len(model.calls) == 2


async def test_cost_estimate_uses_configured_prices(store, rag):
    reply = say("The filings do not cover this.")
    reply.usage_metadata = {"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000}
    service, _ = make_service(store, rag, [reply, final_answer("Not covered.", [], enough_evidence=False)],
                              price_input_per_mtok=3.0, price_output_per_mtok=15.0, max_tokens=10_000_000)
    result = await service.ask("Anything?", "t1")
    assert result.estimated_cost_usd == pytest.approx(3.0)


async def test_declines_trick_question(store, rag):
    service, _ = make_service(store, rag, [
        calls(tool_call("search_filing", company="ACME", question="lunar mining subsidiary revenue", fiscal_year=2025)),
        say("The filing does not mention a lunar mining subsidiary."),
        final_answer("ACME's 10-K does not report revenue from a lunar mining subsidiary.", [], enough_evidence=False),
    ])
    result = await service.ask("What was ACME's lunar mining revenue in 2025?", "t1")
    assert result.status == "not_enough_evidence" and result.verification.passed


async def test_follow_up_turn_sees_earlier_tool_results(store, rag):
    revenue = {"accession": ACME[2025], "section_or_tag": "xbrl:us-gaap:Revenues:FY2025", "value": 12_400_000_000}
    claim = {"text": "Net sales were $12.4 billion in 2025.", "citations": [revenue]}
    service, model = make_service(store, rag, [
        calls(tool_call("get_xbrl_metric", company="ACME", tag="revenue", fiscal_year=2025)),
        say("Got it."),
        final_answer("Net sales were $12.4 billion.", [claim]),
        # Second turn, same thread: no new tool calls, cites the first turn's result.
        say("Already retrieved."),
        final_answer("As before, $12.4 billion.", [claim]),
        # Third turn, a different thread: the same citation is not in that conversation.
        say("Answering."),
        final_answer("Net sales were $12.4 billion.", [claim]),
        say("Retrying."),
        final_answer("Net sales were $12.4 billion.", [claim]),
    ])
    first = await service.ask("What was ACME revenue in 2025?", "thread-a")
    second = await service.ask("Repeat that number.", "thread-a")
    other = await service.ask("Repeat that number.", "thread-b")

    assert first.status == second.status == "answered"
    assert second.tool_rounds == 0, "counters reset per question"
    history = sent_texts(model, 3, HumanMessage)
    assert "What was ACME revenue in 2025?" in history
    assert "Net sales were $12.4 billion." in sent_texts(model, 3, AIMessage), "the shown answer is kept for the next turn"
    assert other.status == "not_enough_evidence"


async def test_sqlite_checkpointer_persists_across_services(store, rag, tmp_path):
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    revenue = {"accession": ACME[2025], "section_or_tag": "xbrl:us-gaap:Revenues:FY2025", "value": 12_400_000_000}
    claim = {"text": "Net sales were $12.4 billion in 2025.", "citations": [revenue]}
    db = str(tmp_path / "agent.sqlite")
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        model = ScriptedChatModel(replies=[
            calls(tool_call("get_xbrl_metric", company="ACME", tag="revenue", fiscal_year=2025)),
            say("Got it."),
            final_answer("Net sales were $12.4 billion.", [claim]),
        ])
        await AgentService(model, store, saver, rag=rag).ask("Revenue?", "persisted")
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        model = ScriptedChatModel(replies=[say("From before."), final_answer("Still $12.4 billion.", [claim])])
        result = await AgentService(model, store, saver, rag=rag).ask("And again?", "persisted")
    assert result.status == "answered"


async def test_stream_emits_steps_then_final(store, rag, margin_locator):
    service, _ = make_service(store, rag, [
        research_step(),
        say("Done."),
        final_answer("Gross margin rose from 40.0% to 44.0%.", [margin_claim(margin_locator), tariff_claim()]),
    ])
    events = [e async for e in service.stream(QUESTION, "t1")]
    types = [e["type"] for e in events]
    assert types == ["tool_call", "tool_call", "tool_result", "tool_result", "draft", "verification", "final"]
    assert all(e["ok"] and e["evidence_count"] > 0 for e in events if e["type"] == "tool_result")
    assert events[-1]["result"]["status"] == "answered"


def test_fit_history_keeps_recent_turns_within_budget():
    from agent.graph import fit_history

    long = "word " * 2000
    messages = [HumanMessage("first question " + long), AIMessage("first answer " + long),
                HumanMessage("second question"), AIMessage("second answer")]
    kept = fit_history(messages, max_tokens=500)
    assert [m.content for m in kept] == ["second question", "second answer"]
    assert fit_history(messages, None) == messages

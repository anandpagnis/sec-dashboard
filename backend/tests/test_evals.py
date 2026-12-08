import json
from pathlib import Path

import pytest

from agent.llm import AgentConfig
from evals import check_regression, run_eval
from evals.metrics import markdown_table, number_found, percentile, rubric_met, score, summarize

from .conftest import ACME
from .fakes import ScriptedChatModel, calls, final_answer, say, tool_call

QUESTIONS = Path(__file__).resolve().parent.parent / "evals" / "questions" / "fixture_questions.jsonl"


def test_number_found_by_unit():
    assert number_found("Net sales were $12.4 billion.", {"value": 12_400_000_000, "unit": "usd"})
    assert not number_found("Net sales were $12 billion.", {"value": 12_400_000_000, "unit": "usd"})
    assert number_found("Margin was 44.0%.", {"value": 44.0, "unit": "percent"})
    assert number_found("Debt-to-equity was 1.25.", {"value": 1.25, "unit": "ratio"})
    assert number_found("Liabilities to equity was 90.8%.", {"value": 0.908, "unit": "ratio"})  # same ratio as a percent
    assert not number_found("Debt-to-equity was 1.25%.", {"value": 1.25, "unit": "ratio"})


def test_rubric_uses_whole_words():
    assert rubric_met("A new tariff risk and an AI rule.", [["tariff"], ["AI"]])
    assert not rubric_met("Said nothing relevant.", [["AI"]])


def test_score_cases():
    labeled = {"kind": "simple", "expected": {"numbers": [{"value": 44.0, "unit": "percent"}]}}
    assert score(labeled, "Margin was 44.0%.", declined=False)["correct"]
    assert not score(labeled, "Margin was 44.0%.", declined=True)["correct"]
    assert score({"kind": "trick", "expect_decline": True}, "", declined=True)["correct"]
    assert not score({"kind": "simple", "expected": None}, "", declined=False)["scored"]


def test_summarize_and_table():
    rows = [
        {"kind": "simple", "scored": True, "correct": True, "declined": False, "latency_ms": 1000, "steps": 1,
         "citations_first_draft": {"total": 4, "valid": 3}, "cost_usd": 0.01, "retrieval_top3_hit": True},
        {"kind": "multi_step", "scored": True, "correct": False, "declined": False, "latency_ms": 3000, "steps": 3,
         "citations_first_draft": {"total": 4, "valid": 4}, "cost_usd": 0.03, "retrieval_top3_hit": False},
        {"kind": "trick", "error": "boom"},
    ]
    s = summarize(rows)
    assert s["accuracy_simple"] == 1.0 and s["accuracy_multi_step"] == 0.0
    assert s["citation_validity_first_draft"] == pytest.approx(7 / 8)
    assert s["top3_retrieval_error_rate"] == 0.5 and s["errors"] == 1
    assert s["latency_p95_s"] == pytest.approx(2.9)
    assert "| Custom graph | 100% | 0% |" in markdown_table({"Custom graph": s})


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5 and percentile([], 95) is None


def test_check_regression(tmp_path):
    def write(name, **summary):
        path = tmp_path / name
        path.write_text(json.dumps({"summary": summary}))
        return str(path)

    base = write("base.json", accuracy_multi_step=0.80, citation_validity_first_draft=0.95)
    assert check_regression.main([write("ok.json", accuracy_multi_step=0.77, citation_validity_first_draft=0.95), base]) == 0
    assert check_regression.main([write("bad.json", accuracy_multi_step=0.70, citation_validity_first_draft=0.95), base]) == 1


async def test_runner_rag_configuration_on_fixtures(store, rag):
    runner = run_eval.Runner("rag", store, rag, AgentConfig())
    question = run_eval.load_questions(QUESTIONS, "dev")[0]
    row = await runner.run(question)
    assert "error" not in row and row["used_local_llm"] is False  # Ollama is not available in tests
    assert row["retrieval_top3_hit"] is True


async def test_runner_graph_configuration_scores_an_answer(store, rag, monkeypatch):
    revenue = {"accession": ACME[2025], "section_or_tag": "xbrl:us-gaap:Revenues:FY2025", "value": 12_400_000_000}
    model = ScriptedChatModel(replies=[
        calls(tool_call("get_xbrl_metric", company="ACME", tag="revenue", fiscal_year=2025)),
        say("Done."),
        final_answer("Net sales were $12.4 billion.", [{"text": "Net sales were $12.4 billion in 2025.", "citations": [revenue]}]),
    ])
    monkeypatch.setattr(run_eval, "chat_model_from_env", lambda: model)
    runner = run_eval.Runner("graph", store, rag, AgentConfig())
    row = await runner.run(run_eval.load_questions(QUESTIONS, "dev")[0])
    assert row["correct"] is True and row["verified"] is True
    assert row["citations_first_draft"] == {"total": 1, "valid": 1}


@pytest.mark.parametrize("path", [QUESTIONS, QUESTIONS.with_name("real_smoke.jsonl")])
def test_question_file_is_well_formed(path):
    for q in run_eval.load_questions(path, "all"):
        assert q["kind"] in {"simple", "multi_step", "trick"} and q["split"] in {"dev", "heldout"}
        assert q.get("expected") or q.get("expect_decline")


async def test_runner_planner_configuration_records_model_calls(store, rag, monkeypatch):
    revenue = {"accession": ACME[2025], "section_or_tag": "xbrl:us-gaap:Revenues:FY2025", "value": 12_400_000_000}
    model = ScriptedChatModel(replies=[
        calls(tool_call("ResearchPlan", steps=[{"action": "metric_trend", "company": "ACME", "metric": "revenue", "years": [2024, 2025]}])),
        final_answer("Net sales were $12.4 billion.", [{"text": "Net sales were $12.4 billion in 2025.", "citations": [revenue]}]),
    ])
    monkeypatch.setattr(run_eval, "chat_model_from_env", lambda: model)
    row = await run_eval.Runner("planner", store, rag, AgentConfig()).run(run_eval.load_questions(QUESTIONS, "dev")[0])
    assert row["correct"] is True and row["model_calls"] == 2 and row["steps"] == 1
    assert summarize([{**row, "kind": "simple"}])["mean_model_calls"] == 2

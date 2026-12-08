"""Scoring for the evaluation.

Question file format (one JSON object per line):

    id              unique name
    kind            "simple", "multi_step" or "trick"
    split           "dev" (tune on these) or "heldout" (never tune on these)
    question        the question text
    expected        {"numbers": [{"value": 44.0, "unit": "percent", "tolerance": 0.05}, ...],
                     "rubric": [["tariff"], ["artificial intelligence", "AI"]]}
                    numbers: every listed value must appear in the answer. unit is usd, percent or ratio.
                    rubric: every group must match; a group matches if any of its phrases appears.
                    Leave expected null for questions not yet labeled; they run but are not scored.
    expect_decline  true for trick questions whose answer is not in the filings
    rag_filing      {"company": ..., "fiscal_year": ...} the one filing single-pass RAG gets
    retrieval_check optional {"company", "fiscal_year", "must_contain"}: a top-3 retrieval hit means
                    one of the top 3 passages contains this text

Rubric scoring is an automatic first pass. Spot-check text answers by hand.
"""

import math
import re
from statistics import mean
from typing import Any, Optional

from agent.numbers import extract_numbers

DEFAULT_TOLERANCE = {"percent": 0.05, "ratio": 0.01}
DEFAULT_USD_RELATIVE = 0.005


def number_found(text: str, expected: dict) -> bool:
    value = float(expected["value"])
    unit = expected.get("unit", "usd")
    tol = expected.get("tolerance")
    for n in extract_numbers(text):
        if unit == "percent":
            if n.is_percent and abs(abs(n.value) - abs(value)) <= (tol if tol is not None else DEFAULT_TOLERANCE["percent"]):
                return True
        elif unit == "ratio":
            allowed = tol if tol is not None else DEFAULT_TOLERANCE["ratio"]
            if not n.is_percent and abs(abs(n.absolute) - abs(value)) <= allowed:
                return True
            if n.is_percent and abs(abs(n.value) / 100 - abs(value)) <= allowed:  # 0.908 written as 90.8%
                return True
        else:
            allowed = tol if tol is not None else DEFAULT_USD_RELATIVE * abs(value)
            if not n.is_percent and abs(abs(n.absolute) - abs(value)) <= allowed:
                return True
    return False


def rubric_met(text: str, rubric: list[list[str]]) -> bool:
    return all(
        any(re.search(r"\b" + re.escape(phrase) + r"\b", text, re.I) for phrase in group)
        for group in rubric
    )


def score(question: dict, answer_text: str, declined: bool) -> dict[str, Any]:
    """Returns {"scored": bool, "correct": bool or None, "details": {...}}."""
    if question.get("expect_decline"):
        return {"scored": True, "correct": declined, "details": {"expected_decline": True}}
    expected = question.get("expected")
    if not expected:
        return {"scored": False, "correct": None, "details": {"reason": "not labeled"}}
    if declined:
        return {"scored": True, "correct": False, "details": {"declined": True}}
    numbers = {str(n["value"]): number_found(answer_text, n) for n in expected.get("numbers", [])}
    rubric = rubric_met(answer_text, expected.get("rubric", [])) if expected.get("rubric") else None
    correct = all(numbers.values()) and rubric is not False
    return {"scored": True, "correct": correct, "details": {"numbers": numbers, "rubric": rubric}}


def percentile(values: list[float], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _rate(rows: list[dict], key: str) -> Optional[float]:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(1 for v in vals if v) / len(vals) if vals else None


def summarize(rows: list[dict]) -> dict[str, Any]:
    ok = [r for r in rows if not r.get("error")]
    scored = [r for r in ok if r.get("scored")]

    def accuracy(kind: str) -> Optional[float]:
        subset = [r for r in scored if r["kind"] == kind]
        return sum(1 for r in subset if r["correct"]) / len(subset) if subset else None

    def citation_rate(key: str) -> Optional[float]:
        total = sum(r[key]["total"] for r in ok if r.get(key))
        valid = sum(r[key]["valid"] for r in ok if r.get(key))
        return valid / total if total else None

    latencies = [r["latency_ms"] / 1000 for r in ok if r.get("latency_ms") is not None]
    costs = [r["cost_usd"] for r in ok if r.get("cost_usd") is not None]
    steps = [r["steps"] for r in ok if r.get("steps") is not None]
    model_calls = [r["model_calls"] for r in ok if r.get("model_calls") is not None]
    return {
        "questions": len(rows),
        "errors": len(rows) - len(ok),
        "scored": len(scored),
        "accuracy_simple": accuracy("simple"),
        "accuracy_multi_step": accuracy("multi_step"),
        "trick_decline_accuracy": accuracy("trick"),
        "decline_rate": _rate(ok, "declined"),
        "citation_validity_first_draft": citation_rate("citations_first_draft"),
        "citation_validity_shown": citation_rate("citations_shown"),
        "top3_retrieval_error_rate": (1 - _rate(ok, "retrieval_top3_hit")) if _rate(ok, "retrieval_top3_hit") is not None else None,
        "mean_steps": mean(steps) if steps else None,
        "mean_model_calls": mean(model_calls) if model_calls else None,
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "cost_per_question_usd": mean(costs) if costs else None,
    }


def _fmt(value: Optional[float], kind: str) -> str:
    if value is None:
        return "n/a"
    if kind == "pct":
        return f"{value * 100:.0f}%"
    if kind == "s":
        return f"{value:.1f} s"
    if kind == "usd":
        return f"${value:.4f}"
    return f"{value:.1f}"


def markdown_table(summaries: dict[str, dict]) -> str:
    lines = [
        "| Configuration | Accuracy (simple) | Accuracy (multi-step) | Trick questions declined | "
        "Citation validity (first draft) | Steps | Model calls | p95 latency | Cost per question |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, s in summaries.items():
        lines.append(
            f"| {name} | {_fmt(s['accuracy_simple'], 'pct')} | {_fmt(s['accuracy_multi_step'], 'pct')} | "
            f"{_fmt(s['trick_decline_accuracy'], 'pct')} | {_fmt(s['citation_validity_first_draft'], 'pct')} | "
            f"{_fmt(s['mean_steps'], 'n')} | {_fmt(s.get('mean_model_calls'), 'n')} | {_fmt(s['latency_p95_s'], 's')} | "
            f"{_fmt(s['cost_per_question_usd'], 'usd')} |"
        )
    return "\n".join(lines)

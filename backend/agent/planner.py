r"""Plan, execute, write: the default agent, built for small local models.

    start -> plan -> resolve -(Send, one per step, in parallel)-> execute -> write -> verify -> check_support
    verify / check_support --(passes)--> answer
                           --(fails, retry left)--> write, with feedback naming the bad claims
                           --(fails, no retry left)--> not_enough_evidence

The model makes 2 calls per question (plan, write), plus 1 to check that cited text supports text claims,
and 1 more on a retry. Every research step is plain Python or SQL. Compared with the open tool loop in
agent/graph.py ("deep" mode), prompts stay small, so an 8,192-token context is enough on a laptop.

LangGraph features used: Send for parallel steps, interrupt to ask which company was meant, a retry
policy and a cache policy on the execute node, custom stream events for progress, a checkpointer for
memory across turns (evidence from earlier turns stays citable).
"""

import json
import operator
from typing import Annotated, Literal, Optional, TypedDict

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.cache.memory import InMemoryCache
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import CachePolicy, RetryPolicy, Send, interrupt
from pydantic import BaseModel, Field

from .graph import _usage, fit_history
from .llm import AgentConfig
from .prompts import ENTAILMENT_PROMPT, NOT_ENOUGH_EVIDENCE, prompts
from .schemas import AgentAnswer, AgentResult, ClaimFailure, Evidence, VerificationReport
from .store import FilingNotFound
from .toolkit import FilingToolkit, ToolInputError, ToolOutput
from .verify import feedback_message, verify_answer

MAX_STEPS = 6
RESULT_CHARS = 6000  # per step; compact_result puts the source labels first, so a cut never removes them
_RESET = {"__reset__": True}


class PlanStep(BaseModel):
    action: Literal["metric_trend", "ratio_trend", "risk_changes", "search", "statement", "sql"]
    company: str = Field(description="Ticker symbol, for example AAPL.")
    metric: Optional[str] = Field(None, description="For metric_trend and ratio_trend.")
    denominator: Optional[str] = Field(None, description="For ratio_trend.")
    years: list[int] = Field(default_factory=list, description="Fiscal years; empty means the latest three.")
    query: Optional[str] = Field(None, description="What to search for, or the SQL for sql.")
    section: Optional[str] = Field(None, description="For search: business, risk_factors or mda.")
    statement: Optional[str] = Field(None, description="For statement: income, balance or cash_flow.")


class ResearchPlan(BaseModel):
    steps: list[PlanStep] = Field(default_factory=list)


class Judgment(BaseModel):
    claim: int = Field(description="The claim's number.")
    supported: bool
    reason: str = ""


class SupportJudgments(BaseModel):
    judgments: list[Judgment] = Field(default_factory=list)


def _merge_results(old: Optional[list], new: Optional[list]) -> list:
    """Parallel steps add their results; the start of each question clears them."""
    if new and new[0] == _RESET:
        return list(new[1:])
    return (old or []) + (new or [])


class PlannerState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    evidence: Annotated[list[dict], operator.add]     # every sourced item from this conversation
    results: Annotated[list[dict], _merge_results]    # this question's step results
    plan: Optional[list[dict]]
    draft: Optional[dict]
    report: Optional[dict]
    first_report: Optional[dict]
    feedback: Optional[str]
    verify_failures: int
    retries: int
    model_calls: int
    input_tokens: int
    output_tokens: int
    result: Optional[dict]


TRANSIENT = (httpx.TransportError, httpx.TimeoutException, ConnectionError)


def _transient(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 500, 502, 503, 504)
    return isinstance(exc, TRANSIENT)


async def run_step(toolkit: FilingToolkit, step: PlanStep, question: str) -> ToolOutput:
    """One research step, in plain Python. Missing years default to the latest available."""
    years = sorted(set(step.years))
    if not years or (step.action in ("metric_trend", "ratio_trend", "risk_changes") and len(years) < 2):
        try:
            available = await toolkit.store.available_years(step.company)
        except FilingNotFound as exc:
            raise ToolInputError(str(exc)) from exc
        years = sorted(set(years) | set(available[-3:]))
    if step.action in ("metric_trend", "ratio_trend"):
        if not step.metric:
            raise ToolInputError("This step needs a metric.")
        denominator = step.denominator if step.action == "ratio_trend" else None
        if step.action == "ratio_trend" and not denominator:
            raise ToolInputError("A ratio needs a denominator.")
        return await toolkit.compare_periods(step.company, step.metric, years, denominator)
    if step.action == "risk_changes":
        return await toolkit.compare_risk_factors(step.company, years[0], years[-1])
    if step.action == "search":
        return await toolkit.search_filing(step.company, step.query or question, years[-1], step.section)
    if step.action == "statement":
        return await toolkit.get_financial_statement(step.company, step.statement or "income", years[-1])
    return await toolkit.query_database([step.company], step.query or "")


def _source(m: Optional[dict]) -> Optional[dict]:
    return {"value": m["value"], "accession": m["accession"], "locator": m["locator"]} if m else None


def compact_result(result) -> dict:
    """What the writer sees for one step: the values and their citation labels, without bulky metadata.

    Raw results can run to many thousands of characters for real companies; cutting them used to drop
    the labels the model must cite, so it invented labels and failed the citation check.
    """
    data = result.model_dump(mode="json", exclude_none=True)
    if "periods" in data and "changes" in data:  # PeriodComparison
        return {
            "cite_computed_values_with": {"accession": "computed", "locator": data["locator"]},
            "metric": data["metric"], "denominator": data.get("denominator"), "is_ratio": data["is_ratio"],
            "periods": [{"fiscal_year": p["fiscal_year"], "value": p["value"], "numerator": _source(p.get("numerator")),
                         "denominator": _source(p.get("denominator"))} for p in data["periods"]],
            "changes": data["changes"],
        }
    if "added" in data and "removed" in data:  # RiskFactorDiff
        def headings(items):
            return [{"heading": h["heading"], "accession": h["accession"], "locator": h["locator"]} for h in items]
        return {"from_year": data["from_year"], "to_year": data["to_year"], "added": headings(data["added"]),
                "removed": headings(data["removed"]), "reworded_count": len(data.get("reworded", [])),
                "unchanged_count": data["unchanged_count"]}
    if "line_items" in data:  # StatementResult
        return {"cite_with": {"accession": data["accession"], "locator": data["locator"]}, "unit": data.get("unit_hint"),
                "rows": [[li["label"], *li["cells"]] for li in data["line_items"]]}
    if "passages" in data:  # SearchResult
        return {"passages": [{"accession": p["accession"], "locator": p["locator"], "section": p["section"], "text": p["text"]}
                             for p in data["passages"]]}
    return data


def _step_cache_key(task: dict) -> str:
    """Identical steps give identical results, whatever the question's wording, except a search with no
    query of its own, which searches for the question itself."""
    step = task.get("step") or {}
    uses_question = step.get("action") == "search" and not step.get("query")
    return json.dumps({"step": step, "question": task.get("question", "") if uses_question else ""}, sort_keys=True)


def _results_block(results: list[dict]) -> str:
    lines = []
    for r in sorted(results, key=lambda r: r["index"]):
        head = f"Step {r['index'] + 1} ({r['action'].replace('_', ' ')} for {r['company']})"
        lines.append(f"{head}: FAILED: {r['error']}" if not r["ok"] else f"{head}:\n{r['content']}")
    return "\n\n".join(lines) or "No research results."


def build_planner_graph(model: BaseChatModel, toolkit: FilingToolkit, limits: AgentConfig = AgentConfig(),
                        checkpointer=None, prompt_version: Optional[str] = None):
    text = prompts(prompt_version)
    method = {"method": limits.structured_method} if limits.structured_method else {}
    planner = model.with_structured_output(ResearchPlan, include_raw=True, **method)
    writer = model.with_structured_output(AgentAnswer, include_raw=True, **method)
    judge = model.with_structured_output(SupportJudgments, include_raw=True, **method)

    def spend(state: PlannerState, raw) -> dict:
        i, o = _usage(raw)
        return {"input_tokens": state.get("input_tokens", 0) + i, "output_tokens": state.get("output_tokens", 0) + o,
                "model_calls": state.get("model_calls", 0) + 1}

    def question_of(state: PlannerState) -> str:
        return next((str(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")

    def can_retry(failures: int) -> bool:
        return failures <= limits.max_verify_retries

    def result_of(state: PlannerState, status: str, answer: AgentAnswer, report: Optional[VerificationReport]) -> dict:
        i, o, first = state.get("input_tokens", 0), state.get("output_tokens", 0), state.get("first_report")
        return AgentResult(
            status=status, answer=answer, verification=report,
            first_draft_verification=VerificationReport.model_validate(first) if first else None,
            tool_rounds=len(state.get("results") or []), verify_retries=state.get("retries", 0),
            input_tokens=i, output_tokens=o, estimated_cost_usd=limits.cost(i, o),
            model_calls=state.get("model_calls", 0), mode="plan", plan=state.get("plan"), prompt_version=text["version"],
        ).model_dump(mode="json")

    # -- nodes ------------------------------------------------------------

    async def start(state: PlannerState) -> dict:
        return {"results": [_RESET], "plan": None, "draft": None, "report": None, "first_report": None, "feedback": None,
                "verify_failures": 0, "retries": 0, "model_calls": 0, "input_tokens": 0, "output_tokens": 0, "result": None}

    async def plan(state: PlannerState, config: RunnableConfig) -> dict:
        history = fit_history(state["messages"], limits.max_history_tokens)
        out = await planner.ainvoke([SystemMessage(text["planner"]), *history], config)
        parsed = out.get("parsed") if isinstance(out, dict) else out
        steps = parsed.steps[:MAX_STEPS] if isinstance(parsed, ResearchPlan) else []
        return {"plan": [s.model_dump() for s in steps], **spend(state, out.get("raw") if isinstance(out, dict) else None)}

    async def resolve(state: PlannerState) -> dict:
        """Ask the user when a company in the plan cannot be found but similar ones exist."""
        steps = [PlanStep.model_validate(s) for s in state.get("plan") or []]
        replaced: dict[str, str] = {}
        for company in dict.fromkeys(s.company.upper() for s in steps):
            try:
                await toolkit.store.available_years(company)
            except FilingNotFound:
                options = await toolkit.store.suggest(company) if hasattr(toolkit.store, "suggest") else []
                if options:
                    choice = interrupt({"kind": "clarify", "question": f"I could not find '{company}'. Which company did you mean?",
                                        "options": options})
                    replaced[company] = str(choice).upper().strip()
        if not replaced:
            return {}
        return {"plan": [{**s.model_dump(), "company": replaced.get(s.company.upper(), s.company)} for s in steps]}

    def dispatch(state: PlannerState):
        steps = state.get("plan") or []
        if not steps:
            return "write"
        question = question_of(state)
        return [Send("execute", {"step": s, "index": n, "question": question}) for n, s in enumerate(steps)]

    async def execute(task: dict) -> dict:
        step, index = PlanStep.model_validate(task["step"]), task["index"]
        write = get_stream_writer()
        write({"type": "progress", "index": index, "message": f"{step.action.replace('_', ' ')} for {step.company.upper()}"})
        try:
            out = await run_step(toolkit, step, task["question"])
        except (ToolInputError, FilingNotFound) as exc:
            write({"type": "progress", "index": index, "message": f"step {index + 1} failed: {exc}"})
            return {"results": [{"index": index, "action": step.action, "company": step.company.upper(), "ok": False,
                                 "error": str(exc), "content": "", "evidence_count": 0}]}
        content = json.dumps(compact_result(out.result), separators=(",", ":"))[:RESULT_CHARS]
        write({"type": "progress", "index": index, "message": f"step {index + 1} done: {len(out.evidence)} sourced items"})
        return {
            "results": [{"index": index, "action": step.action, "company": step.company.upper(), "ok": True, "error": None,
                         "content": content, "evidence_count": len(out.evidence)}],
            "evidence": [e.model_dump(mode="json") for e in out.evidence],
        }

    async def write_answer(state: PlannerState, config: RunnableConfig) -> dict:
        history = fit_history(state["messages"], limits.max_history_tokens // 2 if limits.max_history_tokens else None)
        facts = f"Question: {question_of(state)}\n\nResearch results:\n{_results_block(state.get('results') or [])}"
        if state.get("feedback"):
            facts += f"\n\n{state['feedback']}"
        out = await writer.ainvoke([SystemMessage(text["writer"]), *history[:-1], HumanMessage(facts)], config)
        parsed = out.get("parsed") if isinstance(out, dict) else out
        return {"draft": parsed.model_dump() if isinstance(parsed, AgentAnswer) else None,
                **spend(state, out.get("raw") if isinstance(out, dict) else None)}

    def evidence_of(state: PlannerState) -> list[Evidence]:
        return [Evidence.model_validate(e) for e in state.get("evidence") or []]

    def failed(state: PlannerState, report: VerificationReport) -> dict:
        failures = state.get("verify_failures", 0) + 1
        update = {"report": report.model_dump(), "verify_failures": failures,
                  "first_report": state.get("first_report") or report.model_dump()}
        if can_retry(failures):
            update.update(feedback=feedback_message(report), retries=state.get("retries", 0) + 1)
        return update

    async def verify(state: PlannerState) -> dict:
        draft = AgentAnswer.model_validate(state["draft"]) if state.get("draft") else None
        report = verify_answer(draft, evidence_of(state))
        if not report.passed:
            return failed(state, report)
        return {"report": report.model_dump(), "first_report": state.get("first_report") or report.model_dump()}

    async def check_support(state: PlannerState, config: RunnableConfig) -> dict:
        """Ask the model whether quoted text supports each claim that rests on text, not numbers."""
        draft = AgentAnswer.model_validate(state["draft"])
        index = {(e.accession, e.locator): e for e in evidence_of(state)}
        items = []
        for n, claim in enumerate(draft.claims):
            cited = [index.get((c.accession, c.section_or_tag)) for c in claim.citations]
            texts = [c.quote or (e.text or "")[:600] for c, e in zip(claim.citations, cited)
                     if e is not None and e.kind in ("passage", "risk_heading") and (c.quote or e.text)]
            if texts:
                items.append((n, claim.text, " / ".join(texts)[:900]))
        if not items:
            return {}
        listing = "\n\n".join(f"Claim {n + 1}: {claim}\nCited text: {cited}" for n, claim, cited in items)
        out = await judge.ainvoke([SystemMessage(ENTAILMENT_PROMPT), HumanMessage(listing)], config)
        parsed = out.get("parsed") if isinstance(out, dict) else out
        update = spend(state, out.get("raw") if isinstance(out, dict) else None)
        if not isinstance(parsed, SupportJudgments):
            return update  # the check could not run; the deterministic checks already passed
        checked = {n for n, _, _ in items}
        bad = [j for j in parsed.judgments if not j.supported and j.claim - 1 in checked]
        if not bad:
            return {**update, "report": state["report"]}  # reported, so the panel shows the check ran
        report = VerificationReport.model_validate(state["report"])
        report.failures = [ClaimFailure(claim_index=j.claim - 1, claim_text=draft.claims[j.claim - 1].text,
                                        reasons=[f"the cited text does not support this claim (model check): {j.reason}".strip()])
                           for j in bad]
        report.passed = False
        report.verified_claim_indexes = [i for i in report.verified_claim_indexes if i not in {j.claim - 1 for j in bad}]
        return {**update, **failed(state, report)}

    def after_check(state: PlannerState) -> str:
        if state["report"]["passed"]:
            return "pass"
        return "retry" if can_retry(state.get("verify_failures", 0)) else "give_up"

    async def answer(state: PlannerState) -> dict:
        draft = AgentAnswer.model_validate(state["draft"])
        report = VerificationReport.model_validate(state["report"])
        status = "answered" if draft.enough_evidence else "not_enough_evidence"
        return {"result": result_of(state, status, draft, report), "messages": [AIMessage(draft.summary)]}

    async def not_enough_evidence(state: PlannerState) -> dict:
        report = VerificationReport.model_validate(state["report"]) if state.get("report") else None
        draft = AgentAnswer.model_validate(state["draft"]) if state.get("draft") else None
        kept = [draft.claims[i] for i in report.verified_claim_indexes] if draft and report else []
        summary = NOT_ENOUGH_EVIDENCE if kept else "Not enough verified evidence to answer this question."
        final = AgentAnswer(summary=summary, claims=kept, enough_evidence=False)
        message = "\n".join([summary, *(f"- {c.text}" for c in kept)])
        return {"result": result_of(state, "not_enough_evidence", final, report), "messages": [AIMessage(message)]}

    graph = StateGraph(PlannerState)
    graph.add_node("start", start)
    graph.add_node("plan", plan)
    graph.add_node("resolve", resolve)
    graph.add_node("execute", execute, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.2, retry_on=_transient),
                   cache_policy=CachePolicy(key_func=_step_cache_key, ttl=3600))
    graph.add_node("write", write_answer)
    graph.add_node("verify", verify)
    graph.add_node("check_support", check_support)
    graph.add_node("answer", answer)
    graph.add_node("not_enough_evidence", not_enough_evidence)

    graph.add_edge(START, "start")
    graph.add_edge("start", "plan")
    graph.add_edge("plan", "resolve")
    graph.add_conditional_edges("resolve", dispatch, ["execute", "write"])
    graph.add_edge("execute", "write")
    graph.add_edge("write", "verify")
    graph.add_conditional_edges("verify", lambda s: "check" if s["report"]["passed"] else after_check(s),
                                {"check": "check_support", "retry": "write", "give_up": "not_enough_evidence"})
    graph.add_conditional_edges("check_support", after_check,
                                {"pass": "answer", "retry": "write", "give_up": "not_enough_evidence"})
    graph.add_edge("answer", END)
    graph.add_edge("not_enough_evidence", END)
    return graph.compile(checkpointer=checkpointer, cache=InMemoryCache())

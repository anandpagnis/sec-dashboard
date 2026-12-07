r"""Custom LangGraph agent: plan, run tools, draft a structured answer, verify it, answer.

    start -> plan --(tool calls, within limits)--> tools -> plan
                  \--(no tool calls, or a limit hit)--> draft -> verify
    verify --(passes)--> answer
           --(fails, retry left)--> plan, with feedback naming the bad claims
           --(fails, no retry left)--> not_enough_evidence

Limits per question: tool rounds, verify retries, and a token or dollar budget.
Counters reset at the start of each question; the message history persists across
turns through the checkpointer, so follow-up questions see earlier tool results.
"""

from typing import Annotated, Optional, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .llm import AgentConfig
from .prompts import DRAFT_INSTRUCTION, NOT_ENOUGH_EVIDENCE, SYSTEM_PROMPT
from .schemas import AgentAnswer, AgentResult, VerificationReport
from .verify import collect_evidence, feedback_message, verify_answer

BUDGET_STOPS = ("token_limit", "cost_limit")


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    verify_failures: int
    retries: int
    model_calls: int
    input_tokens: int
    output_tokens: int
    draft: Optional[dict]
    report: Optional[dict]
    first_report: Optional[dict]
    stop_reason: Optional[str]
    result: Optional[dict]


def _usage(message) -> tuple[int, int]:
    usage = getattr(message, "usage_metadata", None) or {}
    return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


def _unanswered_tool_calls(messages: list[AnyMessage], reason: Optional[str]) -> list[ToolMessage]:
    """Tool calls the model asked for after a limit was hit. Providers reject a history where a
    tool call has no result, so each gets a short 'not run' result."""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return [
                ToolMessage(
                    content=f"Not run: {reason or 'limit reached'}. Answer with the evidence you already have.",
                    tool_call_id=call["id"], name=call["name"], artifact={"tool": call["name"], "evidence": []},
                )
                for call in message.tool_calls
                if call["id"] not in answered
            ]
    return []


def fit_history(messages: list[AnyMessage], max_tokens: Optional[int]) -> list[AnyMessage]:
    """The most recent turns that fit the context window. The citation check still sees every message."""
    if not max_tokens:
        return list(messages)
    trimmed = trim_messages(
        messages, max_tokens=max_tokens, token_counter=count_tokens_approximately, strategy="last",
        start_on="human", end_on=("human", "tool", "ai"), allow_partial=False,
    )
    return trimmed or list(messages[-1:])


def _final_message(messages: list[AnyMessage], text: str) -> list[AIMessage]:
    """Replace the model's last plain reply with the verified answer, so the next turn sees what was shown."""
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and not last.tool_calls and last.id:
        return [AIMessage(content=text, id=last.id)]
    return [AIMessage(content=text)]


def build_graph(
    model: BaseChatModel,
    tools: list[BaseTool],
    limits: AgentConfig = AgentConfig(),
    checkpointer=None,
):
    tool_model = model.bind_tools(tools)
    method = {"method": limits.structured_method} if limits.structured_method else {}
    structured_model = model.with_structured_output(AgentAnswer, include_raw=True, **method)

    def budget_stop(state: AgentState) -> Optional[str]:
        i, o = state.get("input_tokens", 0), state.get("output_tokens", 0)
        if i + o >= limits.max_tokens:
            return "token_limit"
        cost = limits.cost(i, o)
        if limits.max_cost_usd is not None and cost is not None and cost >= limits.max_cost_usd:
            return "cost_limit"
        return None

    def can_retry(failures: int, stop_reason: Optional[str]) -> bool:
        return failures <= limits.max_verify_retries and stop_reason not in BUDGET_STOPS

    def tokens(state: AgentState, message) -> dict:
        """Token totals and the model call count, after one model call."""
        i, o = _usage(message)
        return {"input_tokens": state.get("input_tokens", 0) + i, "output_tokens": state.get("output_tokens", 0) + o,
                "model_calls": state.get("model_calls", 0) + 1}

    def result_of(state: AgentState, status: str, answer: AgentAnswer, report: Optional[VerificationReport]) -> dict:
        i, o = state.get("input_tokens", 0), state.get("output_tokens", 0)
        first = state.get("first_report")
        return AgentResult(
            status=status,
            answer=answer,
            verification=report,
            first_draft_verification=VerificationReport.model_validate(first) if first else None,
            tool_rounds=state.get("steps", 0),
            verify_retries=state.get("retries", 0),
            input_tokens=i,
            output_tokens=o,
            estimated_cost_usd=limits.cost(i, o),
            stop_reason=state.get("stop_reason"),
            model_calls=state.get("model_calls", 0),
            mode="deep",
        ).model_dump(mode="json")

    # -- nodes ------------------------------------------------------------

    async def start(state: AgentState) -> dict:
        return {
            "steps": 0, "verify_failures": 0, "retries": 0, "model_calls": 0, "input_tokens": 0, "output_tokens": 0,
            "draft": None, "report": None, "first_report": None, "stop_reason": None, "result": None,
        }

    async def plan(state: AgentState, config: RunnableConfig) -> dict:
        stop = budget_stop(state)
        if stop:
            return {"stop_reason": stop}
        history = fit_history(state["messages"], limits.max_history_tokens)
        response = await tool_model.ainvoke([SystemMessage(SYSTEM_PROMPT), *history], config)
        update = {"messages": [response], **tokens(state, response)}
        if response.tool_calls:
            if state.get("steps", 0) >= limits.max_tool_rounds or state.get("stop_reason"):
                update["stop_reason"] = state.get("stop_reason") or "step_limit"
            else:
                update["steps"] = state.get("steps", 0) + 1
        return update

    def after_plan(state: AgentState) -> str:
        last = state["messages"][-1]
        if state.get("stop_reason") or not getattr(last, "tool_calls", None):
            return "draft"
        return "tools"

    async def draft(state: AgentState, config: RunnableConfig) -> dict:
        patch = _unanswered_tool_calls(state["messages"], state.get("stop_reason"))
        history = fit_history([*state["messages"], *patch], limits.max_history_tokens)
        prompt = [SystemMessage(SYSTEM_PROMPT), *history, HumanMessage(DRAFT_INSTRUCTION)]
        out = await structured_model.ainvoke(prompt, config)
        parsed = out.get("parsed") if isinstance(out, dict) else out
        raw = out.get("raw") if isinstance(out, dict) else None
        return {
            "messages": patch,
            "draft": parsed.model_dump() if isinstance(parsed, AgentAnswer) else None,
            **tokens(state, raw),
        }

    async def verify(state: AgentState) -> dict:
        draft_answer = AgentAnswer.model_validate(state["draft"]) if state.get("draft") else None
        report = verify_answer(draft_answer, collect_evidence(state["messages"]))
        update: dict = {"report": report.model_dump(), "first_report": state.get("first_report") or report.model_dump()}
        if not report.passed:
            failures = state.get("verify_failures", 0) + 1
            update["verify_failures"] = failures
            if can_retry(failures, state.get("stop_reason")):
                update["messages"] = [HumanMessage(feedback_message(report))]
                update["retries"] = state.get("retries", 0) + 1
        return update

    def after_verify(state: AgentState) -> str:
        if state["report"]["passed"]:
            return "answer"
        if can_retry(state.get("verify_failures", 0), state.get("stop_reason")):
            return "plan"
        return "not_enough_evidence"

    async def answer(state: AgentState) -> dict:
        draft_answer = AgentAnswer.model_validate(state["draft"])
        report = VerificationReport.model_validate(state["report"])
        status = "answered" if draft_answer.enough_evidence else "not_enough_evidence"
        return {
            "result": result_of(state, status, draft_answer, report),
            "messages": _final_message(state["messages"], draft_answer.summary),
        }

    async def not_enough_evidence(state: AgentState) -> dict:
        report = VerificationReport.model_validate(state["report"]) if state.get("report") else None
        draft_answer = AgentAnswer.model_validate(state["draft"]) if state.get("draft") else None
        kept = [draft_answer.claims[i] for i in report.verified_claim_indexes] if draft_answer and report else []
        summary = NOT_ENOUGH_EVIDENCE if kept else "Not enough verified evidence to answer this question."
        final = AgentAnswer(summary=summary, claims=kept, enough_evidence=False)
        text = "\n".join([summary, *(f"- {c.text}" for c in kept)])
        return {
            "result": result_of(state, "not_enough_evidence", final, report),
            "messages": _final_message(state["messages"], text),
        }

    graph = StateGraph(AgentState)
    graph.add_node("start", start)
    graph.add_node("plan", plan)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_node("draft", draft)
    graph.add_node("verify", verify)
    graph.add_node("answer", answer)
    graph.add_node("not_enough_evidence", not_enough_evidence)

    graph.add_edge(START, "start")
    graph.add_edge("start", "plan")
    graph.add_conditional_edges("plan", after_plan, {"tools": "tools", "draft": "draft"})
    graph.add_edge("tools", "plan")
    graph.add_edge("draft", "verify")
    graph.add_conditional_edges(
        "verify", after_verify, {"answer": "answer", "plan": "plan", "not_enough_evidence": "not_enough_evidence"}
    )
    graph.add_edge("answer", END)
    graph.add_edge("not_enough_evidence", END)
    return graph.compile(checkpointer=checkpointer)

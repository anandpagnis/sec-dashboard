"""Run the agent and turn graph updates into a stream of step events for the API.

Two modes share the tools and the citation check:
- "plan" (agent/planner.py): plan, run steps in parallel without the model, write. The default in the app.
- "deep" (agent/graph.py): the open tool-calling loop; kept as a fallback and an evaluation baseline.
"""

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from rag import FilingRAG

from .graph import build_graph
from .llm import AgentConfig
from .planner import build_planner_graph
from .schemas import AgentResult
from .store import FilingStore
from .toolkit import FilingToolkit
from .tools import build_tools

PREVIEW_CHARS = 300
MODES = ("plan", "deep")
log = logging.getLogger("sec_dashboard.agent")


class AgentService:
    def __init__(
        self,
        model: BaseChatModel,
        store: FilingStore,
        checkpointer=None,
        limits: AgentConfig = AgentConfig(),
        rag: Optional[FilingRAG] = None,
        default_mode: str = "deep",
        prompt_version: Optional[str] = None,
    ):
        self.limits = limits
        self.default_mode = default_mode
        self.toolkit = FilingToolkit(store, rag)
        self.tools = build_tools(self.toolkit)
        checkpointer = checkpointer or InMemorySaver()
        self.graphs = {
            "deep": build_graph(model, self.tools, limits, checkpointer),
            "plan": build_planner_graph(model, self.toolkit, limits, checkpointer, prompt_version),
        }

    @property
    def graph(self):  # the deep graph, for callers written before modes existed
        return self.graphs["deep"]

    def _mode(self, mode: Optional[str]) -> str:
        mode = mode or self.default_mode
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; use one of {', '.join(MODES)}")
        return mode

    def _config(self, thread_id: str, mode: str) -> dict:
        return {
            # Each mode keeps its own conversation state, so the two graphs never share a thread.
            "configurable": {"thread_id": f"{mode}:{thread_id}"},
            "recursion_limit": 4 * self.limits.max_tool_rounds + 20,
            "run_name": f"filing-agent-{mode}",
            "tags": ["filing-agent", mode],
            "metadata": {"thread_id": thread_id, "mode": mode},
        }

    async def ask(self, question: str, thread_id: str, mode: Optional[str] = None) -> AgentResult:
        mode = self._mode(mode)
        state = await self.graphs[mode].ainvoke({"messages": [HumanMessage(question)]}, self._config(thread_id, mode))
        return AgentResult.model_validate(state["result"])

    async def stream(self, question: Optional[str], thread_id: str, mode: Optional[str] = None,
                     resume: Optional[str] = None) -> AsyncIterator[dict[str, Any]]:
        """Step events as they happen. Pass `resume` (and no question) to answer a "needs_input" event."""
        mode = self._mode(mode)
        payload = Command(resume=resume) if resume is not None else {"messages": [HumanMessage(question or "")]}
        started, last = time.perf_counter(), time.perf_counter()
        async for kind, data in self.graphs[mode].astream(payload, self._config(thread_id, mode), stream_mode=["updates", "custom"]):
            if kind == "custom":
                yield data
                continue
            for node, update in data.items():
                now = time.perf_counter()
                log.info("graph step", extra={"node": node, "mode": mode, "thread_id": thread_id,
                                              "step_ms": int((now - last) * 1000), "total_ms": int((now - started) * 1000)})
                last = now
                for event in events_for(node, update):
                    yield event


def events_for(node: str, update: Any) -> list[dict[str, Any]]:
    if node == "__interrupt__":
        return [{**(item.value if isinstance(item.value, dict) else {"question": str(item.value)}), "type": "needs_input"}
                for item in update]
    update = update or {}
    messages = update.get("messages") or []
    if node == "plan" and "plan" in update:  # plan mode
        return [{"type": "plan", "steps": update["plan"] or []}]
    if node == "plan":                       # deep mode
        return [
            {"type": "tool_call", "id": call["id"], "name": call["name"], "args": call["args"]}
            for m in messages if isinstance(m, AIMessage)
            for call in m.tool_calls
        ] + ([{"type": "limit", "reason": update["stop_reason"]}] if update.get("stop_reason") else [])
    if node == "execute":
        return [{"type": "step_result", **{k: r[k] for k in ("index", "action", "company", "ok", "error", "evidence_count")},
                 "preview": r["content"][:PREVIEW_CHARS]} for r in update.get("results") or []]
    if node == "tools":
        events = []
        for m in messages:
            if not isinstance(m, ToolMessage):
                continue
            artifact = m.artifact if isinstance(m.artifact, dict) else {}
            error = artifact.get("error") or (str(m.content) if m.status == "error" else None)
            events.append({
                "type": "tool_result", "id": m.tool_call_id, "name": m.name, "ok": error is None, "error": error,
                "evidence_count": len(artifact.get("evidence", [])), "preview": str(m.content)[:PREVIEW_CHARS],
            })
        return events
    if node in ("draft", "write"):
        draft = update.get("draft")
        return [{"type": "draft", "claims": len(draft["claims"]) if draft else 0, "parsed": draft is not None}]
    if node in ("verify", "check_support") and update.get("report"):
        report = update["report"]
        return [{
            "type": "verification",
            "check": "support" if node == "check_support" else "citations",
            "passed": report.get("passed", False),
            "citations_total": report.get("citations_total", 0),
            "citations_valid": report.get("citations_valid", 0),
            "failures": report.get("failures", []),
            "retrying": bool(update.get("feedback")) or any(isinstance(m, HumanMessage) for m in messages),
        }]
    if node in ("answer", "not_enough_evidence") and update.get("result"):
        return [{"type": "final", "result": update["result"]}]
    return []


def to_ndjson(event: dict) -> str:
    return json.dumps(event, default=str) + "\n"

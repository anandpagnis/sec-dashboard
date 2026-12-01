"""Run the agent and turn graph updates into a stream of step events for the API."""

import json
from typing import Any, AsyncIterator, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from rag import FilingRAG

from .graph import build_graph
from .llm import AgentConfig
from .schemas import AgentResult
from .store import FilingStore
from .toolkit import FilingToolkit
from .tools import build_tools

PREVIEW_CHARS = 300


class AgentService:
    def __init__(
        self,
        model: BaseChatModel,
        store: FilingStore,
        checkpointer=None,
        limits: AgentConfig = AgentConfig(),
        rag: Optional[FilingRAG] = None,
    ):
        self.limits = limits
        self.toolkit = FilingToolkit(store, rag)
        self.tools = build_tools(self.toolkit)
        self.graph = build_graph(model, self.tools, limits, checkpointer or InMemorySaver())

    def _config(self, thread_id: str) -> dict:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 4 * self.limits.max_tool_rounds + 20,
            "run_name": "filing-agent",
            "tags": ["filing-agent"],
            "metadata": {"thread_id": thread_id},
        }

    async def ask(self, question: str, thread_id: str) -> AgentResult:
        state = await self.graph.ainvoke({"messages": [HumanMessage(question)]}, self._config(thread_id))
        return AgentResult.model_validate(state["result"])

    async def stream(self, question: str, thread_id: str) -> AsyncIterator[dict[str, Any]]:
        updates = self.graph.astream(
            {"messages": [HumanMessage(question)]}, self._config(thread_id), stream_mode="updates"
        )
        async for chunk in updates:
            for node, update in chunk.items():
                for event in events_for(node, update or {}):
                    yield event


def events_for(node: str, update: dict) -> list[dict[str, Any]]:
    messages = update.get("messages") or []
    if node == "plan":
        return [
            {"type": "tool_call", "id": call["id"], "name": call["name"], "args": call["args"]}
            for m in messages if isinstance(m, AIMessage)
            for call in m.tool_calls
        ] + ([{"type": "limit", "reason": update["stop_reason"]}] if update.get("stop_reason") else [])
    if node == "tools":
        events = []
        for m in messages:
            if not isinstance(m, ToolMessage):
                continue
            artifact = m.artifact if isinstance(m.artifact, dict) else {}
            error = artifact.get("error") or (str(m.content) if m.status == "error" else None)
            events.append({
                "type": "tool_result",
                "id": m.tool_call_id,
                "name": m.name,
                "ok": error is None,
                "error": error,
                "evidence_count": len(artifact.get("evidence", [])),
                "preview": str(m.content)[:PREVIEW_CHARS],
            })
        return events
    if node == "draft":
        draft = update.get("draft")
        return [{"type": "draft", "claims": len(draft["claims"]) if draft else 0, "parsed": draft is not None}]
    if node == "verify":
        report = update.get("report") or {}
        return [{
            "type": "verification",
            "passed": report.get("passed", False),
            "citations_total": report.get("citations_total", 0),
            "citations_valid": report.get("citations_valid", 0),
            "failures": report.get("failures", []),
            "retrying": any(isinstance(m, HumanMessage) for m in messages),
        }]
    if node in ("answer", "not_enough_evidence") and update.get("result"):
        return [{"type": "final", "result": update["result"]}]
    return []


def to_ndjson(event: dict) -> str:
    return json.dumps(event, default=str) + "\n"

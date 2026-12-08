"""POST /api/agent/ask: run the multi-step agent and stream its steps.

The response is newline-delimited JSON (one event per line). In "plan" mode (the default): ``start``,
``plan``, ``progress`` and ``step_result`` events, ``draft``, ``verification``, then ``final`` with the
verified answer. "deep" mode streams ``tool_call`` and ``tool_result`` events instead of plan steps.
If the agent cannot find a company it streams ``needs_input`` with options; send the choice back as
``resume`` with the same ``thread_id``. Send ``"stream": false`` to get only the final result.

The existing ``/api/ask`` single-pass RAG endpoint is unchanged and stays the fast default.
"""

import os
import uuid
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import deps
from agent.llm import AgentConfig, chat_model_from_env
from agent.service import AgentService, to_ndjson

router = APIRouter()
_service: Optional[AgentService] = None
_sqlite_conn = None


class AgentAskRequest(BaseModel):
    question: Optional[str] = None
    thread_id: Optional[str] = Field(None, description="Reuse to ask follow-up questions in the same conversation.")
    stream: bool = True
    mode: Optional[Literal["plan", "deep"]] = Field(None, description="plan (default): fewer model calls; deep: open tool loop.")
    resume: Optional[str] = Field(None, description="Answer to a needs_input event, with the same thread_id.")


async def _checkpointer():
    global _sqlite_conn
    path = os.getenv("AGENT_CHECKPOINT_DB")
    if not path:
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    _sqlite_conn = await aiosqlite.connect(path)
    return AsyncSqliteSaver(_sqlite_conn)


async def close_agent_service() -> None:
    """Close the SQLite connection on shutdown; its worker thread otherwise keeps the process alive."""
    global _service, _sqlite_conn
    if _sqlite_conn is not None:
        await _sqlite_conn.close()
    _service = _sqlite_conn = None


async def get_agent_service() -> AgentService:
    """Built once from environment variables (see agent/llm.py)."""
    global _service
    if _service is None:
        toolkit = deps.get_toolkit()
        try:
            model = chat_model_from_env()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Agent model is not configured: {exc}") from exc
        _service = AgentService(model, toolkit.store, await _checkpointer(), AgentConfig.from_env(),
                                rag=toolkit.rag, default_mode="plan")
    return _service


def _explain(exc: Exception) -> str:
    """Turn a failure to reach the model into a message that says what to do."""
    import httpx

    text = str(exc)
    if "429" in text or "rate limit" in text.lower():
        return ("The model provider's free-tier limit was reached (Groq allows about 8,000 tokens a minute). "
                "Wait a minute and ask again.")
    if "api_key" in text.lower() or "401" in text:
        return "The model provider rejected the API key. Check GROQ_API_KEY (free at console.groq.com)."
    if isinstance(exc, (httpx.ConnectError, ConnectionError)):
        from agent.llm import provider_name

        provider = provider_name()
        model = os.getenv("AGENT_MODEL") or ("qwen3:8b" if provider == "ollama" else "the configured model")
        if provider == "ollama":
            return (f"Could not reach Ollama ({exc}). Start it with `OLLAMA_CONTEXT_LENGTH=32768 ollama serve` "
                    f"and download the model with `ollama pull {model}`.")
        return f"Could not reach the {provider} model {model} ({exc}). Check the network connection and API key."
    return str(exc)


@router.post("/agent/ask")
async def agent_ask(payload: AgentAskRequest, service: AgentService = Depends(get_agent_service)):
    question = (payload.question or "").strip()
    if payload.resume is not None and not payload.thread_id:
        raise HTTPException(status_code=400, detail="resume needs the thread_id of the conversation being resumed")
    if payload.resume is None and not question:
        raise HTTPException(status_code=400, detail="Question is required")
    thread_id = payload.thread_id or uuid.uuid4().hex

    if not payload.stream:
        if payload.resume is not None:
            raise HTTPException(status_code=400, detail="resume works with streaming responses")
        result = await service.ask(question, thread_id, payload.mode)
        return {"thread_id": thread_id, "result": result.model_dump(mode="json")}

    async def events():
        yield to_ndjson({"type": "start", "thread_id": thread_id})
        try:
            async for event in service.stream(question or None, thread_id, payload.mode, payload.resume):
                yield to_ndjson(event)
        except Exception as exc:  # report failures in-band; the HTTP status is already sent
            yield to_ndjson({"type": "error", "message": _explain(exc)})

    return StreamingResponse(events(), media_type="application/x-ndjson")

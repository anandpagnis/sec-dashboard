"""POST /api/agent/ask: run the multi-step agent and stream its steps.

The response is newline-delimited JSON (one event per line): ``start``, then ``tool_call``,
``tool_result``, ``draft`` and ``verification`` events as they happen, then ``final`` with the
verified answer. Send ``"stream": false`` to get only the final result.

The existing ``/api/ask`` single-pass RAG endpoint is unchanged and stays the fast default.
"""

import os
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent.llm import AgentConfig, chat_model_from_env
from agent.service import AgentService, to_ndjson
from agent.store import FixtureFilingStore, SECFilingStore

router = APIRouter()
_service: Optional[AgentService] = None
_sqlite_conn = None


class AgentAskRequest(BaseModel):
    question: str = Field(min_length=1)
    thread_id: Optional[str] = Field(None, description="Reuse to ask follow-up questions in the same conversation.")
    stream: bool = True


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
        from routes import filings

        fixtures = os.getenv("AGENT_FIXTURES_DIR")
        store = FixtureFilingStore(Path(fixtures)) if fixtures else SECFilingStore()
        try:
            model = chat_model_from_env()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Agent model is not configured: {exc}") from exc
        _service = AgentService(model, store, await _checkpointer(), AgentConfig.from_env(), rag=filings.rag)
    return _service


def _explain(exc: Exception) -> str:
    """Turn a failure to reach the model into a message that says what to do."""
    import httpx

    if isinstance(exc, (httpx.ConnectError, ConnectionError)):
        provider = os.getenv("AGENT_PROVIDER", "ollama")
        model = os.getenv("AGENT_MODEL") or ("qwen3:8b" if provider == "ollama" else "the configured model")
        if provider == "ollama":
            return (f"Could not reach Ollama ({exc}). Start it with `OLLAMA_CONTEXT_LENGTH=32768 ollama serve` "
                    f"and download the model with `ollama pull {model}`.")
        return f"Could not reach the {provider} model {model} ({exc}). Check the network connection and API key."
    return str(exc)


@router.post("/agent/ask")
async def agent_ask(payload: AgentAskRequest, service: AgentService = Depends(get_agent_service)):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is required")
    thread_id = payload.thread_id or uuid.uuid4().hex

    if not payload.stream:
        result = await service.ask(question, thread_id)
        return {"thread_id": thread_id, "result": result.model_dump(mode="json")}

    async def events():
        yield to_ndjson({"type": "start", "thread_id": thread_id})
        try:
            async for event in service.stream(question, thread_id):
                yield to_ndjson(event)
        except Exception as exc:  # report failures in-band; the HTTP status is already sent
            yield to_ndjson({"type": "error", "message": _explain(exc)})

    return StreamingResponse(events(), media_type="application/x-ndjson")

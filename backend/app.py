import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import deps
from agent.store import FilingNotFound
from agent.toolkit import ToolInputError
from logging_setup import configure_logging, request_id_var
from routes.agent import close_agent_service
from routes.agent import router as agent_router
from routes.companies import router as companies_router
from routes.filings import router

configure_logging()
log = logging.getLogger("sec_dashboard.http")


@asynccontextmanager
async def lifespan(app: FastAPI):
    deps.get_toolkit()  # opens the database and gives the Q&A its persistent embedding store
    yield
    await close_agent_service()


app = FastAPI(
    title="SEC 10-K Research Dashboard API",
    version="1.1.0",
    description="Search and analyze SEC 10-K filings",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Give every request an ID (or keep the caller's X-Request-ID), log it, and return it in a header."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    token = request_id_var.set(request_id)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("request failed", extra={"method": request.method, "path": request.url.path})
        raise
    finally:
        request_id_var.reset(token)
    response.headers["X-Request-ID"] = request_id
    log.info("request", extra={"request_id": request_id, "method": request.method, "path": request.url.path,
                               "status": response.status_code, "duration_ms": int((time.perf_counter() - started) * 1000)})
    return response


def _error(status: int, code: str, message, request: Request) -> JSONResponse:
    request_id = request_id_var.get()
    if request_id == "-":
        request_id = request.headers.get("X-Request-ID", "-")
    # "detail" stays for existing clients; "error" is the consistent envelope.
    return JSONResponse(status_code=status, content={
        "detail": message, "error": {"code": code, "message": message if isinstance(message, str) else "Invalid request",
                                     "request_id": request_id}})


@app.exception_handler(ToolInputError)
async def bad_input(request: Request, exc: ToolInputError):
    return _error(400, "bad_request", str(exc), request)


@app.exception_handler(FilingNotFound)
async def not_found(request: Request, exc: FilingNotFound):
    return _error(404, "not_found", str(exc), request)


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    codes = {400: "bad_request", 404: "not_found", 502: "upstream_error", 503: "unavailable"}
    return _error(exc.status_code, codes.get(exc.status_code, "error"), exc.detail, request)


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, exc: RequestValidationError):
    return _error(422, "validation_error", exc.errors(), request)


@app.exception_handler(httpx.HTTPError)
async def upstream(request: Request, exc: httpx.HTTPError):
    return _error(502, "upstream_error", f"An upstream service failed: {exc}", request)


app.include_router(router, prefix="/api")
app.include_router(agent_router, prefix="/api")
app.include_router(companies_router, prefix="/api")


@app.get("/")
async def root():
    return {"status": "ok", "message": "SEC 10-K Dashboard API"}


@app.get("/health")
async def health():
    """Whether the model server answers, database size, and how often the cache saved an SEC request."""
    from agent.llm import default_chat_model_name, provider_name
    from sec_client import ollama_base_url

    provider = provider_name()
    reachable = None
    if provider == "ollama":
        try:
            async with httpx.AsyncClient(timeout=1.0) as client:
                reachable = (await client.get(f"{ollama_base_url()}/api/tags")).status_code == 200
        except httpx.HTTPError:
            reachable = False
    store = deps.get_toolkit().store
    lookups = store.hits + store.misses
    return {
        "status": "healthy",
        "model": {"provider": provider, "name": default_chat_model_name(), "reachable": reachable,
                  "api_key_set": bool(os.getenv("GROQ_API_KEY")) if provider == "groq" else None},
        "database": {"path": str(deps.get_database().path), "size_bytes": deps.get_database().size_bytes()},
        "cache": {"hits": store.hits, "misses": store.misses, "hit_rate": round(store.hits / lookups, 3) if lookups else None},
    }

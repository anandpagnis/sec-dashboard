"""Phase 0 on your Mac: compare local models on the labeled real questions.

    python -m evals.bakeoff --models qwen3.5:4b,qwen3:4b,qwen3:8b

For each model: accuracy, seconds per question (median and 95th percentile), model calls, and the
memory Ollama reports while the model is loaded (weights plus conversation memory). Pull the models
first (`ollama pull <name>`). Prints a table to paste into docs/decisions/0003-model-bakeoff.md.
"""

import argparse
import asyncio
import os
from pathlib import Path

import httpx

from sec_client import ollama_base_url

from .metrics import summarize
from .run_eval import Runner, load_questions

QUESTIONS = Path(__file__).with_name("questions") / "real_smoke.jsonl"


async def loaded_memory_gb(model: str) -> float | None:
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            running = (await client.get(f"{ollama_base_url()}/api/ps")).json().get("models", [])
    except httpx.HTTPError:
        return None
    sizes = [m.get("size", 0) for m in running if m.get("name", "").startswith(model) or m.get("model", "").startswith(model)]
    return round(max(sizes) / 1024 ** 3, 1) if sizes else None


async def main(args) -> None:
    from agent.llm import AgentConfig
    from agent.store import SECFilingStore, SQLiteFilingStore
    from db import Database
    from db.database import EmbeddingStore
    from rag import FilingRAG
    from sec_client import SECClient

    db = Database()
    store = SQLiteFilingStore(SECFilingStore(), db)
    questions = load_questions(args.questions, "all")
    lines = ["| Model | Accuracy (simple) | Accuracy (multi-step) | Trick questions declined | Median seconds | "
             "95th percentile seconds | Model calls | Memory in use |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        os.environ["AGENT_MODEL"] = model
        os.environ["LOCAL_LLM_MODEL"] = model
        runner = Runner("planner", store, FilingRAG(SECClient(), EmbeddingStore(db)), AgentConfig.from_env())
        rows, memory = [], None
        for q in questions:
            rows.append(await runner.run(q))
            memory = memory or await loaded_memory_gb(model)
            print(f"[{model}] {q['id']}: {'error' if rows[-1].get('error') else rows[-1].get('correct')} ({rows[-1]['latency_ms']} ms)")
        s = summarize(rows)
        pct = lambda v: "n/a" if v is None else f"{v * 100:.0f}%"  # noqa: E731
        num = lambda v: "n/a" if v is None else f"{v:.1f}"  # noqa: E731
        lines.append(f"| {model} | {pct(s['accuracy_simple'])} | {pct(s['accuracy_multi_step'])} | {pct(s['trick_decline_accuracy'])} | "
                     f"{num(s['latency_p50_s'])} | {num(s['latency_p95_s'])} | {num(s['mean_model_calls'])} | "
                     f"{'n/a' if memory is None else f'{memory} GB'} |")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="qwen3.5:4b,qwen3:4b")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    asyncio.run(main(parser.parse_args()))

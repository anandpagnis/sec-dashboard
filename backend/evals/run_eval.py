"""Run one configuration over a question file and write per-question rows plus a summary.

Examples, from backend/:
    python -m evals.run_eval --config planner --store sec --questions evals/questions/real_smoke.jsonl --split all
    python -m evals.run_eval --config graph --store fixtures --questions evals/questions/fixture_questions.jsonl
    python -m evals.run_eval --config rag --store sec --questions evals/questions/real_smoke.jsonl --split all

Configurations:
    rag       today's single-pass RAG (/api/ask). It answers from one filing (the question's rag_filing).
    baseline  LangChain create_agent with the same tools, no verify loop.
    graph     the open tool loop with the citation check ("deep" mode).
    planner   plan, execute in parallel, write, check ("plan" mode, the app's default).
All configurations use the same chat model by default (see agent/llm.py), so the comparison is fair.
The "sec" store keeps filings and figures in the SQLite database, so repeat runs are fast.
"""

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from langgraph.checkpoint.memory import InMemorySaver

from agent.baseline import build_baseline_agent, run_baseline
from agent.llm import AgentConfig, chat_model_from_env
from agent.retriever import FilingRetriever
from agent.schemas import AgentResult, VerificationReport
from agent.service import AgentService
from agent.store import FilingStore, FixtureFilingStore, SECFilingStore, SQLiteFilingStore
from agent.toolkit import FilingToolkit
from agent.tools import build_tools
from agent.verify import normalize_text
from rag import FilingRAG
from sec_client import SECClient

from .metrics import score, summarize

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "data"
RAG_DECLINE = "does not contain sufficient evidence"


def load_questions(path: Path, split: Optional[str]) -> list[dict]:
    questions = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [q for q in questions if split in (None, "all") or q.get("split", "dev") == split]


def answer_text(result: AgentResult) -> str:
    return "\n".join([result.answer.summary, *(c.text for c in result.answer.claims)])


def citation_counts(report: Optional[VerificationReport]) -> Optional[dict]:
    return {"total": report.citations_total, "valid": report.citations_valid} if report else None


def shown_counts(result: AgentResult) -> dict:
    """The graph only shows claims that passed verification, so every shown citation is valid."""
    n = sum(len(c.citations) for c in result.answer.claims)
    return {"total": n, "valid": n}


async def retrieval_hit(check: dict, question: str, store: FilingStore, rag: FilingRAG) -> Optional[bool]:
    filing = await store.get_filing(check["company"], check.get("fiscal_year"))
    docs = await FilingRetriever(rag=rag, filing=filing, k=3).ainvoke(question)
    needle = normalize_text(check["must_contain"]).lower()
    return any(needle in normalize_text(d.page_content).lower() for d in docs)


class Runner:
    def __init__(self, config: str, store: FilingStore, rag: FilingRAG, limits: AgentConfig):
        self.config, self.store, self.rag, self.limits = config, store, rag, limits
        if config in ("graph", "planner", "baseline"):
            model = chat_model_from_env()
            if config in ("graph", "planner"):
                self.service = AgentService(model, store, InMemorySaver(), limits, rag,
                                            default_mode="plan" if config == "planner" else "deep")
            else:
                self.agent = build_baseline_agent(model, build_tools(FilingToolkit(store, rag)), InMemorySaver())

    async def run(self, q: dict) -> dict[str, Any]:
        row: dict[str, Any] = {"id": q["id"], "kind": q["kind"], "split": q.get("split", "dev"), "config": self.config}
        started = time.perf_counter()
        try:
            if self.config == "rag":
                target = q.get("rag_filing") or {}
                filing = await self.store.get_filing(target["company"], target.get("fiscal_year"))
                answer = await self.rag.answer(q["question"], filing)
                text = answer.answer
                row.update(declined=RAG_DECLINE in text.lower(), steps=1, answer=text, used_local_llm=answer.used_local_llm)
            else:
                thread = f"eval-{q['id']}-{uuid.uuid4().hex[:6]}"
                result = (await self.service.ask(q["question"], thread) if self.config in ("graph", "planner")
                          else await run_baseline(self.agent, q["question"], thread, self.limits))
                text = answer_text(result)
                row.update(
                    declined=result.status == "not_enough_evidence", steps=result.tool_rounds, answer=text,
                    citations_first_draft=citation_counts(result.first_draft_verification),
                    citations_shown=citation_counts(result.verification) if self.config == "baseline" else shown_counts(result),
                    verified=result.verification.passed if result.verification else None,
                    tokens=result.input_tokens + result.output_tokens, cost_usd=result.estimated_cost_usd,
                    stop_reason=result.stop_reason, model_calls=result.model_calls,
                )
            row.update(score(q, text, row["declined"]))
        except Exception as exc:  # keep going; errors are counted in the summary
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["latency_ms"] = int((time.perf_counter() - started) * 1000)
        if q.get("retrieval_check") and "error" not in row:
            row["retrieval_top3_hit"] = await retrieval_hit(q["retrieval_check"], q["question"], self.store, self.rag)
        return row


async def main(args: argparse.Namespace) -> None:
    from db import Database

    store: FilingStore = (FixtureFilingStore(args.fixtures) if args.store == "fixtures"
                          else SQLiteFilingStore(SECFilingStore(), Database()))
    runner = Runner(args.config, store, FilingRAG(SECClient()), AgentConfig.from_env())
    questions = load_questions(args.questions, args.split)
    rows = []
    for n, q in enumerate(questions):
        if n and args.pause:
            await asyncio.sleep(args.pause)  # stay under a free tier's per-minute token limit
        row = await runner.run(q)
        rows.append(row)
        status = row.get("error") or ("correct" if row.get("correct") else "unscored" if not row.get("scored") else "wrong")
        print(f"[{args.config}] {q['id']}: {status} ({row['latency_ms']} ms)")
    summary = summarize(rows)
    out = args.out or Path("evals/results") / f"{args.config}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": args.config, "questions_file": str(args.questions), "split": args.split,
                               "summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", choices=["rag", "baseline", "graph", "planner"], required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--split", default="dev", help="dev, heldout or all")
    parser.add_argument("--store", choices=["fixtures", "sec"], default="sec")
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pause", type=float, default=0, help="seconds to wait between questions (free-tier rate limits)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(main(parse_args()))

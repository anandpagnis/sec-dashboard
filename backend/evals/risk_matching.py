"""Precision and recall of the risk factor matcher on hand-labeled heading pairs.

    python -m evals.risk_matching                         # live SEC data (cached in the SQLite database)
    python -m evals.risk_matching --filings DIR           # saved filings: DIR/<TICKER>/<year>.json
    python -m evals.risk_matching --embeddings --thresholds 0.80,0.85,0.90   # needs Ollama + nomic-embed-text

Each labeled pair says whether an old and a new heading are the same risk. The matcher predicts
"same" when it pairs them. Labels in evals/risk_pairs.jsonl were made by reading both headings; the
candidates came from the matcher's own shortlist, which favors it, so add pairs you find by reading
filings to make the numbers stricter.
"""

import argparse
import asyncio
import json
import os
from collections import defaultdict
from pathlib import Path

from agent import toolkit as tk

PAIRS = Path(__file__).with_name("risk_pairs.jsonl")


def score(predicted: dict[tuple, bool], labels: list[dict]) -> dict:
    tp = sum(1 for l in labels if l["same_risk"] and predicted[l["key"]])
    fp = sum(1 for l in labels if not l["same_risk"] and predicted[l["key"]])
    fn = sum(1 for l in labels if l["same_risk"] and not predicted[l["key"]])
    tn = len(labels) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    return {"pairs": len(labels), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1}


def evaluate(blocks: dict, labels: list[dict], method: str, vectors: dict | None = None) -> dict:
    predicted = {}
    for (company, y0, y1), (old, new) in blocks.items():
        matches = {(i, j) for i, j, *_ in tk.match_risks(old, new, method=method, vectors=(vectors or {}).get((company, y0, y1)))}
        old_index = {h: i for i, (h, _, _) in enumerate(old)}
        new_index = {h: j for j, (h, _, _) in enumerate(new)}
        for label in labels:
            if (label["company"], label["from_year"], label["to_year"]) == (company, y0, y1):
                i, j = old_index.get(label["old_heading"]), new_index.get(label["new_heading"])
                if i is None or j is None:
                    raise SystemExit(f"Heading not found in {company} filings: {label['old_heading'][:60]!r}")
                predicted[label["key"]] = (i, j) in matches
    return score(predicted, labels)


async def load_blocks(labels: list[dict], filings_dir: str | None) -> dict:
    from agent.store import FixtureFilingStore, SECFilingStore, SQLiteFilingStore
    from db import Database

    store = FixtureFilingStore(filings_dir) if filings_dir else SQLiteFilingStore(SECFilingStore(), Database())
    out = {}
    for company, y0, y1 in sorted({(l["company"], l["from_year"], l["to_year"]) for l in labels}):
        old, new = await store.get_filing(company, y0), await store.get_filing(company, y1)
        out[(company, y0, y1)] = (tk._risk_blocks(old.risk_factors), tk._risk_blocks(new.risk_factors))
    return out


async def load_vectors(blocks: dict) -> dict:
    from rag import FilingRAG
    from sec_client import SECClient

    rag, out = FilingRAG(SECClient()), {}
    for key, (old, new) in blocks.items():
        texts = [f"{h}. {body[:300]}" for h, _, body in old + new]
        vectors = await rag._embed_many(texts, os.getenv("LOCAL_EMBED_MODEL", "nomic-embed-text"))
        out[key] = (vectors[:len(old)], vectors[len(old):])
    return out


def fmt(value) -> str:
    return "n/a" if value is None else f"{value:.2f}"


async def main(args) -> None:
    labels = [json.loads(line) for line in PAIRS.read_text().splitlines() if line.strip()]
    for n, label in enumerate(labels):
        label["key"] = n
    blocks = await load_blocks(labels, args.filings)
    rows = [("greedy", evaluate(blocks, labels, "greedy")), ("optimal", evaluate(blocks, labels, "optimal"))]
    if args.embeddings:
        vectors = await load_vectors(blocks)
        for threshold in [float(t) for t in args.thresholds.split(",")]:
            tk.EMBEDDING_MATCH = threshold
            rows.append((f"optimal + meaning >= {threshold}", evaluate(blocks, labels, "optimal", vectors)))
    print("| Matcher | Precision | Recall | F1 | TP | FP | FN | TN |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, s in rows:
        print(f"| {name} | {fmt(s['precision'])} | {fmt(s['recall'])} | {fmt(s['f1'])} | {s['tp']} | {s['fp']} | {s['fn']} | {s['tn']} |")
    by_company = defaultdict(int)
    for label in labels:
        by_company[label["company"]] += 1
    print(f"\n{len(labels)} labeled pairs: " + ", ".join(f"{c} {n}" for c, n in sorted(by_company.items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--filings", help="directory of saved filings instead of live SEC data")
    parser.add_argument("--embeddings", action="store_true", help="also test matching by meaning (needs Ollama)")
    parser.add_argument("--thresholds", default="0.80,0.85,0.90")
    asyncio.run(main(parser.parse_args()))

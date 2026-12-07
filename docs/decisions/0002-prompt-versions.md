# 2. Planner and writer prompt versions

Status: method ready; numbers to be filled from runs on the Mac.

## Context

The plan-execute-write agent uses two prompts: the planner (turns a question into research steps) and
the writer (turns results into a cited answer). Small local models are sensitive to prompt length and
wording, and every word is re-sent with each call.

## Versions

- **v1:** explicit list of actions and metrics, rules for citations and rounding (`agent/prompts.py`).
- **v2:** the same content, about half as long.

## How to compare

```bash
cd backend
AGENT_PROMPT_VERSION=v1 python -m evals.run_eval --config planner --store sec --questions evals/questions/real_smoke.jsonl --split all --out evals/results/planner-v1.json
AGENT_PROMPT_VERSION=v2 python -m evals.run_eval --config planner --store sec --questions evals/questions/real_smoke.jsonl --split all --out evals/results/planner-v2.json
python -m evals.report evals/results/planner-v1.json evals/results/planner-v2.json
```

## Results

| Version | Accuracy (simple) | Accuracy (multi-step) | Trick questions declined | Citation validity (first draft) | p95 latency |
| --- | --- | --- | --- | --- | --- |
| v1 | TBD | TBD | TBD | TBD | TBD |
| v2 | TBD | TBD | TBD | TBD | TBD |

## Decision

Keep v1 as the default until the numbers say otherwise. Tune on the dev split only; report the held-out split.

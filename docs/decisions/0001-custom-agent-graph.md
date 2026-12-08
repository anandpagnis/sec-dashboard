# 1. A custom LangGraph agent with a verify step, measured against create_agent

Status: proposed. Confirm or reverse once the evaluation table below has real numbers.

Update: a third design, plan then execute in parallel then write (`agent/planner.py`), is now the app's
default for small local models: 2 to 3 model calls per question instead of 4 to 8. The open tool loop
below remains as "deep" mode.

## Context

Single-pass RAG (`/api/ask`) answers from one filing in one retrieval pass. It does poorly on
questions that need several filings, several lookups or arithmetic, such as "How did gross margin
change from 2023 to 2025, and what risk factors were added in that period?"

The answers must be checkable: every quote and number has to trace back to a source.

## Options

1. **LangChain `create_agent`** (`langchain.agents`, LangChain 1.x): a prebuilt tool-calling loop with
   structured output. Little code, but nothing checks the answer before it is shown.
2. **Custom LangGraph graph**: plan, tools, draft, verify, then answer or "not enough evidence".
   More code, but the control flow is explicit.

## Decision

Build both on the same tools, prompt and answer schema. Ship the custom graph behind
`POST /api/agent/ask`, keep `create_agent` as the evaluation baseline, and keep single-pass RAG as the
fast default.

What the custom graph adds over `create_agent`:

- **Verify before showing.** A deterministic check (`agent/verify.py`) confirms every quote appears
  verbatim in a tool result, every number matches a returned or computed value, and every citation
  points at a source from this conversation. No model is involved in the check.
- **One retry with named failures**, then an explicit "not enough evidence" answer that keeps only
  the claims that passed.
- **Limits per question:** tool rounds (6), verify retries (1), and a token or dollar budget.
- **Step events** for the streaming endpoint (tool called, result, verification, final answer).

Also decided:

- Arithmetic happens in Python (`compute_ratio`, `compare_periods`), never in the model.
- A sixth tool, `compare_risk_factors`, compares risk factor headings between two years. The five
  planned tools could not answer "which risk factors were added" without the model comparing two
  long sections from memory.
- The final answer is requested through a separate structured-output call (`draft` node) rather than
  as a tool. This costs one extra model call per question.

## Results

Fill in from `python -m evals.report evals/results/*.json`. Run all three configurations with the
same underlying model; today's RAG path only supports Ollama, so either run the agents on the same
Ollama model or note the difference next to the numbers.

| Configuration | Accuracy (simple) | Accuracy (multi-step) | Citation validity (first draft) | p95 latency | Cost per question |
| --- | --- | --- | --- | --- | --- |
| Today's RAG | TBD | TBD | n/a | TBD | TBD |
| create_agent baseline | TBD | TBD | TBD | TBD | TBD |
| Custom graph (deep mode) | TBD | TBD | TBD | TBD | TBD |
| Plan, execute, write (default) | TBD | TBD | TBD | TBD | TBD |

**Measured, December 2026** (plan, execute, write only; Groq free tier, `openai/gpt-oss-120b`, live SEC data,
`evals/questions/real_smoke.jsonl`: 9 questions, 3 simple, 4 multi-step, 2 trick questions):

| Run | Simple | Multi-step | Trick questions declined | Citation validity (first draft) | Median | 95th percentile | Model calls |
| --- | --- | --- | --- | --- | --- | --- | --- |
| After the fixes in `docs/troubleshooting.md` | 100% | 100% | 100% | 100% | 1.7 s | 4.8 s | 2.2 |
| Final code, repeated | 100% | 75% | 100% | 100% | 2.7 s | 6.5 s | 2.2 |

These are development results: the same questions were used to find the bugs listed in
`docs/troubleshooting.md`, and the scorer was changed once after seeing results (a ratio written as a
percent). The one miss in the repeated run gave Apple's gross margin change correctly (up 2.58 points,
every citation verified) but not the two levels the label asks for; it is left as a miss. The other three
configurations have not been run on this set yet, and held-out questions are still to be written.

Citation validity is measured on the first draft. The custom graph only shows claims that passed
verification, so its shown answers are valid by construction; the first-draft rate and the
not-enough-evidence rate are the honest measures.

## Consequences

- The agent is slower and costs more than single-pass RAG. That is acceptable only if measured, and
  RAG stays the default.
- The verify step checks numbers and quotes, not reasoning. A claim can cite real values and still
  draw a wrong conclusion from them, and plain-language text in the summary is not string-checked.
- Bare whole numbers under 13 and four-digit years are not checked (they are usually counts and years).

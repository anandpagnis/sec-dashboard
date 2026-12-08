# 3. Default local model for an M1 Mac

Status: method ready; run on the Mac and fill in.

## Context

The agent must run on an M1 MacBook Air (8 GB or 16 GB). Memory is weights plus conversation memory
(the KV cache), which grows with the context window. Estimates for Qwen3 at 16-bit cache: about
144 KB per token, so 1.2 GB at 8,192 tokens.

## How to compare

```bash
ollama pull qwen3.5:4b && ollama pull qwen3:4b      # add qwen3:8b on 16 GB
cd backend && python -m evals.bakeoff --models qwen3.5:4b,qwen3:4b
```

## Results

| Model | Accuracy (simple) | Accuracy (multi-step) | Trick questions declined | Median seconds | 95th percentile seconds | Model calls | Memory in use |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3.5:4b | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| qwen3:4b | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## Decision

`qwen3.5:4b` is the default for 8 GB and 16 GB Macs (`agent/llm.py::memory_profile`) pending these numbers.

## Update, December 2026: a free remote model by default

Status: decided.

A local model froze an M1 MacBook Air while the user built a Company Brief, which defeats the point of a
quick research tool. When `GROQ_API_KEY` is set, the app now uses Groq's free tier
(`agent/llm.py::REMOTE_DEFAULTS`); Ollama remains the offline fallback.

- Model: `openai/gpt-oss-120b`, an open-weight model. Of the free Groq models tried, it was the only one
  that produced valid tool calls for the planner's structured output. Reasoning effort is `low` for speed
  (`AGENT_REASONING_EFFORT`).
- Limits: about 8,000 tokens a minute and about 1,000 requests a day on the free tier. A burst of
  questions can wait for the next minute; the error message says so.
- Results: see decision 1 (8 or 9 of 9 labeled questions correct, 100% first-draft citation validity,
  median 1.7 to 2.7 seconds per question).
- Trade-off: questions and filing excerpts are sent to Groq. Use Ollama when that is not acceptable.


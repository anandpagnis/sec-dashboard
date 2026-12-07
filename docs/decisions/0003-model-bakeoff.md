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

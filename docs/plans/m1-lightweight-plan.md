# Plan: a lightweight research agent that runs well on an M1 Mac

Goal: quick market research on one company, run entirely on an M1 MacBook Air (8 GB or 16 GB of
memory), with no paid services required. Each phase below is usable on its own.

## The principle: compute in code, write with the model

On an M1 the language model is the slow, memory-hungry part. Everything that code can do (fetching
filings, reading XBRL numbers, ratios, year-over-year changes, comparing risk factors, checking
citations) stays in Python. The model only plans and writes short summaries over small, prepared
inputs. Fewer and smaller model calls make the app faster, lighter and more accurate.

## Where memory goes today

The model needs memory for its weights plus working memory for the conversation (the "KV cache"),
which grows with the context window. Estimates for Qwen3 at 16-bit cache, from its published
architecture (36 layers, 8 key-value heads, 128 dimensions: about 144 KB per token of context):

| Model | Weights | + 8,192-token context | + 32,768-token context (current default) |
| --- | --- | --- | --- |
| qwen3:4b | ~2.5 GB | ~3.7 GB | ~7.3 GB |
| qwen3:8b (current default) | ~5.2 GB | ~6.4 GB | ~10 GB |
| qwen3.5:4b | ~3.4 GB | check with `ollama ps` | check with `ollama ps` |

Setting the cache to 8-bit (below) roughly halves the context columns. Conclusion: the current
default (8B model, 32k context) is too heavy for an 8 GB M1 and tight on 16 GB. A 4B model with an
8k context fits both.

Python itself is small: the backend's packages take 172 MB on disk, of which about 55 MB are the
hosted-model clients (OpenAI, Anthropic, Groq) that a local-only setup does not need.

## Phase 0: measure on your Mac (about 30 minutes)

1. Check memory: `sysctl -n hw.memsize | awk '{print $1/1073741824 " GB"}'`.
2. Model bake-off on the 9 labeled real questions (`evals/questions/real_smoke.jsonl`), one model at a
   time: `qwen3.5:4b`, `qwen3:4b`, and `qwen3:8b` only on 16 GB. For each, record accuracy, seconds per
   question, and memory from `ollama ps` while it runs.
3. Pick the default model from the numbers, not from guides. Expected winner on an M1: `qwen3.5:4b`.

Done when: a short table of accuracy, latency and memory per model is in `docs/decisions/`.

## Phase 1: fit in memory (small changes)

- **Memory profile chosen automatically.** At startup, read the Mac's memory and pick the model and
  context: 8 GB uses a 4B model with an 8,192-token context; 16 GB uses the bake-off winner with
  8,192 or 16,384 tokens. Environment variables still override.
- **Smaller prompts, so 8k tokens is enough.** Passages trimmed to the sentences that match the
  question (about 800 characters instead of 2,000); `get_financial_statement` returns only the
  requested rows; shorter tool descriptions; older turns trimmed with LangChain's `trim_messages`.
- **Thinking off by default.** Qwen's "thinking" can add 1,000 or more tokens per step, roughly 1 to 2
  minutes on an M1. Keep it as an option for hard questions.
- **One chat model loaded at a time.** The Local Filing Q&A and the agent use the same model, so
  Ollama never holds two chat models in memory. Keep it loaded between questions.
- **Ollama settings for Apple Silicon:** `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`
  (halves the context memory; check `ollama ps` shows a smaller size, and fall back to the default if
  answers degrade), `OLLAMA_MAX_LOADED_MODELS=1`.
- **Saved SEC data.** Parsed filings and company facts are cached on disk (for example in
  `~/.sec-dashboard/cache`), so repeat research is instant and the SEC's rate limit (10 requests per
  second) is respected. The SEC contact string moves to an environment variable
  (`SEC_USER_AGENT`), since the SEC asks for real contact details.
- **Slimmer install.** Hosted-model packages move to an optional `requirements-hosted.txt`.

Done when: on your Mac, memory pressure in Activity Monitor stays green during an agent question,
and accuracy on the 9 questions is no worse than Phase 0.

## Phase 2: fewer model calls (LangGraph used properly)

Replace the open tool-calling loop with plan, then execute, then write:

1. **Plan (1 small model call):** the model returns a structured plan, a short list of steps chosen
   from fixed research actions (metric trend, ratio trend, risk factor changes, passage search) with
   company and years filled in.
2. **Execute (no model):** LangGraph runs the steps in parallel with its `Send` feature; each step
   is plain Python and returns sourced facts.
3. **Write (1 model call):** the model writes the answer from the facts only, as structured output.
4. **Verify (no model):** the existing citation check; one retry, then "not enough evidence".

That is 2 to 3 model calls per question instead of 4 to 8, each with a small prompt. Also:

- **Progress messages from inside each step** (LangGraph's `get_stream_writer`), such as "downloading
  the fiscal 2024 10-K", so the panel is never silent.
- **Retry and cache policies on nodes** for SEC hiccups, and **pausing to ask** (`interrupt`) when a
  ticker or year is ambiguous.
- **LangGraph Studio** (`langgraph.json` and `langgraph dev`) to watch the graph run step by step.
- The current loop stays available as a "deep" mode and as the evaluation baseline.

Done when: multi-step questions use at most 3 model calls, and accuracy and latency on the 9
questions beat Phase 1.

## Phase 3: one-click Company Brief

A one-page, cited report built mostly without the model, from free SEC data only:

| Section | Source (free) | Model needed? |
| --- | --- | --- |
| Profile and industry | SEC submissions (already fetched) | No |
| 5-year revenue, margins, cash flow, debt | XBRL company facts (already fetched) | No |
| Last four quarters | Quarterly values in the same company facts | No |
| Peers comparison | SEC XBRL "frames" (one metric for every company) and industry code | No |
| Risk factors added, removed, reworded | `compare_risk_factors` | No |
| Recent events | 8-K filings list (earnings releases, major events) | Short summary |
| Insider buying and selling | Form 4 filings | No |
| Mentions by other companies | SEC full-text search (already in `sec_client.py`, unused) | No |
| Summary paragraph | All of the above | One short call |

Tables and charts come straight from the data. The model writes only the summary and the
event summaries, each checked by the citation check. Export as Markdown or a printable page.

Done when: a brief for a cached company appears in under about 20 seconds on your Mac (first run
slower, while filings download).

## Phase 4: natural language processing without heavy libraries

Everything here uses the embedding model you already run in Ollama (`nomic-embed-text`, about
300 MB), plain Python, and NumPy. No PyTorch or transformers models.

1. **Search index saved to disk.** Embed each filing once, in batches through Ollama's `/api/embed`,
   and keep the vectors with LangChain's built-in `InMemoryVectorStore` (saved and loaded from a
   file). Today every question recomputes embeddings for every chunk.
2. **Risk factor comparison by meaning.** Add embedding similarity to today's heading and TF-IDF
   matching; label about 50 real heading pairs and report precision and recall.
3. **Year-over-year change score.** How much each section's wording changed from last year
   (TF-IDF cosine, already implemented for risk factors). Research known as "Lazy Prices" found that
   changes in 10-K wording carry signal about later performance.
4. **Tone of the management discussion.** Share of uncertain, negative and litigious words using the
   Loughran-McDonald finance word lists (a small word file; free for academic use), compared year
   over year.
5. **Checking text claims.** For claims without numbers, ask the local model one yes-or-no question:
   "does this passage support this claim?", calibrated on a small labeled set. No extra model.
6. **Optional better reranking.** A small cross-encoder model (about 80 MB) run through ONNX Runtime
   via the `fastembed` package, only if Phase 0 shows retrieval is the weak point. Measure recall at
   3 before and after.

## Phase 5: show the results

- Fill the results table in `docs/decisions/0001-custom-agent-graph.md` with real numbers from your
  Mac: accuracy, latency, memory, model calls per question.
- Optional LangSmith tracing for a demo link (cloud, free tier).

## Deliberately left out (too heavy for an M1)

- PyTorch-based models (FinBERT, BERTopic, DeBERTa entailment models).
- Running two chat models at once, or a 32,768-token context by default.
- Hosted vector databases and paid data services. Paid market data (stock prices, valuation
  multiples, news) from Financial Modeling Prep, Alpha Vantage or Finnhub can be added later as an
  optional extra; each has a free tier with a key.

## Order and rough effort

| Phase | Effort | Main benefit |
| --- | --- | --- |
| 0 Measure | 30 minutes on your Mac | Pick the model from evidence |
| 1 Fit in memory | about half a day | Runs smoothly on 8 GB and 16 GB |
| 2 Plan, execute, write | 1 to 2 days | Faster, more accurate, LangGraph used properly |
| 3 Company Brief | 2 days | The main product for quick research |
| 4 Lightweight NLP | 2 to 3 days | Better answers and clear NLP depth |
| 5 Show results | half a day | Real numbers for the resume |

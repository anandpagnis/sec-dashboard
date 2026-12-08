# Plan: a lightweight research agent that runs well on an M1 Mac

> **Update, December 2026:** in practice a local model still froze an M1 MacBook Air during the Company
> Brief. The default is now Groq's free tier (`openai/gpt-oss-120b`) whenever `GROQ_API_KEY` is set, with
> `LOCAL_EMBED_MODEL=none`, so the laptop only runs the web server and SQLite. Ollama stays as the offline
> option. See decision 3 and `docs/troubleshooting.md`.

Goal: quick market research on one company, run entirely on an M1 MacBook Air (8 GB or 16 GB of
memory), with no paid services required, while showing the skills a junior forward deployed engineer
role asks for. Each phase is usable on its own.

Out of scope on purpose: deployment, cloud platforms, Docker, Kubernetes, and pipelines that publish
anything. The job lists them; this project will not show them.

## Status

| Phase | State |
| --- | --- |
| 0 Measure | Ready to run on your Mac: `python -m evals.bakeoff` (needs Ollama, which this cloud container cannot run) |
| 1 Fit in memory | Built: memory profile, smaller prompts, history trimming, thinking off, one shared model, batched and saved embeddings, slimmer install |
| 2 SQL data layer | Built: migrations, import pipeline, window-function queries, read-only query tool, disk cache |
| 3 Plan, execute, write | Built: parallel steps, retry and cache policies, progress events, pausing to ask, support check, LangGraph Studio entry |
| 4 Company Brief | Built and checked on real Apple and Microsoft data; Markdown export and print |
| 5 Lightweight NLP | Built: risk matching measured at precision 0.96 and recall 0.93; change score; tone (needs the word list); embedding matching (threshold to calibrate on your Mac); reranker deferred until Phase 0 shows retrieval is the weak point |
| 6 Engineering quality | Built: resource endpoints, error format, request IDs, JSON logs, health details, robust SEC client, hand-written algorithms, replay tests, `make check` |
| 7 Show results | Problem statement, demo script, decision records; accuracy and latency numbers need the Phase 0 runs |

## The principle: compute in code, write with the model

On an M1 the language model is the slow, memory-hungry part. Everything that code can do (fetching
filings, reading XBRL numbers, ratios, year-over-year changes, comparing risk factors, checking
citations, database queries) stays in Python and SQL. The model only plans and writes short
summaries over small, prepared inputs. Fewer and smaller model calls make the app faster, lighter
and more accurate.

## How the plan covers the job requirements

| Job requirement | Where the project shows it |
| --- | --- |
| Python coding and debugging | Throughout; Phase 6 troubleshooting guide documents real bugs found and fixed |
| SQL, data processing, relational databases | Phase 2: SQLite schema, ingestion, window functions, read-only question-to-SQL tool |
| Building and using web APIs and integrations | Phase 6: resource endpoints, robust SEC client; existing streaming endpoint and MCP server |
| Data structures, algorithms, problem solving | Phase 6: optimal matching algorithm, rate limiter and cache written by hand, with tests |
| Git and continuous integration practices | Phase 6: one check command (lint and tests); the existing test workflow runs it on GitHub |
| AI applications: language models, prompt engineering, retrieval | Already built; Phases 3 to 5 deepen it; Phase 7 compares prompt versions with numbers |
| Troubleshooting, testing, production support skills | Phase 6: structured logs, health details, replayed-response tests, troubleshooting guide |
| Turning customer problems into solutions, prototypes | Phase 7: one-page problem statement, demo script, decision records |
| Cloud, containers, deployment | Not covered, by choice |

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
- **SEC contact details from an environment variable** (`SEC_USER_AGENT`), since the SEC asks for
  real contact details and the code has a placeholder.
- **Slimmer install.** Hosted-model packages move to an optional `requirements-hosted.txt`.

Done when: on your Mac, memory pressure in Activity Monitor stays green during an agent question,
and accuracy on the 9 questions is no worse than Phase 0.

## Phase 2: SQL data layer (new; the Company Brief builds on it)

One SQLite database file (for example `~/.sec-dashboard/sec.db`). SQLite is built into Python, so
there is no server to run and nothing to install.

- **Schema in versioned SQL files** (`backend/db/migrations/001_init.sql`, `002_...`), applied in
  order at startup: `companies`, `filings`, `facts` (one row per reported XBRL value: tag, unit,
  period start and end, value, accession number, form, filed date), `sections`, `chunks`,
  `risk_factors`. Indexes on the columns queries filter by, such as company, tag and period end.
- **Ingestion pipeline.** Load each company's XBRL facts and each parsed filing into the tables in
  one transaction, with batch inserts. Repeat runs skip what is already stored, so the database
  doubles as the disk cache: research on a company is instant the second time and respects the
  SEC's rate limit.
- **Business logic in SQL.** "The latest-filed annual value for each fiscal year" becomes one query
  with a window function (`ROW_NUMBER() OVER (PARTITION BY ... ORDER BY filed DESC)`), which picks
  the newest row within each group. Year-over-year change uses `LAG()`, and peer rankings use rank
  functions. `get_xbrl_metric` and `compare_periods` switch to these queries, and tests check they
  return exactly what today's Python returns.
- **A read-only question-to-SQL tool for the agent.** The model writes a SELECT query over the
  `facts` table, and the database enforces safety: a read-only connection, an authorizer callback
  (built into Python's `sqlite3`) that rejects anything except SELECT on allowed tables, and a row
  limit. Results carry accession numbers, so the citation check still applies. Measured on a small
  set of questions against the fixed tools, so the README can say how well it works.

Done when: the tools read from SQLite, results match the current tools on all tests, and a second
run on the same company makes no SEC requests.

## Phase 3: fewer model calls (LangGraph used properly)

Replace the open tool-calling loop with plan, then execute, then write:

1. **Plan (1 small model call):** the model returns a structured plan, a short list of steps chosen
   from fixed research actions (metric trend, ratio trend, risk factor changes, passage search,
   database query) with company and years filled in.
2. **Execute (no model):** LangGraph runs the steps in parallel with its `Send` feature; each step
   is plain Python or SQL and returns sourced facts.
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

## Phase 4: one-click Company Brief

A one-page, cited report built mostly without the model, from free SEC data stored in Phase 2:

| Section | Source (free) | Model needed? |
| --- | --- | --- |
| Profile and industry | SEC submissions (already fetched) | No |
| 5-year revenue, margins, cash flow, debt | `facts` table | No |
| Last four quarters | Quarterly rows in the same table | No |
| Peers comparison | SEC XBRL "frames" (one metric for every company) and industry code, ranked in SQL | No |
| Risk factors added, removed, reworded | `compare_risk_factors` | No |
| Recent events | 8-K filings list (earnings releases, major events) | Short summary |
| Insider buying and selling | Form 4 filings | No |
| Mentions by other companies | SEC full-text search (already in `sec_client.py`, unused) | No |
| Summary paragraph | All of the above | One short call |

Tables and charts come straight from the data. The model writes only the summary and the event
summaries, each checked by the citation check. Export as Markdown or a printable page.

Done when: a brief for a stored company appears in under about 20 seconds on your Mac (first run
slower, while filings download).

## Phase 5: natural language processing without heavy libraries

Everything here uses the embedding model you already run in Ollama (`nomic-embed-text`, about
300 MB), plain Python, and NumPy. No PyTorch or transformers models.

1. **Search index saved in the database.** Embed each filing once, in batches through Ollama's
   `/api/embed`, and store the vectors in the `chunks` table. Today every question recomputes
   embeddings for every chunk.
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

## Phase 6: engineering quality (new; APIs, algorithms, testing, troubleshooting)

- **Web API endpoints over the data.** Resource-style routes such as
  `GET /api/companies/{ticker}/metrics?metric=revenue&years=2023,2024,2025`,
  `GET /api/companies/{ticker}/risk-changes` and `GET /api/companies/{ticker}/brief`, with input
  validation, one consistent error format, pagination for lists, and request IDs. FastAPI documents
  them automatically at `/docs`.
- **A robust SEC client.** A rate limiter that keeps under the SEC's 10 requests per second, retries
  with growing waits on temporary errors, timeouts, and the contact string from `SEC_USER_AGENT`.
- **Algorithms written by hand, with tests:**
  - *Optimal one-to-one matching* (the Hungarian algorithm, which finds the best overall pairing)
    for risk factors, compared with today's greedy matching on the labeled pairs from Phase 5.
  - *Token-bucket rate limiter* (requests spend tokens that refill at a fixed rate) for the SEC
    client.
  - *Least-recently-used cache* for parsed filings held in memory.
- **Testing.** Integration tests that replay saved SEC responses (with the small `respx` library),
  so the full path from SEC data to answer is tested without the network; SQL tests on fixture
  data; linting with `ruff`; one `make check` command runs lint and all tests. The existing GitHub
  workflow runs the same command once the code is on GitHub.
- **Troubleshooting and support skills.** Structured logs (one JSON line per step, with request ID
  and timing); `/health` reports whether the model is reachable, database size and cache hit rate;
  and a troubleshooting guide in `docs/` that records each real bug found so far with its symptom,
  root cause, fix and test: the parser matching cross-references, the shutdown hang from an open
  database connection, the miscounted retries, the wrong statement table, and the truncated risk
  sections.

Done when: `make check` passes, the troubleshooting guide covers every bug found, and the new
endpoints appear at `/docs` with tests.

## Phase 7: show the results

- **Problem statement and demo script.** One page: who the user is (someone researching a company
  quickly), their pain points, what the tool does, and what was measured; plus a 3-minute demo
  script. This is the "customer problem to technical solution" story for interviews.
- **Prompt versions compared with numbers.** Two or three versions of the planner and writer
  prompts, scored on the 9 real questions, recorded in a decision record.
- Fill the results table in `docs/decisions/0001-custom-agent-graph.md` with real numbers from your
  Mac: accuracy, latency, memory, model calls per question.

## Deliberately left out

- Deployment, cloud platforms, Docker, Kubernetes, and pipelines that publish anything.
- PyTorch-based models (FinBERT, BERTopic, DeBERTa entailment models): too heavy for an M1.
- Running two chat models at once, or a 32,768-token context by default.
- Database servers (PostgreSQL) and hosted vector databases: SQLite is enough here.
- Paid data services. Stock prices, valuation multiples and news from Financial Modeling Prep, Alpha
  Vantage or Finnhub can be added later as an optional extra; each has a free tier with a key.

## Order and rough effort

| Phase | Effort | Main benefit |
| --- | --- | --- |
| 0 Measure | 30 minutes on your Mac | Pick the model from evidence |
| 1 Fit in memory | about half a day | Runs smoothly on 8 GB and 16 GB |
| 2 SQL data layer | 1 to 1.5 days | SQL skills; instant repeat research |
| 3 Plan, execute, write | 1 to 2 days | Faster, more accurate, LangGraph used properly |
| 4 Company Brief | 2 days | The main product for quick research |
| 5 Lightweight NLP | 2 to 3 days | Better answers and clear NLP depth |
| 6 Engineering quality | 1.5 to 2 days | API, algorithm, testing and troubleshooting skills |
| 7 Show results | 1 day | Interview story and real numbers |

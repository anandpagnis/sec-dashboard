# SEC 10-K Research Dashboard

A research terminal for SEC 10-K filings that runs on a laptop. Search any public ticker, read parsed
filing sections and financial tables, get a one-click **Company Brief**, and ask multi-step questions
to a **research agent** whose every quote and number is checked against the filings before it is shown.
The model runs remotely on Groq's free tier by default (an open-weight model, `openai/gpt-oss-120b`), so the
laptop only runs a small web server. An Ollama model on the laptop is the offline option. No paid services.

- Live ticker search, full 10-K history, parsed sections and financial tables
- **Company Brief** inside every opened 10-K: five-year trend, margins, recent quarters, size rank, risk
  factors added since the year before, how much the wording changed, recent 8-K events and insider (Form 4)
  filings, computed from SEC data in code, with an optional model-written summary that must pass the check
- **Local Filing Q&A:** single-pass hybrid retrieval (BM25, embeddings, rank fusion, reranking) with evidence chips
- **Multi-step Research Agent:** LangGraph agent that plans, researches in parallel and writes a cited answer;
  a deterministic check confirms every citation, and unverified claims are withheld
- **SQL data layer:** filings and XBRL facts stored in SQLite, so a second look at a company makes no SEC requests
- Read-only **MCP server** exposing the same tools to Claude Desktop or Cursor

## How it works

```mermaid
flowchart LR
  A["Search ticker"] --> B["SEC EDGAR"]
  B --> C["Parser: sections, tables"]
  B --> X["XBRL facts"]
  C --> DB[("SQLite: filings, facts, embeddings")]
  X --> DB
  DB --> Q["Local Filing Q&A"]
  DB --> BR["Company Brief"]
  DB --> AG["Research agent"]
```

## Quick start (M1 Mac)

Requirements: Python 3.10 or newer (use Homebrew's Python 3.12, not the system 3.9), Node 18+, and a free
Groq API key from https://console.groq.com/keys.

Backend, in one terminal:

```bash
cd backend && python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

Set the key and your contact details (the SEC asks for them) in the same terminal. Add the lines to
`~/.zshrc` to keep them. Do not commit the key.

```bash
export GROQ_API_KEY="your-key" SEC_USER_AGENT="Your Name your.email@example.com" LOCAL_EMBED_MODEL=none
```

```bash
uvicorn app:app --reload --port 8000
```

Frontend, in another terminal:

```bash
cd frontend && npm install && npm run dev
```

Open http://localhost:5173. API documentation is at http://localhost:8000/docs.

With `GROQ_API_KEY` set, the app uses Groq; without it, it uses Ollama. `LOCAL_EMBED_MODEL=none` makes the
Q&A rank passages by word overlap instead of calling a local embedding model, so nothing heavy runs on
the laptop.

### Speed (measured December 2026, Groq free tier)

| Step | First time | Again (from the database) |
| --- | --- | --- |
| Open a 10-K (NVIDIA, Microsoft) | 3 to 6 s | under 1 s |
| Company Brief figures and changes | 2 to 5 s | under 1 s |
| Model summary (optional) | 2 to 6 s | 2 to 6 s |
| Research agent question (plan mode) | 2 to 5 s | 2 to 5 s |
| JPMorgan, the slowest case, whole flow | about 20 s | about 1.5 s |

JPMorgan files thousands of documents a year, so its 10-K history spans 72 archived SEC index files; listing
them takes about 10 s at the SEC's request rate limit, once per server run. Its 10-K is 12 MB of HTML.

The free tier allows about 8,000 tokens a minute; several summaries or agent questions in quick
succession can wait for the next minute (one test went from 3 s to 12 s that way).

### Offline option: Ollama

```bash
brew install ollama
```

```bash
ollama pull qwen3.5:4b && ollama pull nomic-embed-text
```

Start Ollama in its own terminal. The two optional settings halve the memory the model needs for long
conversations; check with `ollama ps` that the size dropped, and drop them if answers get worse:

```bash
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
```

Then start the backend without `GROQ_API_KEY`. The agent picks its model and context window from the
Mac's memory (`backend/agent/llm.py`):

| Memory | Model | Context window | Approximate memory in use |
| --- | --- | --- | --- |
| 8 GB | `qwen3.5:4b` | 8,192 tokens | about 4 GB |
| 16 GB | `qwen3.5:4b` | 16,384 tokens | about 5 GB |
| 32 GB or more | `qwen3.5:9b` | 16,384 tokens | more |

A local model is much slower than Groq and competes with the browser for memory; on an 8 GB or 16 GB Mac
it can make the whole machine sluggish. Compare models with `python -m evals.bakeoff` (see below).

## Using the app

1. Search a ticker such as `AAPL`, `MSFT` or `NVDA`.
2. **10-K History:** click **Analyze** on a filing. The filing view opens with the Company Brief at the
   top, loaded by itself: figures first, then risk factor changes and recent activity. **Add summary**
   asks the model for a short cited summary. Download the brief as Markdown or print it.
3. Below the brief: highlights, financial tables and the parsed sections.
4. **Local Filing Q&A:** quick questions about the open filing.
5. **Multi-step Research Agent:** questions across years or companies. **Plan** mode (default) makes 2 to 3
   model calls; **Deep** mode lets the model pick tools step by step. Citation chips jump to the cited
   line. If a company name is unclear, the agent asks which one you meant.

## Research agent

```mermaid
flowchart LR
  Q["Question"] --> P["plan (1 model call)"]
  P --> R["resolve companies (may ask you)"]
  R --> E1["step 1"] & E2["step 2"] & E3["step ..."]
  E1 & E2 & E3 --> W["write (1 model call)"]
  W --> V["citation check (code)"]
  V --> S["support check (1 model call)"]
  S -- "passes" --> A["answer"]
  V & S -- "fails, retry left" --> W
  V & S -- "fails again" --> N["not enough evidence"]
```

- **Steps run in code, in parallel** (LangGraph `Send`): metric and ratio trends, risk factor changes,
  passage search, statements, or a read-only SQL query. Each has a retry policy for SEC hiccups and a
  cache, and streams progress messages.
- **Citation check** (`backend/agent/verify.py`, no model): every quote must appear verbatim in a tool
  result, every number must match a returned or computed value (allowing units and rounding), and every
  citation must point at a source from this conversation.
- **Support check:** for claims that rest on text, the model answers one yes-or-no question per claim:
  does the cited text support it?
- **Tools** (`backend/agent/toolkit.py`): `search_filing`, `get_financial_statement`, `get_xbrl_metric`,
  `compute_ratio`, `compare_periods`, `compare_risk_factors`, `query_financial_database`. Arithmetic
  happens in code. The same tools serve Deep mode and the MCP server.
- **Memory:** reuse `thread_id` for follow-ups; earlier results stay citable. Older turns are trimmed to fit
  the context window. Set `AGENT_CHECKPOINT_DB` to keep conversations in SQLite.
- **LangGraph Studio:** `pip install "langgraph-cli[inmem]"`, then `langgraph dev` in `backend/` to watch the
  graph run step by step.

```bash
curl -N -X POST http://127.0.0.1:8000/api/agent/ask -H 'Content-Type: application/json' -d '{"question": "How did AAPL gross margin change from 2024 to 2026, and what risk factors were added?"}'
```

The response is newline-delimited JSON: `start`, `plan`, `progress`, `step_result`, `draft`,
`verification`, then `final`. A `needs_input` event carries options; send the choice back as
`{"resume": "AAPL", "thread_id": "..."}`. Add `"mode": "deep"` for the tool loop, or `"stream": false`.

## Text analysis

All lightweight: plain Python and the `nomic-embed-text` model already used for search; no PyTorch.

- **Risk factor changes:** heading detection, then one-to-one matching (Hungarian algorithm) on heading
  wording, TF-IDF similarity of the paragraphs under each heading, and optionally embeddings. Measured on
  37 hand-labeled pairs from Apple, Microsoft and NVIDIA: **precision 0.96, recall 0.93**
  (`docs/decisions/0004-risk-factor-matching.md`).
- **How much the wording changed:** year-over-year similarity of whole sections, plus the terms whose use
  grew most (the "Lazy Prices" research found such changes carry signal).
- **Tone:** share of negative, uncertain and litigious words with the Loughran-McDonald finance word lists.
  The lists are free for academic use but not bundled: download the master dictionary CSV and set
  `LM_DICTIONARY_PATH`, or save it as `~/.sec-dashboard/lm_dictionary.csv`.

## API

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/api/search/{ticker}` | Company data and 10-K history |
| GET | `/api/filing/{cik}/{accession_number}` | Fetch and parse a 10-K |
| GET | `/api/financials/{cik}` | XBRL highlights |
| GET | `/api/autocomplete?q={query}` | Ticker suggestions |
| POST | `/api/ask` | Single-pass filing Q&A |
| POST | `/api/agent/ask` | Research agent; streams steps, then a verified answer |
| GET | `/api/companies/{ticker}/brief` | Company Brief (`?summary=true` adds a checked model summary) |
| GET | `/api/companies/{ticker}/brief.md` | Company Brief as Markdown |
| GET | `/api/companies/{ticker}/metrics?metric=revenue&years=2023,2024,2025` | Metric or ratio (`&denominator=`) by year |
| GET | `/api/companies/{ticker}/risk-changes` | Risk factors added, removed, reworded |
| GET | `/api/companies/{ticker}/section-change?section=mda` | How much a section's wording changed |
| GET | `/api/companies/{ticker}/facts?tag=Revenues&limit=50&offset=0` | Stored XBRL values, paginated |
| GET | `/health` | Model reachability, database size, cache hit rate |

Errors share one format: `{"detail": "...", "error": {"code", "message", "request_id"}}`. Every response
carries an `X-Request-ID` header, and logs are one JSON line per request and per agent step.

## Data layer

One SQLite file (`~/.sec-dashboard/sec.db`, or `SEC_DASHBOARD_DB`). Schema changes are numbered SQL
files in `backend/db/migrations`. The view `annual_facts` gives each company's latest-filed annual value
per metric and year (a window function picks the newest of restated values). The agent's
`query_financial_database` tool runs one SELECT on it through a read-only connection with an authorizer
that rejects anything else, a time limit and a row cap. Embeddings are stored too, so each filing is
embedded once.

## Configuration

| Variable | Meaning |
| --- | --- |
| `SEC_USER_AGENT` | Your name and email; the SEC asks for real contact details |
| `GROQ_API_KEY` | Free Groq key; when set, the app uses Groq's `openai/gpt-oss-120b` |
| `AGENT_PROVIDER`, `AGENT_MODEL` | `groq` (when a key is set), `ollama` (otherwise), or a hosted provider (`pip install -r requirements-hosted.txt`), and its model |
| `AGENT_REASONING_EFFORT` | Groq reasoning effort for gpt-oss models: `low` (default), `medium`, `high` |
| `AGENT_MEMORY_GB`, `AGENT_OLLAMA_NUM_CTX` | Override the memory profile or the context window |
| `AGENT_OLLAMA_REASONING` | `false` (default), `true` to let the model think first, `auto` for models that cannot |
| `AGENT_PROMPT_VERSION` | `v1` (default) or `v2` planner and writer prompts |
| `AGENT_ENTAILMENT_CHECK` | `true` (default) runs the support check for text claims |
| `AGENT_MAX_TOOL_ROUNDS`, `AGENT_MAX_VERIFY_RETRIES`, `AGENT_MAX_TOKENS`, `AGENT_MAX_COST_USD` | Limits per question |
| `AGENT_CHECKPOINT_DB` | SQLite file for conversation memory |
| `SEC_DASHBOARD_DB` | SQLite file for filings, facts and embeddings |
| `AGENT_FIXTURES_DIR` | Serve the saved test filings instead of live SEC data |
| `LOCAL_LLM_MODEL`, `LOCAL_EMBED_MODEL` | Ollama Q&A model (defaults to the agent's) and embedding model; `LOCAL_EMBED_MODEL=none` ranks by word overlap instead |
| `OLLAMA_BASE_URL` | Default `http://127.0.0.1:11434` |
| `LOG_LEVEL`, `LOG_FORMAT` | `INFO` and `json` by default; `LOG_FORMAT=text` for plain logs |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | Optional tracing of every agent run in LangSmith |

## MCP server

The seven tools are available read-only to Claude Desktop or Cursor. Add to `claude_desktop_config.json`
or `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "sec-filings": {
      "command": "/absolute/path/to/sec-dashboard/backend/.venv/bin/python",
      "args": ["/absolute/path/to/sec-dashboard/backend/mcp_server.py"]
    }
  }
}
```

## Checks and tests

```bash
cd backend && pip install -r requirements-dev.txt && make check
```

`make check` runs the linter (`ruff`) and every test. Tests need no network or API keys: two fictional
companies in `backend/tests/fixtures/data` (regenerate with `python -m tests.fixtures.make_fixtures`), a
scripted chat model, and saved SEC responses replayed through the real routes, parser, database and tools.

## Evaluation

```bash
cd backend && python -m evals.bakeoff --models qwen3.5:4b,qwen3:4b
```

```bash
python -m evals.run_eval --config planner --store sec --questions evals/questions/real_smoke.jsonl --split all
```

```bash
python -m evals.risk_matching
```

- `evals.bakeoff`: accuracy, latency, model calls and memory per local model (Phase 0 of the plan).
- `evals.run_eval`: one configuration (`rag`, `baseline`, `graph`, `planner`) over a question file;
  `evals.report` prints the comparison table and `evals.check_regression` fails if accuracy drops.
- `evals/questions/real_smoke.jsonl`: 9 labeled questions on Apple, Microsoft and NVIDIA.
- `evals.risk_matching`: precision and recall of the risk factor matcher.

## Documents

- `docs/plans/m1-lightweight-plan.md`: the plan this work followed
- `docs/decisions/`: design decisions with results
- `docs/troubleshooting.md`: problems found, root causes, fixes and the tests that keep them fixed
- `docs/problem-statement.md`: who it is for, what it measures, a three-minute demo script

## Project layout

```text
sec-dashboard/
├── backend/
│   ├── app.py, deps.py, logging_setup.py   # API, shared objects, structured logs
│   ├── sec_client.py, parser.py, rag.py    # SEC access, parsing, single-pass Q&A
│   ├── mcp_server.py
│   ├── agent/      # tools, planner and deep graphs, verify, brief, text analysis, algorithms
│   ├── db/         # SQLite schema migrations and queries
│   ├── evals/      # evaluation runners, labeled questions and risk pairs
│   ├── routes/     # filings, agent, companies
│   └── tests/
├── frontend/src/components/   # AgentPanel, CompanyBrief, LocalQueryPanel, ...
└── docs/
```

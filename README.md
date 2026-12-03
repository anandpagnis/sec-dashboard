# SEC 10-K Research Dashboard

A full-stack research terminal for SEC 10-K filings. Search any public ticker, pull the company profile and filing history from EDGAR, inspect parsed filing sections and financial tables, review XBRL-derived highlights, and ask questions with a local Ollama model.

- Live ticker search and company lookup
- Full 10-K history, including archived filings
- Parsed filing sections for Business, Risk Factors, MD&A, Quantitative Disclosures, and Financial Statements
- Clean financial statement table viewing with short titles, expandable table browsing
- XBRL-based financial highlights for fast scanning
- Local filing Q&A with hybrid retrieval, reranking, and evidence citations
- Cross-checkable answer refs that jump back to the source evidence

## How it works

```mermaid
flowchart LR
  A["Search ticker"] --> B["SEC company lookup"]
  B --> C["10-K history + filing fetch"]
  C --> D["Parser"]
  D --> E["Sections, tables, XBRL highlights"]
  E --> F["Local RAG with Ollama"]
  F --> G["Answer + evidence refs"]
  E --> H["Financial table viewer"]
```

The backend fetches live SEC data, parses the filing, and returns a structured filing payload. The frontend renders that payload into the overview, filing history, financial statements, and local Q&A views.

## Quick Start

### Requirements

- Python 3.11+
- Node 18+
- Ollama for local LLM and embedding support

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

The API runs at [http://127.0.0.1:8000](http://127.0.0.1:8000) and FastAPI docs are available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### Frontend

```bash
cd frontend
npm install
npm run dev
```

The app runs at [http://127.0.0.1:5173](http://127.0.0.1:5173).

### Optional local LLM

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
ollama pull qwen3:8b
OLLAMA_CONTEXT_LENGTH=32768 ollama serve
```

The Q&A panel uses `llama3.2` by default for answers and `nomic-embed-text` for dense retrieval. If Ollama is not available, the Q&A panel falls back to local retrieval so the rest of the app still works.

The multi-step agent uses `qwen3:8b` by default, which fits a Mac with 16 GB of memory. With 32 GB or more, `qwen3:14b` or `qwen3:30b-a3b` should do better; set `AGENT_MODEL` to switch. Ollama's default context window (about 4,096 tokens) is too small for the agent; it asks for 32,768 itself, and `OLLAMA_CONTEXT_LENGTH` sets the same for every client.

## Using the app

1. Search any ticker such as `AAPL`, `MSFT`, or `NVDA`.
2. Open the company overview and check the filing history.
3. Select a 10-K to load the filing analysis.
4. Review the financial highlights and the extracted financial tables.
5. Use the Local Filing Q&A panel to ask questions about the filing.
6. Click the evidence chips to jump back to the supporting lines or table.

The financial table viewer keeps the three core statements easy to reach:

- Income Statement
- Balance Sheet
- Cash Flow Statement

## API

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/api/search/{ticker}` | Resolve a ticker to SEC company data and 10-K history |
| GET | `/api/filing/{cik}/{accession_number}` | Fetch and parse a specific 10-K |
| GET | `/api/financials/{cik}` | Return XBRL-derived financial highlights |
| GET | `/api/autocomplete?q={query}` | Suggest tickers and company names |
| POST | `/api/ask` | Ask the local filing-aware RAG system a question |
| POST | `/api/agent/ask` | Ask the multi-step filing agent; streams steps, then a verified answer |

## Filing agent

The single-pass RAG above stays the fast default. For questions that need several filings, several
lookups or arithmetic, `POST /api/agent/ask` runs an agent built with LangChain and LangGraph:

```mermaid
flowchart LR
  Q["Question"] --> P["plan: model with tools"]
  P -- "tool calls" --> T["tools"] --> P
  P -- "done" --> D["draft: structured answer"] --> V["verify: deterministic checks"]
  V -- "passes" --> A["answer"]
  V -- "fails, retry left" --> P
  V -- "fails, no retry left" --> N["not enough evidence"]
```

- **Tools** (`backend/agent/toolkit.py`): `search_filing` (wraps the existing hybrid retrieval through a
  LangChain retriever), `get_financial_statement`, `get_xbrl_metric`, `compute_ratio`, `compare_periods`
  and `compare_risk_factors`. Every result carries its accession number and locator. Arithmetic happens
  in Python, not in the model.
- **Verify** (`backend/agent/verify.py`): every quote must appear verbatim in a tool result, every number
  must match a returned or computed value, and every citation must point at a source from this
  conversation. One retry with the failures named, then "not enough evidence" with only the claims that
  passed.
- **Limits** per question: 6 tool rounds, 1 verify retry, and a token or dollar budget.
- **Memory**: pass the same `thread_id` to ask follow-up questions. Conversations are kept in memory, or in
  SQLite when `AGENT_CHECKPOINT_DB` is set.

Configuration (environment variables):

| Variable | Meaning |
| --- | --- |
| `AGENT_PROVIDER` | `ollama` (default), `groq`, `openai` or `anthropic` |
| `AGENT_MODEL` | Model name for that provider. Required except for Ollama (`qwen3:8b`). Pick one that calls tools reliably; very small local models often do not. |
| `AGENT_OLLAMA_NUM_CTX` | Context window requested from Ollama, in tokens (default 32768) |
| `AGENT_OLLAMA_REASONING` | `true` (default) lets Qwen3 think before answering and keeps that text out of the answer; `false` turns thinking off for speed; `auto` sends nothing, for models that cannot think |
| `GROQ_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | The provider's key. Keep keys out of the repository. |
| `AGENT_MAX_TOOL_ROUNDS`, `AGENT_MAX_VERIFY_RETRIES`, `AGENT_MAX_TOKENS`, `AGENT_MAX_COST_USD` | Limits per question |
| `AGENT_PRICE_INPUT_PER_MTOK`, `AGENT_PRICE_OUTPUT_PER_MTOK` | Dollars per million tokens, for cost estimates and the dollar cap |
| `AGENT_CHECKPOINT_DB` | Path to a SQLite file for conversation memory |
| `AGENT_FIXTURES_DIR` | Serve saved filings instead of live SEC data, for example `tests/fixtures/data` |

```bash
curl -N -X POST http://127.0.0.1:8000/api/agent/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "How did AAPL gross margin change from 2023 to 2025, and what risk factors were added?"}'
```

The response is newline-delimited JSON: `start`, then `tool_call`, `tool_result`, `draft` and
`verification` events, then `final` with the answer. Send `"stream": false` for the final result only.

In the app, the **Multi-step Research Agent** panel sits below the Local Filing Q&A in the filing view. It shows each step as it runs, marks the answer as verified or not enough evidence, and its citation chips jump to the cited line when the source is the open filing.

### Tracing

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and optionally `LANGSMITH_PROJECT` to trace every run
(per-node latency, tool inputs and outputs, tokens) in LangSmith. No code changes are needed.

### MCP server

The same six tools are available read-only to assistants such as Claude Desktop or Cursor through the
Model Context Protocol, over standard input and output. Add this to the client's MCP configuration
(`claude_desktop_config.json` or `.cursor/mcp.json`):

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

### Tests

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests use two fictional companies in `backend/tests/fixtures/data` (regenerate with
`python -m tests.fixtures.make_fixtures`) and a scripted chat model, so they need no network or API keys.

### Evaluation

`backend/evals` compares three configurations on the same questions: today's RAG, a LangChain
`create_agent` baseline with the same tools, and the custom graph.

```bash
cd backend
python -m evals.run_eval --config graph --store fixtures --questions evals/questions/fixture_questions.jsonl
python -m evals.run_eval --config rag --store sec --questions evals/questions/multi_step.jsonl --split dev
python -m evals.report evals/results/rag.json evals/results/baseline.json evals/results/graph.json
python -m evals.check_regression evals/results/graph.json evals/baselines/graph.json --margin 0.05
```

`evals/questions/real_smoke.jsonl` has 9 labeled questions on Apple, Microsoft and NVIDIA (simple, multi-step
and trick questions); the numeric answers come from the companies' XBRL data. Run it with
`python -m evals.run_eval --config graph --store sec --questions evals/questions/real_smoke.jsonl --split all`.
`evals/questions/multi_step_template.jsonl` shows the question format with real tickers; the expected
answers are left empty to be labeled by hand. The question format and metrics are described in
`evals/metrics.py`. Design choices are recorded in `docs/decisions/`.

## Project Layout

```text
sec-dashboard/
├── backend/
│   ├── app.py
│   ├── sec_client.py
│   ├── parser.py
│   ├── rag.py
│   ├── models.py
│   ├── mcp_server.py
│   ├── agent/          # tools, retriever adapter, LangGraph agent, verify step
│   ├── evals/          # evaluation runner, metrics, question files
│   ├── tests/
│   └── routes/
│       ├── agent.py
│       └── filings.py
├── frontend/
│   └── src/
│       ├── App.tsx
│       ├── components/
│       │   ├── FinancialTables.tsx
│       │   ├── LocalQueryPanel.tsx
│       │   ├── SectionReader.tsx
│       │   └── ...
│       └── services/
│           └── api.ts
└── docs/
    └── decisions/
```

## Configuration

- `LOCAL_LLM_MODEL` controls the default answer model used by the backend.
- `LOCAL_EMBED_MODEL` controls the embedding model used for dense retrieval.
- `backend/sec_client.py` contains the SEC `User-Agent` string. Replace the placeholder with your own contact information for deployment.

## Troubleshooting

- If ticker search returns nothing, check the symbol spelling or try another ticker.
- If the Q&A panel says it is falling back, make sure `ollama serve` is running and the model is pulled.
- If the financial tables look stale after code changes, restart the backend and refresh the browser.
- If a filing appears missing, the app may still be loading an archived EDGAR submission file in the background.


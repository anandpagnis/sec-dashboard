# Troubleshooting guide

Real problems found while building the filing agent, each with its symptom, root cause, fix and the
test that keeps it fixed. Start here when something looks wrong.

## Quick checks

| Symptom | Check |
| --- | --- |
| Agent panel says "Could not reach Ollama" | `ollama serve` is running, and `ollama list` shows the model (`qwen3.5:4b` by default) |
| Answers are cut short or ignore earlier steps | Context window too small: see "Ollama cut off long conversations" below |
| Everything is slow the first time, fast later | Expected: the first look downloads filings and XBRL data into the SQLite database |
| SEC requests fail with 403 | Set `SEC_USER_AGENT` to "Your Name your.email@example.com"; the SEC rejects anonymous clients |
| Need to know where time goes | Logs are one JSON line per request and per graph step, with `request_id`, `node` and timings; `GET /health` shows model reachability, database size and cache hit rate |

## Problems found and fixed

### Parser put the wrong text in the management discussion section
- **Symptom:** for Apple and Microsoft, the "mda" section began with the forward-looking statements
  disclaimer, and Apple's "financials" section began inside Item 1A.
- **Root cause:** the section title patterns ("Management's Discussion and Analysis...") matched
  anywhere, including cross-references near the top of the filing.
- **Fix:** title phrases only count at the start of a line (`parser.py`).
- **Test:** `tests/test_real_world_cases.py::test_parser_ignores_cross_references_to_section_titles`.

### Risk factor sections were cut off
- **Symptom:** risks near the end of long Item 1A sections were missing, so comparisons reported them
  as removed.
- **Root cause:** sections were capped at 80,000 characters; Apple's is about 87,000 and NVIDIA's about 115,000.
- **Fix:** the risk factor cap is now 200,000 characters (`parser.py`).

### Risk factor comparison reported reworded risks as new
- **Symptom:** Apple fiscal 2024 to 2026 showed 13 added and 22 removed risks.
- **Root cause:** headings were matched only on near-identical wording, and bullet points and
  continuation sentences were taken for headings.
- **Fix:** headings must start with a capital letter and not with a connective; risks match on heading
  wording or on the TF-IDF similarity of the paragraphs under them; pairs are assigned one to one with
  the Hungarian algorithm. Now 3 added, 4 removed, 12 reworded.
- **Tests:** `tests/test_real_world_cases.py`, `tests/test_nlp.py`; measured with
  `python -m evals.risk_matching` (see `docs/decisions/0004-risk-factor-matching.md`).

### The wrong table was returned as the income statement
- **Symptom:** Microsoft's segment results table and NVIDIA's management discussion summary were
  returned instead of the consolidated statements.
- **Root cause:** tables were chosen by title, and HTML splits titles ("INC OME STATEMENTS").
- **Fix:** tables are scored by their row labels (revenue, net income and operating lines must all
  appear), with penalties for segment tables (`agent/toolkit.py::statement_score`).
- **Test:** `tests/test_real_world_cases.py::test_statement_found_by_row_labels_not_title`.

### The server hung on shutdown when conversation memory used SQLite
- **Symptom:** stopping the server with `AGENT_CHECKPOINT_DB` set never finished.
- **Root cause:** the `aiosqlite` connection runs a worker thread that keeps Python alive until the
  connection is closed, and nothing closed it.
- **Fix:** the app's shutdown hook closes it (`routes/agent.py::close_agent_service`).
- **Test:** `tests/test_baseline_api_mcp.py::test_app_shutdown_closes_sqlite_memory`.

### Ollama cut off long conversations
- **Symptom:** tool calls failed halfway through multi-step questions.
- **Root cause:** Ollama's default context window is about 4,096 tokens and silently drops the start
  of longer prompts; one agent question can need 10,000 or more.
- **Fix:** the agent requests a context window from the memory profile (8,192 tokens on 8 GB Macs,
  16,384 on 16 GB), keeps tool outputs small, and trims older turns (`agent/llm.py`, `agent/graph.py`).
- **Test:** `tests/test_llm.py`, `tests/test_graph.py::test_fit_history_keeps_recent_turns_within_budget`.

### Retries were counted when no retry happened
- **Symptom:** a run stopped by the token budget reported one retry.
- **Root cause:** retries were derived from the failure count.
- **Fix:** retries are counted when a retry is actually scheduled.
- **Test:** `tests/test_graph.py::test_token_budget_skips_further_model_calls_and_retries`.

### The baseline counted its final answer as a tool round
- **Root cause:** LangChain's `create_agent` returns structured answers as a call to an "AgentAnswer" tool.
- **Fix:** that call is excluded from the count (`agent/baseline.py`).
- **Test:** `tests/test_baseline_api_mcp.py::test_baseline_returns_the_answer_and_measures_it`.

### Anthropic warned about forced tool calls
- **Root cause:** structured answers were requested as forced tool calls, which current Claude models do not support.
- **Fix:** the structured output method is chosen per provider (`agent/llm.py::STRUCTURED_METHODS`).

### Size rank compared against a near-empty year
- **Symptom:** Apple ranked "1 of 211" for calendar 2026.
- **Root cause:** the current calendar year's SEC frames fill in slowly.
- **Fix:** the brief uses whichever recent year has more filers, and reuses stored frames.
- **Test:** `tests/test_brief.py::test_size_rank_uses_the_fuller_year_and_reuses_stored_frames`.

### A test was quietly calling the real SEC servers
- **Symptom:** the endpoint tests took 9 seconds instead of under 1.
- **Root cause:** the brief endpoint fetched real Form 4 documents for the test company.
- **Fix:** tests replace the SEC client with an offline one; the end-to-end test replays saved SEC
  responses through `httpx.MockTransport`.

### The "which company?" question lost its event type
- **Root cause:** the pause payload's own `type` field overwrote the event type when merged.
- **Fix:** the event type is applied last (`agent/service.py::events_for`).
- **Test:** `tests/test_planner.py::test_unknown_company_pauses_to_ask_then_resumes`.

## Found while switching to a remote model (December 2026)

These came up when the app first ran on Groq's `openai/gpt-oss-120b` with real SEC data.

### The laptop froze while building a brief
- **Symptom:** "Build brief" took minutes on an M1 MacBook Air and the whole machine stopped responding.
- **Root cause:** a local Ollama model (plus the embedding model) competing with the browser for memory.
  The brief's figures need no model at all; only its optional summary does.
- **Fix:** with `GROQ_API_KEY` set the app uses Groq's free tier (`agent/llm.py::_provider`), and
  `LOCAL_EMBED_MODEL=none` skips local embeddings. The brief now loads by itself inside the filing view
  in two parallel requests, and the summary is a separate button.

### Step results lost their citation labels
- **Symptom:** for large companies the agent cited locators that do not exist, such as `ratio_trend:AAPL`.
- **Root cause:** step results were cut at 2,500 characters, and the labels came after the long data.
- **Fix:** `agent/planner.py::compact_result` puts labels first; the limit is 6,000 characters.
- **Test:** `tests/test_planner.py` (compact results put labels first).

### Live models quoted numbers, shortened quotes and dropped prefixes
- **Symptom:** correct answers failed the check: quotes of JSON fields for figures, quotes shortened with
  "...", and computed locators written without their `computed:` prefix.
- **Fix:** only text sources need a quote (`agent/verify.py::_check_citation`); a quote with "..." matches
  when its parts appear in order (`quote_matches`); `EvidenceIndex.get` retries with the prefix.
- **Test:** `tests/test_verify.py`.

### The brief summary failed the check on correct numbers
- **Symptom:** NVIDIA and Apple summaries were withheld although their numbers were right.
- **Root causes:** the facts showed ratios to 4 decimals while the check compares against the exact ratio;
  the model shortened the XBRL tag `RevenueFromContractWithCustomerExcludingAssessedTax`; it wrote margins
  as 44.1 instead of 0.441; and with margins shown as 34.15% it rounded again to 34.2% (the value is 34.146%).
- **Fix:** each fact gets a short ID (F1, F2, ...) that the model cites; the app swaps in the real source
  before the check (`agent/brief.py::resolve_fact_ids`). Numbers in the claim text are still checked
  against the cited source. Margins are shown to one decimal.
- **Result:** summaries for NVIDIA, Apple, Microsoft, JPMorgan, Amazon and Tesla all passed; one Amazon
  run invented a risk factor and that claim was withheld, which is the check working.
- **Test:** `tests/test_brief.py::test_summary_cites_facts_by_id_and_may_round` and `::test_summary_with_a_wrong_number_still_fails`.

### Opening a JPMorgan filing took over a minute
- **Root causes:** its 10-K history spans 72 archived SEC index files, fetched one at a time on every
  filing opened; the 12 MB 10-K was parsed twice; BeautifulSoup searches by a list of tag names cost about
  0.6 s each on that document; and the section finder rescanned the text for each of 43 repeated
  "Management's Discussion and Analysis" page headers.
- **Fix:** archived index files are fetched in parallel within the rate limit and kept for the server run,
  and skipped when the filing is in the recent list (`routes/filings.py`); one parse serves text and tables
  (`parser.py::FilingParser.parse_filing`), in a worker thread; tag searches walk the tree once; end
  matches are found once and looked up by position.
- **Result:** parser output is identical on JPMorgan, NVIDIA, Apple and Microsoft 10-Ks and 2 to 3.6 times
  faster; JPMorgan's first open went from over a minute to about 20 s, 10 s of it listing the archived files.
- **Test:** `tests/test_api_and_integration.py::test_archived_submission_files_are_fetched_once_and_only_when_needed`.

### A correct ratio was scored wrong
- **Symptom:** the evaluation marked "liabilities to equity was 90.8%" wrong for an expected 0.908.
- **Fix:** the scorer accepts a ratio written as a percent (`evals/metrics.py::number_found`). This scorer
  change was made after seeing the results, so the run it affected is reported as a development result.

# Problem statement and demo script

## The user and the problem

Someone who needs to understand a public company quickly: a student preparing for an interview, an
analyst starting coverage, a founder sizing up a competitor. Their source of truth is the annual
10-K report, which runs to 100 pages or more.

Pain points:
- The numbers they need are spread across tables, notes and XBRL data, and comparing years means
  opening several reports.
- What changed matters most (new risks, shifting margins), and it is the hardest thing to spot.
- General chatbots answer confidently but invent numbers and quotes, so every answer has to be
  checked by hand.
- Paid research terminals are expensive; hosted AI tools send their questions to someone else's servers.

## What the tool does

1. **Company Brief:** one click gives a five-year trend, margins, recent quarters, size rank, risk
   factors added and removed, how much the wording changed, recent events and insider filings,
   computed from SEC data in code.
2. **Research agent:** questions that span years or companies ("How did gross margin change from 2023
   to 2025, and what risk factors were added?") are planned, researched in parallel, and answered with
   citations. A deterministic check confirms every quote and number before the answer is shown;
   anything unverified is withheld.
3. **Runs on a laptop:** a local model through Ollama on an M1 MacBook Air; no paid services.

## What is measured

| Measure | How | Result |
| --- | --- | --- |
| Risk factor change detection | 37 hand-labeled heading pairs from Apple, Microsoft and NVIDIA filings | precision 0.96, recall 0.93 |
| Answer accuracy | 9 labeled questions on real companies (`evals/questions/real_smoke.jsonl`) | run on the Mac: `python -m evals.bakeoff` |
| Citation validity | share of first-draft citations passing the check | from the same runs |
| Model calls, latency, memory | per question, per model | from the same runs |
| Repeat research | SEC requests on a second look at a company | zero (tested) |

## Three-minute demo script

1. **(0:00) The problem.** Open a real 10-K: "Finding what changed takes an hour."
2. **(0:20) Company Brief.** Search AAPL, click Build brief. Point at the five-year table, the new
   artificial intelligence risk factor, recent 8-K events and insider selling. "All computed from
   SEC data; no model involved."
3. **(1:00) Research agent.** Open the latest 10-K and ask the example question about gross margin
   and new risks. Narrate the plan steps running in parallel, the citation check, and the support check.
4. **(1:45) Trust.** Click a citation chip to jump to the exact line in the filing. Explain that a
   made-up quote fails the check and is sent back once, then withheld (show the test or the trace).
5. **(2:15) Engineering.** LangGraph Studio view of the graph; the SQL view `annual_facts`; `make check`
   running 170+ tests with no network; the troubleshooting guide.
6. **(2:45) Results.** The measured table above, and that it runs on an 8 GB M1.

# 4. Matching risk factors across years

Status: accepted, with measured results.

## Context

"Which risk factors were added?" needs each risk in the new 10-K matched to its version in the old
one. Companies reword, merge, split and shorten headings every year, so exact matching reports most
reworded risks as new.

## Decision

1. **Heading detection:** a line of 40 to 400 characters that starts with a capital letter, is at most
   two sentences, does not open with a connective ("Such", "Therefore", "In addition"), and is followed
   by a much longer paragraph.
2. **Similarity signals:** heading character similarity; heading topic-word overlap (stopwords and
   risk boilerplate removed); TF-IDF cosine of the paragraphs under the headings, with inverse document
   frequency over all paragraphs of both years so boilerplate gets no weight; optionally embedding
   cosine (Ollama `nomic-embed-text`).
3. **Assignment:** among pairs that pass any signal, the Hungarian algorithm picks the one-to-one
   pairing with the highest total similarity. Matched pairs with edited headings are "reworded".

Thresholds were calibrated on Apple, Microsoft and NVIDIA fiscal 2024 against 2026: true pairs scored
0.24 to 1.0 on paragraph similarity (mostly above 0.45); the best unrelated candidate scored at most 0.21.

## Results

37 hand-labeled pairs (27 same risk, 10 different), `python -m evals.risk_matching`:

| Matcher | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Greedy assignment | 0.96 | 0.93 | 0.94 |
| Hungarian assignment | 0.96 | 0.93 | 0.94 |

The two methods tie on this data; the optimal one is kept because it cannot be trapped by a single
strong pair (see `tests/test_nlp.py::test_optimal_matching_beats_greedy_on_conflicts`).

Errors: one false match (Microsoft's outages risk paired with a new infrastructure-expansion risk) and
two misses (Apple's third-party developers risk reworded as third-party applications; Microsoft's
outages risk continuing under a new heading).

Caveats: the labeled pairs were drawn from the matcher's own candidates, which favors it. The
embedding threshold (0.85) is not yet calibrated; run
`python -m evals.risk_matching --embeddings --thresholds 0.80,0.85,0.90` with Ollama to choose it.

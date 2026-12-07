"""Lightweight text analysis: no PyTorch, no model downloads beyond the Ollama embedding model.

- section_change: how much a section's wording changed between two years (bag-of-words cosine and
  Jaccard similarity), plus the words that became much more frequent. The "Lazy Prices" research
  (Cohen, Malloy and Nguyen) found that changes in 10-K wording carry signal about later performance.
- tone: share of negative, uncertain, litigious and other words, using the Loughran-McDonald finance
  word lists. The lists are not bundled (free for academic use); download the master dictionary CSV
  and point LM_DICTIONARY_PATH at it, or save it as ~/.sec-dashboard/lm_dictionary.csv.
"""

import csv
import math
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Optional

_WORD = re.compile(r"[a-z][a-z'\-]+")
_STOPWORDS = set("""
a about above after again against all also an and any are as at be because been before being below between
both but by can could did do does doing down during each few for from further had has have having he her here
hers him his how i if in into is it its itself just may might more most must no nor not now of off on once only
or other our ours out over own same she should so some such than that the their theirs them then there these
they this those through to too under until up upon very was we were what when where which while who whom why
will with would you your company company's companies
including foregoing section item form part fiscal year years results certain related other within
""".split())
TONE_CATEGORIES = ("Negative", "Positive", "Uncertainty", "Litigious", "Strong_Modal", "Weak_Modal", "Constraining")


def words(text: str) -> list[str]:
    return [w.strip("'-") for w in _WORD.findall((text or "").lower().replace("’", "'")) if w not in _STOPWORDS and len(w) > 2]


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _counter_cosine(a: Counter, b: Counter) -> float:
    dot = sum(count * b.get(word, 0) for word, count in a.items())
    norm = math.sqrt(sum(c * c for c in a.values())) * math.sqrt(sum(c * c for c in b.values()))
    return dot / norm if norm else 0.0


def section_change(old_text: str, new_text: str, top_terms: int = 10) -> dict:
    """Similarity of two versions of a section, and the words whose use grew the most."""
    old, new = Counter(words(old_text)), Counter(words(new_text))
    old_total, new_total = max(sum(old.values()), 1), max(sum(new.values()), 1)
    cos = _counter_cosine(old, new)
    jaccard = len(old.keys() & new.keys()) / max(len(old.keys() | new.keys()), 1)
    # Growth in use per 10,000 words, smoothed so a word used once does not dominate.
    growth = {
        w: (new[w] + 1) / new_total * 10_000 - (old.get(w, 0) + 1) / old_total * 10_000
        for w in new if new[w] >= 3
    }
    rising = sorted(growth, key=growth.get, reverse=True)[:top_terms]
    return {
        "cosine_similarity": round(cos, 4),
        "jaccard_similarity": round(jaccard, 4),
        "change_score": round(1 - cos, 4),
        "old_words": sum(old.values()),
        "new_words": sum(new.values()),
        "rising_terms": rising,
    }


def lm_dictionary_path() -> Path:
    return Path(os.getenv("LM_DICTIONARY_PATH") or Path.home() / ".sec-dashboard" / "lm_dictionary.csv")


@lru_cache(maxsize=4)
def load_lm_dictionary(path: Optional[str] = None) -> Optional[dict[str, frozenset]]:
    """Category -> words, from the Loughran-McDonald master dictionary CSV (non-zero means "in category")."""
    file = Path(path) if path else lm_dictionary_path()
    if not file.exists():
        return None
    categories: dict[str, set] = {c: set() for c in TONE_CATEGORIES}
    with file.open(newline="", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            word = (row.get("Word") or "").strip().lower()
            if not word:
                continue
            for category in TONE_CATEGORIES:
                value = (row.get(category) or "0").strip()
                if value not in ("", "0", "0.0"):
                    categories[category].add(word)
    return {c: frozenset(ws) for c, ws in categories.items()}


def tone(text: str, dictionary: Optional[dict[str, frozenset]] = None) -> Optional[dict]:
    """Words per 1,000 in each Loughran-McDonald category, or None when the dictionary is not installed."""
    dictionary = dictionary or load_lm_dictionary()
    if dictionary is None:
        return None
    tokens = [w.strip("'-") for w in _WORD.findall((text or "").lower())]
    total = max(len(tokens), 1)
    counts = Counter(tokens)
    return {
        "words": len(tokens),
        "per_thousand": {c: round(sum(counts[w] for w in ws if w in counts) * 1000 / total, 2) for c, ws in dictionary.items()},
    }

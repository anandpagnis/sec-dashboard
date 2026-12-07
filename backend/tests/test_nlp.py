"""Text analysis helpers. tests/fixtures/nlp/lm_sample.csv is a tiny made-up file in the
Loughran-McDonald dictionary format, not the real word lists."""

from pathlib import Path

import pytest

from agent import toolkit as tk
from agent.nlp import cosine, load_lm_dictionary, section_change, tone

SAMPLE = str(Path(__file__).parent / "fixtures" / "nlp" / "lm_sample.csv")


def test_section_change_scores_rewrites_and_finds_rising_terms():
    old = "Demand for devices depends on economic conditions. Supply chains depend on suppliers. " * 5
    same = section_change(old, old)
    assert same["cosine_similarity"] == pytest.approx(1.0) and same["change_score"] == pytest.approx(0.0)
    new = old + "Artificial intelligence regulation and artificial intelligence features add risk. " * 4
    changed = section_change(old, new)
    assert 0 < changed["change_score"] < 0.5
    assert "artificial" in changed["rising_terms"][:3] and "intelligence" in changed["rising_terms"][:3]


def test_tone_counts_words_per_thousand():
    dictionary = load_lm_dictionary(SAMPLE)
    result = tone("Litigation may cause a loss and a decline, but demand is strong.", dictionary)
    per = result["per_thousand"]
    assert result["words"] == 10  # one-letter words ("a") are not counted
    assert per["Negative"] == pytest.approx(300)    # litigation, loss, decline
    assert per["Litigious"] == pytest.approx(100)
    assert per["Positive"] == pytest.approx(100)


def test_tone_without_dictionary_is_none(tmp_path, monkeypatch):
    monkeypatch.setenv("LM_DICTIONARY_PATH", str(tmp_path / "missing.csv"))
    load_lm_dictionary.cache_clear()
    assert tone("anything") is None


def test_cosine():
    assert cosine([1, 0], [1, 0]) == 1.0 and cosine([1, 0], [0, 1]) == 0.0 and cosine([], [1]) == 0.0


def blocks(*headings):
    return [(h, n, f"Unique paragraph {n} about {h.split()[0].lower()} topics alone." * 3) for n, h in enumerate(headings)]


def test_matching_by_meaning_needs_embeddings():
    old = blocks("Recessions reduce what customers spend on gadgets.")
    new = blocks("Weak economies hurt consumer electronics demand.")
    assert tk.match_risks(old, new) == []
    vectors = ([[1.0, 0.1]], [[0.98, 0.12]])
    assert [(i, j) for i, j, *_ in tk.match_risks(old, new, vectors=vectors)] == [(0, 0)]


def test_optimal_matching_beats_greedy_on_conflicts(monkeypatch):
    # Unit vectors at chosen angles give these meaning similarities:
    #   old 0 ~ new 0: 0.90 (best single pair)   old 0 ~ new 1: 0.86   old 1 ~ new 0: 0.88   old 1 ~ new 1: 0.09
    import math

    def unit(degrees):
        return [math.cos(math.radians(degrees)), math.sin(math.radians(degrees))]

    old = blocks("Alpha risk text one.", "Beta risk text two.")
    new = blocks("Gamma risk text three.", "Delta risk text four.")
    vectors = ([unit(0), unit(54)], [unit(25.84), unit(-30.68)])
    monkeypatch.setattr(tk, "EMBEDDING_MATCH", 0.85)
    greedy = {(i, j) for i, j, *_ in tk.match_risks(old, new, method="greedy", vectors=vectors)}
    optimal = {(i, j) for i, j, *_ in tk.match_risks(old, new, method="optimal", vectors=vectors)}
    assert greedy == {(0, 0)}                # greedy grabs the single best pair, stranding the rest
    assert optimal == {(0, 1), (1, 0)}       # optimal keeps both risks matched


def test_risk_pairs_file_is_well_formed():
    import json

    pairs = [json.loads(line) for line in open(Path(__file__).parent.parent / "evals" / "risk_pairs.jsonl")]
    assert len(pairs) >= 30 and all({"old_heading", "new_heading", "same_risk"} <= p.keys() for p in pairs)

"""Fail (exit code 1) when accuracy or citation validity drops beyond a margin.

    python -m evals.check_regression evals/results/graph.json evals/baselines/graph.json --margin 0.05

The baseline file is a run_eval output you have reviewed and committed. Metrics missing from
either file are skipped.
"""

import argparse
import json
import sys
from pathlib import Path

GUARDED = ("accuracy_simple", "accuracy_multi_step", "trick_decline_accuracy", "citation_validity_first_draft")


def regressions(current: dict, baseline: dict, margin: float) -> list[str]:
    problems = []
    for metric in GUARDED:
        now, before = current.get(metric), baseline.get(metric)
        if now is None or before is None:
            continue
        if now < before - margin:
            problems.append(f"{metric} fell from {before:.3f} to {now:.3f} (allowed drop {margin:.3f})")
    if current.get("errors"):
        problems.append(f"{current['errors']} questions errored")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("current", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--margin", type=float, default=0.05)
    args = parser.parse_args(argv)
    current = json.loads(args.current.read_text())["summary"]
    baseline = json.loads(args.baseline.read_text())["summary"]
    problems = regressions(current, baseline, args.margin)
    for p in problems:
        print(f"REGRESSION: {p}")
    if not problems:
        print("No regressions beyond the margin.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

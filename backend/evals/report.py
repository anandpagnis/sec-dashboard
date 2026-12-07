"""Print the results table from several run_eval outputs.

    python -m evals.report evals/results/rag.json evals/results/baseline.json evals/results/graph.json
"""

import json
import sys
from pathlib import Path

from .metrics import markdown_table

NAMES = {"rag": "Today's RAG", "baseline": "create_agent baseline", "graph": "Custom graph (deep)",
         "planner": "Plan, execute, write"}


def main(paths: list[str]) -> None:
    summaries = {}
    for path in paths:
        data = json.loads(Path(path).read_text())
        summaries[NAMES.get(data["config"], data["config"])] = data["summary"]
    print(markdown_table(summaries))


if __name__ == "__main__":
    main(sys.argv[1:])

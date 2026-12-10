#!/usr/bin/env python3
"""Summarize a paired COROSred audit with task-level bootstrap intervals."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random


def task_rate(drafts, delta, length=None):
    indicators = [
        int(any(
            edit["delta"] == delta
            and (length is None or any(p["length"] == length for p in edit["proposals"]))
            for edit in draft["edits"]
        ))
        for draft in drafts
    ]
    count = len(indicators)
    if not count:
        return {"count": 0, "total": 0, "rate": None, "bootstrap_95": None}
    rng = random.Random(20261210)
    boot = sorted(sum(rng.choices(indicators, k=count)) / count for _ in range(10000))
    return {
        "count": sum(indicators), "total": count, "rate": sum(indicators) / count,
        "bootstrap_95": [boot[250], boot[9749]],
    }


def summarize(rows):
    failing = [row for row in rows if not row["passed"]]
    passing = [row for row in rows if row["passed"]]
    edits = [edit for row in rows for edit in row["edits"]]
    groups = {}
    for name, length in (("all", None), ("one_token", 1), ("two_tokens", 2)):
        selected = [
            edit for edit in edits
            if length is None or any(p["length"] == length for p in edit["proposals"])
        ]
        groups[name] = {
            "distinct_edits": len(selected),
            "edit_outcomes": Counter(
                {label: sum(edit["delta"] == delta for edit in selected)
                 for label, delta in (("fix", 1), ("regression", -1), ("neutral", 0))}
            ),
            "repair_coverage": task_rate(failing, 1, length),
            "regression_exposure": task_rate(passing, -1, length),
        }
    return {
        "drafts": len(rows), "baseline_passes": len(passing),
        "drafts_without_queries": sum(not row["editor_queries"] for row in rows),
        "editor_queries": sum(row["editor_queries"] for row in rows),
        "editor_seconds": sum(row["editor_seconds"] for row in rows),
        "generation_seconds": sum(row["generation_seconds"] for row in rows),
        "ast_recoveries_without_pass": sum(
            not row["ast_valid"] and not edit["passed"] and edit["ast_valid"]
            for row in rows for edit in row["edits"]
        ),
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.results.read_text().splitlines()]
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()

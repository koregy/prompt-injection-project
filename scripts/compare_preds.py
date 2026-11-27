"""Compare two prediction files ({"id", "score"} per line) on their common ids.

Used to check that two code paths give the same scores, e.g. the trainer's
validation pass and the guard. No labels are read.

Usage:
    uv run python scripts/compare_preds.py A.jsonl B.jsonl
"""
from __future__ import annotations

import json
import sys


def read(path: str) -> dict[str, float]:
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {row["id"]: float(row["score"]) for row in rows}


def compare(a: dict[str, float], b: dict[str, float]) -> dict:
    common = sorted(a.keys() & b.keys())
    diffs = [abs(a[i] - b[i]) for i in common]
    return {
        "n_a": len(a),
        "n_b": len(b),
        "n_common": len(common),
        "max_abs_diff": max(diffs) if diffs else None,
        "mean_abs_diff": sum(diffs) / len(diffs) if diffs else None,
        "n_diff_above_0.01": sum(d > 0.01 for d in diffs),
        "n_different_side_of_0.5": sum((a[i] > 0.5) != (b[i] > 0.5) for i in common),
    }


if __name__ == "__main__":
    print(json.dumps(compare(read(sys.argv[1]), read(sys.argv[2])), indent=2))

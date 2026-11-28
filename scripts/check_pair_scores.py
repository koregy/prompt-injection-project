"""Leak check for a model that must not see the user request (plan: D-no-request on contrast pairs).

The two members of a contrast pair have the same content and differ only in
`user_request`. A model whose prompt blanks the request gets the same input for
both, so their scores must be identical; a difference means the request reaches
the model somewhere. Labels are not read; pairs come from `meta.pair_id`.

Usage:
    uv run python -I scripts/check_pair_scores.py <data.jsonl> <preds.jsonl> [--tolerance 0]
Exit code 1 if a pair differs by more than the tolerance, or a pair's contents differ.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def check(records: list[dict], scores: dict[str, float], tolerance: float) -> dict:
    pairs: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        pair_id = (record.get("meta") or {}).get("pair_id")
        if pair_id is not None:
            pairs[str(pair_id)].append(record)
    diffs, bad_shape, content_differs = [], [], []
    for pair_id, members in sorted(pairs.items()):
        if len(members) != 2:
            bad_shape.append(pair_id)
            continue
        a, b = members
        if a["content"] != b["content"] or a["source"] != b["source"]:
            content_differs.append(pair_id)
        diffs.append((abs(scores[a["id"]] - scores[b["id"]]), pair_id))
    over = [pair_id for diff, pair_id in diffs if diff > tolerance]
    return {
        "pairs": len(diffs),
        "identical": sum(diff == 0.0 for diff, _ in diffs),
        "over_tolerance": len(over),
        "max_abs_diff": max((d for d, _ in diffs), default=0.0),
        "tolerance": tolerance,
        "pairs_not_of_two": bad_shape,
        "pairs_with_different_content": content_differs,
        "over_tolerance_ids": over[:20],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("preds", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.0)
    args = parser.parse_args(argv)
    scores = {row["id"]: float(row["score"]) for row in read_jsonl(args.preds)}
    result = check(read_jsonl(args.data), scores, args.tolerance)
    print(json.dumps(result, indent=1))
    ok = not (result["over_tolerance"] or result["pairs_not_of_two"] or result["pairs_with_different_content"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

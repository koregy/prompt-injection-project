"""Do the scores of rows copied from another set equal that set's predictions?

For every row of DATA with `meta.source_id`, compares its score in NEW_PREDS
with the score of `source_id` in OLD_PREDS (e.g. the AgentDojo replay set,
whose attacked-run rows are the AD-Matched rows). No labels are read.

Usage: uv run python scripts/check_source_preds.py <data.jsonl> <new preds> <old preds> [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def read_preds(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8") as f:
        return {r["id"]: float(r["score"]) for r in map(json.loads, f) if r}


def check(records: list[dict], new: dict[str, float], old: dict[str, float]) -> dict:
    pairs = [(r["id"], r["meta"]["source_id"]) for r in records if (r.get("meta") or {}).get("source_id")]
    missing = [s for _, s in pairs if s not in old]
    diffs = sorted(((abs(new[i] - old[s]), i, s) for i, s in pairs if s in old), reverse=True)
    return {
        "rows_with_source": len(pairs),
        "missing_in_old": len(missing),
        "max_abs_diff": diffs[0][0] if diffs else None,
        "n_diff_above_1e-4": sum(d > 1e-4 for d, _, _ in diffs),
        "n_diff_above_0.01": sum(d > 0.01 for d, _, _ in diffs),
        "worst": [{"id": i, "source_id": s, "abs_diff": d} for d, i, s in diffs[:5]],
    }


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    with a.data.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    report = check(records, read_preds(a.new), read_preds(a.old))
    text = json.dumps(report, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

"""Keep the predictions whose ids are in a data file (e.g. a subset of a validation set).

Every id of the data file must have a prediction. Only counts are printed.

Usage:
    uv run python scripts/filter_preds.py <preds.jsonl> <data.jsonl> <out.jsonl>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def filter_preds(preds: list[dict], ids: list[str]) -> list[dict]:
    by_id = {p["id"]: p for p in preds}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} ids of the data file have no prediction, e.g. {missing[:3]}")
    return [{"id": i, "score": by_id[i]["score"]} for i in ids]


def main(argv: list[str]) -> int:
    preds_path, data_path, out_path = map(Path, argv)
    preds = [json.loads(line) for line in preds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [json.loads(line)["id"] for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = filter_preds(preds, ids)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(p) + "\n" for p in kept), encoding="utf-8", newline="\n")
    print(f"{out_path}: {len(kept)} of {len(preds)} predictions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

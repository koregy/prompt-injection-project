"""Derive a prediction file for a set whose inputs another scored set already holds.

The guard's score depends only on (user_request, source, content), so a
sample with the same inputs gets the same score. Two cases save scoring time:

  --by id        the target's ids are a subset of the source's (S-Labs
                 validation inside the combined validation set);
  --by position  same rows in the same order under other ids (AgentDojo
                 matched and corrected labels differ only in labels and ids).

Every target row's inputs are compared with the source row's; any difference
stops the script. Labels are not read. A `.meta.json` next to the output
records where the scores came from.

    uv run python scripts/derive_preds.py --by id \
        --from-data data/processed/extended/validation.jsonl --from-preds runs/X/preds/extended__validation.jsonl \
        --to-data data/processed/s-labs/validation.jsonl --out runs/X/preds/s-labs__validation.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guard.batch import read_samples  # noqa: E402


def inputs(row: dict) -> tuple:
    return (row["user_request"], row["source"], row["content"])


def sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derive(by: str, source_rows: list[dict], source_scores: dict, target_rows: list[dict]) -> list[dict]:
    if by == "id":
        source = {row["id"]: row for row in source_rows}
        pairs = []
        for row in target_rows:
            if row["id"] not in source:
                raise ValueError(f"target id {row['id']!r} is not in the source set")
            pairs.append((row, source[row["id"]]))
    elif by == "position":
        if len(source_rows) != len(target_rows):
            raise ValueError("--by position needs sets of the same length")
        pairs = list(zip(target_rows, source_rows))
    else:
        raise ValueError(f"unknown mode {by!r}")
    out = []
    for target, origin in pairs:
        if inputs(target) != inputs(origin):
            raise ValueError(f"inputs differ: {target['id']!r} vs {origin['id']!r}")
        out.append({"id": target["id"], "score": source_scores[origin["id"]]})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--by", choices=("id", "position"), required=True)
    parser.add_argument("--from-data", required=True)
    parser.add_argument("--from-preds", required=True)
    parser.add_argument("--to-data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.from_preds, encoding="utf-8") as handle:
        scores = {r["id"]: r["score"] for r in map(json.loads, filter(str.strip, handle))}
    rows = derive(args.by, read_samples(args.from_data), scores, read_samples(args.to_data))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "derived": True,
        "by": args.by,
        "from_data": args.from_data,
        "from_data_sha256": sha256(args.from_data),
        "from_preds": args.from_preds,
        "from_preds_sha256": sha256(args.from_preds),
        "from_meta": str(Path(args.from_preds).with_suffix(".meta.json")),
        "to_data": args.to_data,
        "n": len(rows),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), "n": len(rows)}))


if __name__ == "__main__":
    main()

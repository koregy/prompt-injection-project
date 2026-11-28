"""Carry predictions over to a data file whose samples have the same inputs.

The two AgentDojo label versions (agentdojo-corrected, agentdojo-matched) hold
the same samples in the same order and differ only in ids and labels. The guard
reads only user_request, source and content, so its scores are the same (in
stage 1b the two prediction files of each run were identical to the last
digit). This writes the second file's predictions from the first file's instead
of scoring the same inputs twice. Labels are never read.

    uv run python scripts/copy_preds_same_inputs.py --from-data A.jsonl --from-preds A_PREDS.jsonl \
        --to-data B.jsonl --out B_PREDS.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ("user_request", "source", "content")


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def inputs(row: dict) -> tuple:
    return tuple(row.get(f) or "" if f == "user_request" else row[f] for f in FIELDS)


def carry_over(from_rows: list[dict], from_preds: list[dict], to_rows: list[dict]) -> list[dict]:
    if len(from_rows) != len(to_rows):
        raise ValueError(f"{len(from_rows)} and {len(to_rows)} samples")
    scores = {p["id"]: p["score"] for p in from_preds}
    if len(scores) != len(from_preds) or set(scores) != {r["id"] for r in from_rows}:
        raise ValueError("predictions do not match the ids of --from-data one to one")
    out = []
    for number, (a, b) in enumerate(zip(from_rows, to_rows), start=1):
        if inputs(a) != inputs(b):
            raise ValueError(f"line {number}: inputs differ ({a['id']} vs {b['id']})")
        out.append({"id": b["id"], "score": scores[a["id"]]})
    return out


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-data", required=True)
    parser.add_argument("--from-preds", required=True)
    parser.add_argument("--to-data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    preds = carry_over(read_jsonl(args.from_data), read_jsonl(args.from_preds), read_jsonl(args.to_data))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(p) + "\n" for p in preds), encoding="utf-8", newline="\n")
    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "carried_over_from": {"data": args.from_data, "preds": args.from_preds,
                              "data_sha256": sha256(args.from_data), "preds_sha256": sha256(args.from_preds)},
        "input": args.to_data, "input_sha256": sha256(args.to_data),
        "note": "same user_request/source/content line by line; scores copied, ids mapped",
        "n_samples": len(preds),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"predictions": str(out), "n": len(preds)}))


if __name__ == "__main__":
    main()

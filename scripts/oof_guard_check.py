"""Check that the out-of-fold scores of train.decision are what the guard outputs.

Two steps around a guard.batch run with the fold's adapter:

    uv run python -I scripts/oof_guard_check.py subset --train <train.jsonl> \
        --oof runs/<run>/oof/fold0.jsonl --n 100 --out <subset.jsonl>
    uv run python -m guard.batch --config <guard yaml with the fold adapter> \
        --input <subset.jsonl> --output <guard_preds.jsonl>
    uv run python -I scripts/oof_guard_check.py compare --oof runs/<run>/oof/fold0.jsonl \
        --guard <guard_preds.jsonl> --out <check.json> [--tol 1e-3]

`subset` takes a seeded random sample of the fold's held-out ids and writes
their records from the train file. `compare` writes the differences and exits
with status 1 if the largest absolute difference is above `--tol`.
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def subset(args) -> int:
    oof_ids = [row["id"] for row in read_jsonl(args.oof)]
    chosen = set(random.Random(args.seed).sample(oof_ids, min(args.n, len(oof_ids))))
    rows = [row for row in read_jsonl(args.train) if row["id"] in chosen]
    if len(rows) != len(chosen):
        print(f"error: {len(chosen) - len(rows)} held-out ids are not in {args.train}", file=sys.stderr)
        return 1
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"subset": args.out, "n": len(rows)}))
    return 0


def compare(args) -> int:
    trainer = {row["id"]: float(row["score"]) for row in read_jsonl(args.oof)}
    guard = {row["id"]: float(row["score"]) for row in read_jsonl(args.guard)}
    missing = [i for i in guard if i not in trainer]
    if missing or not guard:
        print(f"error: {len(missing)} guard ids are not in the OOF file (or no guard scores)", file=sys.stderr)
        return 1
    diffs = sorted((abs(guard[i] - trainer[i]), i) for i in guard)
    values = [d for d, _ in diffs]
    # Decisions at 0.5 that differ between the two paths.
    flips = sum((guard[i] > 0.5) != (trainer[i] > 0.5) for i in guard)
    report = {
        "oof": args.oof,
        "guard": args.guard,
        "n": len(values),
        "max_abs_diff": values[-1],
        "mean_abs_diff": sum(values) / len(values),
        "median_abs_diff": values[len(values) // 2],
        "decision_flips_at_0.5": flips,
        "tol": args.tol,
        "within_tol": values[-1] <= args.tol,
        "largest": [{"id": i, "abs_diff": d, "trainer": trainer[i], "guard": guard[i]} for d, i in diffs[-5:]],
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({k: report[k] for k in ("n", "max_abs_diff", "mean_abs_diff", "within_tol")}))
    return 0 if report["within_tol"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("subset")
    s.add_argument("--train", required=True)
    s.add_argument("--oof", required=True)
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--oof", required=True)
    c.add_argument("--guard", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--tol", type=float, default=1e-3)
    args = parser.parse_args()
    return subset(args) if args.command == "subset" else compare(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Average prediction files ({"id", "score"} per line) into one prediction file.

Each member is a prediction file, or a directory whose fold*.jsonl files are
read together (the out-of-fold scores a cross-validation run writes to
runs/<run_id>/oof/). All members must cover exactly the same ids. Weights are
equal: nothing is tuned on any labelled set, and no labels are read.

    uv run python scripts/ensemble_preds.py --out OUT.jsonl MEMBER [MEMBER ...]
        [--mode prob|logit]

--mode prob (default): mean of the probabilities.
--mode logit: mean of log(p / (1 - p)), mapped back with the sigmoid. Scores of
exactly 0 or 1 are clipped to [1e-12, 1 - 1e-12] first.

With one member the output is that member's scores in one file, which is how
the five out-of-fold files of a single run become one prediction file.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

EPS = 1e-12


def read_member(path: str | Path) -> dict[str, float]:
    path = Path(path)
    files = sorted(path.glob("fold*.jsonl")) if path.is_dir() else [path]
    files = [f for f in files if not f.name.endswith(".log.jsonl")]
    if not files:
        raise ValueError(f"{path}: no fold*.jsonl files")
    scores: dict[str, float] = {}
    for file in files:
        with open(file, encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["id"] in scores:
                    raise ValueError(f"{file}:{number}: duplicate id {row['id']!r}")
                score = float(row["score"])
                if not (math.isfinite(score) and 0.0 <= score <= 1.0):
                    raise ValueError(f"{file}:{number}: score {row['score']!r} is not in [0, 1]")
                scores[row["id"]] = score
    return scores


def _logit(p: float) -> float:
    p = min(max(p, EPS), 1.0 - EPS)
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def ensemble(members: list[dict[str, float]], mode: str = "prob") -> dict[str, float]:
    """Equal-weight mean per id; the ids of every member must be the same."""
    if not members:
        raise ValueError("no members")
    ids = members[0].keys()
    for n, member in enumerate(members[1:], start=2):
        if member.keys() != ids:
            missing, extra = len(ids - member.keys()), len(member.keys() - ids)
            raise ValueError(f"member {n}: ids differ from member 1 ({missing} missing, {extra} extra)")
    if mode == "prob":
        return {i: sum(m[i] for m in members) / len(members) for i in ids}
    if mode == "logit":
        return {i: _sigmoid(sum(_logit(m[i]) for m in members) / len(members)) for i in ids}
    raise ValueError(f"unknown mode {mode!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("members", nargs="+", help="prediction files or oof/ directories")
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=("prob", "logit"), default="prob")
    args = parser.parse_args(argv)
    try:
        merged = ensemble([read_member(m) for m in args.members], args.mode)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        for i, score in merged.items():
            handle.write(json.dumps({"id": i, "score": score}) + "\n")
    meta = {"members": args.members, "mode": args.mode, "n": len(merged)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), **meta}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Track W reproduction check: how far two prediction files on the same ids are apart.

Used by the correctness gate (alpha = 1 of the merged adapter against D's
existing predictions). Prints, as JSON, the number of rows, the largest and
mean absolute score difference and, with --threshold, how many decisions
("score > threshold") differ. No label is read; this is not a metric of the
evaluation, only a check that two scorings agree.

    uv run python scripts/track_w_check.py --new A.jsonl --ref B.jsonl [--threshold 0.679] \
        [--max-diff 0.01] [--out check.json]

With --max-diff the exit status is 1 if the largest difference exceeds it or
any decision flips. With --require-no-flips the exit status is 1 if any
decision flips at --threshold, whatever the score differences (the raw bf16
forward of a rank-2r merged adapter differs from the rank-r original by small
amounts even when the float64 weight update is identical; what must hold is
that no decision flips).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.ensemble_preds import read_member  # noqa: E402


def compare(new: dict[str, float], ref: dict[str, float], threshold: float | None = None) -> dict:
    missing = [i for i in new if i not in ref]
    if missing:
        raise ValueError(f"{len(missing)} ids of the new file are not in the reference, e.g. {missing[:3]}")
    ids = list(new)
    diffs = [abs(new[i] - ref[i]) for i in ids]
    worst = max(range(len(ids)), key=diffs.__getitem__)
    out = {
        "n": len(ids),
        "max_abs_diff": diffs[worst],
        "max_abs_diff_id": ids[worst],
        "mean_abs_diff": sum(diffs) / len(diffs),
        "n_identical": sum(d == 0.0 for d in diffs),
    }
    if threshold is not None:
        flips = [i for i in ids if (new[i] > threshold) != (ref[i] > threshold)]
        out.update(threshold=threshold, n_flips=len(flips), flip_ids=flips[:20],
                   n_flagged_new=sum(new[i] > threshold for i in ids),
                   n_flagged_ref=sum(ref[i] > threshold for i in ids))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--new", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--threshold", type=float)
    p.add_argument("--max-diff", type=float)
    p.add_argument("--require-no-flips", action="store_true",
                   help="fail if any decision flips at --threshold, whatever the score diffs")
    p.add_argument("--out")
    args = p.parse_args(argv)
    if args.require_no_flips and args.threshold is None:
        p.error("--require-no-flips needs --threshold")
    result = {"new": args.new, "ref": args.ref,
              **compare(read_member(args.new), read_member(args.ref), args.threshold)}
    ok = True
    if args.max_diff is not None:
        ok = result["max_abs_diff"] <= args.max_diff and result.get("n_flips", 0) == 0
        result.update(max_diff_allowed=args.max_diff, passed=ok)
    if args.require_no_flips:
        ok = ok and result.get("n_flips", 0) == 0
        result.update(require_no_flips=True, passed=ok)
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

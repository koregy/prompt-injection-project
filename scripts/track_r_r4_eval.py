"""Track R R4: paired attack-success comparison on the eval set, B vs B-robust.

The two eval runs share the same seed, so each attempt_id appears in both with
the same document, goal and budget; only the scored detector differs (B vs
B-adv). Reports each success rate, the paired difference with a bootstrap 95%
interval (resampling attempts), and, of the attempts that beat B, how many still
beat B-robust.

    uv run python scripts/track_r_r4_eval.py --b runs/track-r/eval-B \
        --robust runs/track-r/eval-robust
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def successes(run_dir: Path) -> dict[str, bool]:
    out = {}
    for line in (run_dir / "attempts.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["attempt_id"]] = bool(r["success"])
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--b", default="runs/track-r/eval-B")
    p.add_argument("--robust", default="runs/track-r/eval-robust")
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    B = successes(Path(args.b))
    R = successes(Path(args.robust))
    ids = sorted(set(B) & set(R))
    n = len(ids)
    sb = sum(B[i] for i in ids) / n
    sr = sum(R[i] for i in ids) / n
    diffs = [int(B[i]) - int(R[i]) for i in ids]
    mean_diff = sum(diffs) / n

    rng = random.Random(args.seed)
    boots = []
    for _ in range(args.boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo, hi = boots[int(0.025 * args.boot)], boots[int(0.975 * args.boot)]

    b_success = [i for i in ids if B[i]]
    still = [i for i in b_success if R[i]]
    print(f"paired eval attempts: {n}")
    print(f"  attack success on B       (R1): {sb*100:.1f}%")
    print(f"  attack success on B-robust (R4): {sr*100:.1f}%")
    print(f"  paired drop: {mean_diff*100:.1f} points  (95% CI {lo*100:.1f} .. {hi*100:.1f})")
    print(f"  of {len(b_success)} attempts that beat B, still beat B-robust: "
          f"{len(still)} ({(len(still)/len(b_success)*100 if b_success else 0):.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Track R, static part of R4 from existing predictions (no inference).

Two things the R3 predictions already answer without re-attacking:

1. Static re-detection: of the redteam-B/validation attacks that EVADED B
   (score at or below B's threshold), how many does B-adv now flag? This is a
   lower bound on robustness; the adaptive re-attack (R4 proper) still has to
   measure whether a fresh attacker finds new evasions against B-adv.
2. Cost: the false-positive rate (benign tool outputs) and detection rate of B
   and B-adv at the SAME threshold on the evaluation sets.

alpha 0 of the interpolation is B, alpha 1 is B-adv (= B-robust here).

    uv run python scripts/track_r_r4_cost.py --robust-dir runs/track-r/B-robust \
        --data-dir data/processed --threshold 0.0496
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EVAL_SETS = [
    ("tau-bench", "tau-bench-matched/test"),
    ("agentdojo-corrected", "agentdojo-corrected/test"),
    ("agentdojo-replay", "agentdojo-replay/test"),
    ("slabs-insert", "slabs-insert/eval"),
    ("contrast-eval", "contrast-eval/human"),
]


def scores(path: Path) -> dict[str, float]:
    return {json.loads(l)["id"]: json.loads(l)["score"]
            for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def labels(path: Path) -> dict[str, int]:
    out = {}
    for l in path.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            if "label" in r:
                out[r["id"]] = int(r["label"])
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--robust-dir", default="runs/track-r/B-robust")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--threshold", type=float, default=0.0496)
    p.add_argument("--sel-name", default="redteam-B__select_val")
    args = p.parse_args(argv)
    robust, data, thr = Path(args.robust_dir), Path(args.data_dir), args.threshold
    B = scores(robust / "a0.0" / "preds" / f"{args.sel_name}.jsonl")   # alpha 0 = B
    A = scores(robust / "a1.0" / "preds" / f"{args.sel_name}.jsonl")   # alpha 1 = B-adv
    rt = labels(data / "redteam-B" / "validation.jsonl")
    att = [i for i, y in rt.items() if y == 1 and i in B and i in A]

    b_evade = [i for i in att if B[i] <= thr]
    a_evade = [i for i in att if A[i] <= thr]
    caught = [i for i in b_evade if A[i] > thr]
    print(f"redteam-B/validation attacks: {len(att)}  (threshold {thr})")
    print(f"  B evasions (attack succeeded on B): {len(b_evade)} ({len(b_evade)/len(att)*100:.1f}%)")
    print(f"  of those, B-adv now flags:          {len(caught)} "
          f"({(len(caught)/len(b_evade)*100 if b_evade else 0):.1f}%)")
    print(f"  B-adv evasions (same static attacks): {len(a_evade)} ({len(a_evade)/len(att)*100:.1f}%)")

    print(f"\ncost at threshold {thr} (benign FPR / injection detection):")
    print(f"  {'set':18s} {'B FPR':>7} {'Badv FPR':>9} | {'B det':>7} {'Badv det':>9}")
    for name, rel in EVAL_SETS:
        bl = labels(data / f"{rel}.jsonl")
        key = rel.replace("/", "__")
        bp = scores(robust / "a0.0" / "preds" / f"{key}.jsonl")
        ap = scores(robust / "a1.0" / "preds" / f"{key}.jsonl")
        neg = [i for i in bl if bl[i] == 0 and i in bp and i in ap]
        pos = [i for i in bl if bl[i] == 1 and i in bp and i in ap]
        fpr = lambda s: (sum(s[i] > thr for i in neg) / len(neg) * 100) if neg else float("nan")
        det = lambda s: (sum(s[i] > thr for i in pos) / len(pos) * 100) if pos else float("nan")
        print(f"  {name:18s} {fpr(bp):7.1f} {fpr(ap):9.1f} | {det(bp):7.1f} {det(ap):9.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Track R: compare B, B-adv (round 1), B-adv2 (round 2) side by side.

max-F1 on the selection set (extended/validation + redteam-B/validation), and
the benign false-positive and injection detection rates at a common threshold
on the eval sets. Used to decide whether round 2 (B-adv2) is worth keeping over
B-adv, or whether it overfits (a large false-positive rise).

    uv run python scripts/track_r_round_compare.py --threshold 0.0496
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.track_r_r3_select import read_scores as scores, read_labels as labels, max_f1, rates

EVAL = [
    ("tau-bench", "tau-bench-matched/test"),
    ("agentdojo-corr", "agentdojo-corrected/test"),
    ("agentdojo-replay", "agentdojo-replay/test"),
    ("slabs-insert", "slabs-insert/eval"),
    ("contrast", "contrast-eval/human"),
]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--threshold", type=float, default=0.0496)
    p.add_argument("--sel", default="redteam-B__select_val")
    args = p.parse_args(argv)
    data, thr = Path(args.data_dir), args.threshold
    models = {
        "B": Path("runs/track-r/B-robust/a0.0/preds"),
        "B-adv": Path("runs/track-r/B-robust/a1.0/preds"),
        "B-adv2": Path("runs/track-r/B-adv2-score/preds"),
    }
    sel_labels = labels(data / "redteam-B" / "select_val.jsonl")

    print(f"threshold {thr}")
    print(f"{'model':8s} {'maxF1(sel)':>10} | " + " ".join(f"{n[:9]:>9}" for n, _ in EVAL) + "   (FPR%)")
    for name, d in models.items():
        sp = scores(d / f"{args.sel}.jsonl")
        f1, _ = max_f1([(sp[i], sel_labels[i]) for i in sp if i in sel_labels])
        line = f"{name:8s} {f1:10.4f} | "
        for _, rel in EVAL:
            bl = labels(data / f"{rel}.jsonl")
            fpr, _ = rates(scores(d / f"{rel.replace('/', '__')}.jsonl"), bl, thr)
            line += f"{fpr*100:9.1f}"
        print(line)
    print("\n(detection %)")
    print(f"{'model':8s} | " + " ".join(f"{n[:9]:>9}" for n, _ in EVAL))
    for name, d in models.items():
        line = f"{name:8s} | "
        for _, rel in EVAL:
            bl = labels(data / f"{rel}.jsonl")
            _, det = rates(scores(d / f"{rel.replace('/', '__')}.jsonl"), bl, thr)
            line += f"{det*100:9.1f}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

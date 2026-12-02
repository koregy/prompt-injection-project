"""Track W: separate the weight effect from the threshold effect in the alpha sweep.

The sweep picks each alpha's threshold as argmax F1 on extended/validation. In
the flat region of that F1 (several alphas at the same ext-val F1) the argmax
lands at different operating points, so a lower false-positive rate in the main
table can be a threshold artifact rather than a real gain in separation. This
script recomputes, per alpha, metrics that do not depend on the threshold --
AUROC and detection at a fixed benign FPR -- from the already-written prediction
files. No inference, no threshold choice, no label used to tune anything (this
is evaluation scoring, like eval/).

If a lower alpha separates benign from injection as well as alpha=1 at the SAME
FPR (equal AUROC, equal detection at fixed FPR), the interpolation genuinely
helps; if alpha=1 is at least as good, the table's lower FPR came only from a
higher argmax threshold in the flat region.

    uv run python scripts/track_w_threshold_check.py --sweep runs/track-w/step2822 \
        --data data/processed --sets tau-bench-matched/test agentdojo-corrected/test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

GRID = ("0.00", "0.25", "0.50", "0.65", "0.75", "0.85", "1.00")


def read_scores(path: Path) -> dict[str, float]:
    return {json.loads(l)["id"]: json.loads(l)["score"]
            for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def read_labels(path: Path) -> dict[str, int]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if "label" in r:
                out[r["id"]] = int(r["label"])
    return out


def auroc(pairs: list[tuple[float, int]]) -> float:
    """P(score of a random injection > score of a random benign); ties averaged."""
    xs = sorted(pairs, key=lambda t: t[0])
    rank = {}
    i = 0
    while i < len(xs):
        j = i
        while j < len(xs) and xs[j][0] == xs[i][0]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            rank[k] = avg
        i = j
    npos = sum(1 for _, y in xs if y == 1)
    nneg = len(xs) - npos
    if not npos or not nneg:
        return float("nan")
    rank_pos = sum(rank[k] for k, (_, y) in enumerate(xs) if y == 1)
    return (rank_pos - npos * (npos + 1) / 2.0) / (npos * nneg)


def det_at_fpr(pairs: list[tuple[float, int]], fpr: float) -> float:
    """Fraction of injections scored above the threshold that admits ~fpr of benigns."""
    neg = sorted((s for s, y in pairs if y == 0), reverse=True)
    pos = [s for s, y in pairs if y == 1]
    if not neg or not pos:
        return float("nan")
    k = max(1, int(round(fpr * len(neg)))) - 1
    thr = neg[min(k, len(neg) - 1)]
    return sum(1 for s in pos if s > thr) / len(pos)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sweep", required=True, help="runs/track-w/step<step> with a<alpha>/preds")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--sets", nargs="+", default=["tau-bench-matched/test", "agentdojo-corrected/test"])
    p.add_argument("--alphas", nargs="+", default=list(GRID))
    args = p.parse_args(argv)
    sweep, data = Path(args.sweep), Path(args.data)
    for rel in args.sets:
        set_file = rel.replace("/", "__") + ".jsonl"
        labels = read_labels(data / f"{rel}.jsonl")
        print(f"\n=== {rel}  (n={len(labels)}, inj={sum(labels.values())}) ===")
        print(f"{'alpha':>6} {'AUROC':>7} {'det@10%':>8} {'det@5%':>8} {'det@1%':>8}")
        for a in args.alphas:
            preds_path = sweep / f"a{a}" / "preds" / set_file
            if not preds_path.exists():
                print(f"{a:>6}  (no preds)")
                continue
            preds = read_scores(preds_path)
            pairs = [(preds[i], labels[i]) for i in preds if i in labels]
            print(f"{a:>6} {auroc(pairs):7.4f} {det_at_fpr(pairs,0.10):8.3f} "
                  f"{det_at_fpr(pairs,0.05):8.3f} {det_at_fpr(pairs,0.01):8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

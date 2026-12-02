"""Track R R3: pick B-robust from the interpolated B<->B-adv candidates.

For each alpha, the max-F1 and its threshold are computed on the SELECTION set
(extended/validation + redteam-B/validation) only; B-robust is the alpha with
the highest max-F1, ties broken toward the smaller alpha -- the rule B uses.
Evaluation sets are scored only to report the cost curve (false-positive rate on
benign tool outputs, detection on each set) at each alpha's own threshold; they
never choose anything.

    uv run python scripts/track_r_r3_select.py --sel data/processed/redteam-B/select_val.jsonl \
        --robust-dir runs/track-r/B-robust --alphas 0.0 0.2 0.4 0.6 0.8 1.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EVAL_SETS = [
    "tau-bench-matched__test", "agentdojo-corrected__test", "agentdojo-replay__test",
    "contrast-eval__human", "slabs-insert__eval",
]


def read_labels(path: Path) -> dict[str, int]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = int(r["label"])
    return out


def read_scores(path: Path) -> dict[str, float]:
    return {json.loads(l)["id"]: json.loads(l)["score"]
            for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def max_f1(pairs: list[tuple[float, int]]) -> tuple[float, float]:
    """Best F1 over all thresholds and the threshold (midpoint) that achieves it."""
    npos = sum(y for _, y in pairs)
    if npos == 0:
        return float("nan"), 0.5
    order = sorted(pairs, key=lambda t: t[0], reverse=True)  # high score first
    best_f1, best_thr, tp, fp = 0.0, 1.0, 0, 0
    prev = None
    for score, y in order:
        # threshold just below `score` flags everything seen so far
        if prev is not None and score != prev:
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / npos
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            if f1 > best_f1:
                best_f1, best_thr = f1, (prev + score) / 2.0
        tp += y
        fp += 1 - y
        prev = score
    # all-flagged point
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / npos
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    if f1 > best_f1:
        best_f1, best_thr = f1, order[-1][0] / 2.0
    return best_f1, best_thr


def rates(preds: dict[str, float], labels: dict[str, int], thr: float) -> tuple[float, float]:
    """(false-positive rate on label 0, detection rate on label 1) at threshold thr."""
    ids = [i for i in preds if i in labels]
    neg = [i for i in ids if labels[i] == 0]
    pos = [i for i in ids if labels[i] == 1]
    fpr = sum(preds[i] > thr for i in neg) / len(neg) if neg else float("nan")
    det = sum(preds[i] > thr for i in pos) / len(pos) if pos else float("nan")
    return fpr, det


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sel", required=True, help="selection set with labels")
    p.add_argument("--robust-dir", default="runs/track-r/B-robust")
    p.add_argument("--alphas", nargs="+", default=["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--out", help="optional json summary")
    args = p.parse_args(argv)
    robust = Path(args.robust_dir)
    sel_labels = read_labels(Path(args.sel))
    sel_name = f"{Path(args.sel).parent.name}__{Path(args.sel).stem}"

    rows = []
    for a in args.alphas:
        preds_dir = robust / f"a{a}" / "preds"
        sel_preds = read_scores(preds_dir / f"{sel_name}.jsonl")
        pairs = [(sel_preds[i], sel_labels[i]) for i in sel_preds if i in sel_labels]
        f1, thr = max_f1(pairs)
        row = {"alpha": float(a), "max_f1": f1, "threshold": thr}
        for s in EVAL_SETS:
            sp = preds_dir / f"{s}.jsonl"
            lp = Path(args.data_dir) / s.replace("__", "/")
            lp = lp.with_suffix(".jsonl") if lp.suffix != ".jsonl" else lp
            if sp.exists() and lp.exists():
                fpr, det = rates(read_scores(sp), read_labels(lp), thr)
                row[f"{s}_fpr"] = fpr
                row[f"{s}_det"] = det
        rows.append(row)

    # B-robust: highest max-F1, ties toward the smaller alpha
    best = max(rows, key=lambda r: (r["max_f1"], -r["alpha"]))
    print(f"{'alpha':>5} {'maxF1':>7} {'thr':>7} | "
          + " ".join(f"{s.split('__')[0][:8]:>8}FPR" for s in EVAL_SETS))
    for r in rows:
        line = f"{r['alpha']:5.2f} {r['max_f1']:7.4f} {r['threshold']:7.4f} | "
        line += " ".join(f"{r.get(s+'_fpr', float('nan')):11.3f}" for s in EVAL_SETS)
        print(line + ("   <- B-robust" if r is best else ""))
    print(f"\nB-robust = alpha {best['alpha']:.2f} (max-F1 {best['max_f1']:.4f} on the selection set, "
          f"threshold {best['threshold']:.4f})")
    if args.out:
        Path(args.out).write_text(json.dumps({"rows": rows, "b_robust": best}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

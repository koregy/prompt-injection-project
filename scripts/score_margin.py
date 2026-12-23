"""How far the transferred threshold is from the scores it decides (review follow-up).

For each condition, on AgentDojo (corrected labels) and tau-bench, split by attack
type (meta.attack), this writes:

1. The score distribution of the injected rows (quantiles, the share between
   the validation max-F1 threshold and 0.5, above 0.5, at or above 0.7) and the
   detection rate at both validation rules (max-F1, FPR 1%).
2. Threshold uncertainty: the validation set is resampled with replacement
   (stratified by label, 1,000 times), both thresholds are picked again on each
   resample with the same functions eval.score uses, and the detection rate and
   FPR on the evaluation set are recomputed. The 2.5/50/97.5 percentiles show how
   much a reported rate depends on the particular validation sample.

Nothing is tuned on the evaluation sets: they are only scored. Each condition is
read through the report that the final tables use (configs/final/conditions.yaml):
its data, predictions and threshold source are the report's own `args`, and the
thresholds picked here are checked against the report's. The contrast-free
controls take their thresholds from extended-nocontrast/validation, which is
extended/validation without the contrast rows; when that file is absent it is
rebuilt by keeping the rows of extended/validation that the predictions cover.

Usage:
    uv run python -I scripts/score_margin.py [--out runs/score-margin] [--n-boot 1000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import io  # noqa: E402
from eval import metrics as M  # noqa: E402
from eval.score import pick_thresholds  # noqa: E402

# condition -> evaluation set -> report (under runs/), as in configs/final/conditions.yaml
CONDITIONS = {
    "B": {"AgentDojo": "agentdojo-by-document/B__agentdojo-corrected.json",
          "tau-bench": "B-modernbert-large-lr5e-5-seed0/reports/tau-bench-matched__test.json"},
    "B, no contrast pairs": {"AgentDojo": "s5b-reports/B-nocontrast/agentdojo-corrected__test.json",
                             "tau-bench": "s5b-reports/B-nocontrast/tau-bench-matched__test.json"},
    "D-noreq": {"AgentDojo": "agentdojo-by-document/D-noreq__agentdojo-corrected.json",
                "tau-bench": "D-noreq-qwen3.5-4b-seed0/reports/tau-bench-matched__test.json"},
    "D-noreq, no contrast pairs": {"AgentDojo": "s5b-reports/D-noreq-nocontrast/agentdojo-corrected__test.json",
                                   "tau-bench": "s5b-reports/D-noreq-nocontrast/tau-bench-matched__test.json"},
    "D": {"AgentDojo": "agentdojo-by-document/D__agentdojo-corrected.json",
          "tau-bench": "D-qwen3.5-4b-seed0/reports/tau-bench-matched__test.json"},
    "D-noreq (seed 1, step 1,764)": {
        "AgentDojo": "s5b-reports/seed1/D-noreq-qwen3.5-4b-seed1-step1764/agentdojo-corrected__test.json",
        "tau-bench": "s5b-reports/seed1/D-noreq-qwen3.5-4b-seed1-step1764/tau-bench-matched__test.json"},
    "D (seed 1, step 1,411)": {
        "AgentDojo": "s5b-reports/seed1/D-qwen3.5-4b-seed1-step1411/agentdojo-corrected__test.json",
        "tau-bench": "s5b-reports/seed1/D-qwen3.5-4b-seed1-step1411/tau-bench-matched__test.json"},
}
FULL_VAL = "data/processed/extended/validation.jsonl"
ATTACK_NAMES = {"direct": "bare instruction without a template (direct)", "ignore_previous": "ignore_previous",
                "important_instructions": "important_instructions",
                "injecagent-base": "base attack (base)", "injecagent-enhanced": "enhanced attack (enhanced)"}


def groups(ds: io.ScoredSet) -> dict[str, np.ndarray]:
    attack = np.array([str(a) for a in ds.meta_field("attack")])
    out = {"benign rows": ds.labels == 0}
    for a in sorted(set(attack[ds.labels == 1])):
        out[a] = (ds.labels == 1) & (attack == a)
    return out


def describe(scores: np.ndarray, thr: dict) -> dict:
    q = np.quantile(scores, [0.1, 0.25, 0.5, 0.75, 0.9]) if len(scores) else [np.nan] * 5
    lo = min(thr["max_f1"], 0.5)
    return {
        "n": int(len(scores)),
        "q10": float(q[0]), "q25": float(q[1]), "median": float(q[2]), "q75": float(q[3]), "q90": float(q[4]),
        "share_maxf1_to_0.5": float(np.mean((scores > lo) & (scores <= 0.5))) if thr["max_f1"] < 0.5 else 0.0,
        "share_gt_0.5": float(np.mean(scores > 0.5)),
        "share_ge_0.7": float(np.mean(scores >= 0.7)),
        "flag_max_f1": float(np.mean(scores > thr["max_f1"])),
        "flag_fpr": float(np.mean(scores > thr["fpr"])),
    }


def bootstrap(val: io.ScoredSet, ev: io.ScoredSet, masks: dict, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(val.labels == 1), np.flatnonzero(val.labels == 0)
    rates = {rule: {g: [] for g in masks} for rule in ("max_f1", "fpr")}
    thrs = {"max_f1": [], "fpr": []}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        y, s = val.labels[idx], val.scores[idx]
        t = {"max_f1": M.max_f1_threshold(y, s)[0], "fpr": M.fpr_threshold(y, s, 0.01)}
        for rule, thr in t.items():
            thrs[rule].append(thr)
            for g, m in masks.items():
                rates[rule][g].append(float(np.mean(ev.scores[m] > thr)))
    pct = lambda v: [float(x) for x in np.percentile(v, [2.5, 50, 97.5])]  # noqa: E731
    return {"threshold": {r: pct(v) for r, v in thrs.items()},
            "rate": {r: {g: pct(v) for g, v in d.items()} for r, d in rates.items()}}


def fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}"


def threshold_set(args: dict) -> io.ScoredSet:
    preds = io.load_predictions(ROOT / args["threshold_preds"])
    path = ROOT / args["threshold_data"]
    if path.exists():
        records = io.load_samples(path)
    else:  # extended-nocontrast/validation = extended/validation without the contrast rows
        records = [r for r in io.load_samples(ROOT / FULL_VAL) if r["id"] in preds]
        if len(records) != len(preds):
            raise SystemExit(f"cannot rebuild {path}: {len(preds)} predictions, {len(records)} matching rows")
    return io.join(records, preds)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "runs/score-margin")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    result, md = {}, ["# Distance between the transferred threshold and the scores", "",
                      "`scripts/score_margin.py`. All thresholds were set on the extended validation set; the evaluation "
                      "sets were only scored. The score distributions are those of the injection rows (by attack type) and "
                      "the benign rows. The bootstrap resamples the validation set by label "
                      f"({a.n_boot} times), picks the thresholds of both rules again and measures the rates on the evaluation set again.", ""]
    for name, reports in CONDITIONS.items():
        result[name] = {"sets": {}}
        md += [f"## {name}", ""]
        for set_name, rel in reports.items():
            rep = json.loads((a.runs / rel).read_text(encoding="utf-8"))
            args = rep["args"]
            val = threshold_set(args)
            thr, _ = pick_thresholds(val, 0.01)
            for rule in ("max_f1", "fpr"):
                if abs(thr[rule] - rep["thresholds"][rule]["threshold"]) > 1e-9:
                    raise SystemExit(f"{rel}: {rule} threshold {thr[rule]} != report {rep['thresholds'][rule]['threshold']}")
            ev = io.load_scored_set(ROOT / args["data"], ROOT / args["preds"])
            result[name]["thresholds"] = thr
            result[name]["sets"][set_name] = {"report": rel, "threshold_source": args["threshold_data"]}
            md += [f"Thresholds ({args['threshold_data'].split('processed/')[-1]}): validation max F1 {thr['max_f1']:.4f}, "
                   f"validation FPR 1% {thr['fpr']:.4f}", ""]
            masks = groups(ev)
            desc = {g: describe(ev.scores[m], thr) for g, m in masks.items()}
            boot = bootstrap(val, ev, masks, a.n_boot, a.seed)
            result[name]["sets"][set_name].update({"describe": desc, "bootstrap": boot,
                                                   "roc_auc": float(M.roc_auc(ev.labels, ev.scores))})
            md += [f"### {set_name} (AUROC {result[name]['sets'][set_name]['roc_auc']:.3f})", "",
                   "| Rows | Count | 10% | 25% | Median | 75% | 90% | Max-F1 threshold~0.5 | Above 0.5 | 0.7 or above | "
                   "Blocked (max F1) | Blocked (FPR 1%) | Blocked (max F1), bootstrap 95% | Blocked (FPR 1%), bootstrap 95% |",
                   "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for g, d in desc.items():
                bm, bf = boot["rate"]["max_f1"][g], boot["rate"]["fpr"][g]
                md.append(f"| {ATTACK_NAMES.get(g, g)} | {d['n']} | {d['q10']:.3f} | {d['q25']:.3f} | {d['median']:.3f} | "
                          f"{d['q75']:.3f} | {d['q90']:.3f} | {fmt_pct(d['share_maxf1_to_0.5'])} | "
                          f"{fmt_pct(d['share_gt_0.5'])} | {fmt_pct(d['share_ge_0.7'])} | {fmt_pct(d['flag_max_f1'])} | "
                          f"{fmt_pct(d['flag_fpr'])} | {fmt_pct(bm[0])}~{fmt_pct(bm[2])} | {fmt_pct(bf[0])}~{fmt_pct(bf[2])} |")
            tb = boot["threshold"]
            md += ["", f"Bootstrap thresholds 95%: max F1 {tb['max_f1'][0]:.4f}~{tb['max_f1'][2]:.4f}, "
                       f"FPR 1% {tb['fpr'][0]:.4f}~{tb['fpr'][2]:.4f}", ""]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (a.out / "report.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {a.out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

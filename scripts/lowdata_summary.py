"""Paired comparisons and summary tables of the low-data runs (plan v8, stage 1c).

compare: for every size and subset seed, D-basic minus Q-head-prompt on each
evaluation set through `python -m eval.score --compare-preds` (the only metric
code); thresholds for the tool-output sets come from each run's own S-Labs
validation predictions. Writes <compare-dir>/n{N}-s{S}__<set>.json.

table: reads the reports and comparison files and writes a Markdown summary
(per seed with bootstrap intervals; per size the mean and range over the three
seeds, never a pooled interval) plus the reference rows (0 samples: the
untrained judge; 11,089 samples: the stage-1b runs and their readout
comparison). Only numbers already in the reports are read; nothing here
computes a metric.

    uv run python scripts/lowdata_summary.py compare --runs runs --data-root <repo>/data
    uv run python scripts/lowdata_summary.py table --runs runs --ref-runs <main>/runs --out runs/lowdata-compare/summary.md
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

SETS = {
    "s-labs__validation": "processed/s-labs/validation.jsonl",
    "slabs-insert__eval": "processed/slabs-insert/eval.jsonl",
    "agentdojo-corrected__test": "processed/agentdojo-corrected/test.jsonl",
    "agentdojo-matched__test": "processed/agentdojo-matched/test.jsonl",
}
VAL = "s-labs__validation"
REFS = {"judge (0)": "judge-D-basic-prompt-qwen3.5-4b", "D-basic (11,089)": "D-basic-qwen3.5-4b-seed0",
        "Q-head-prompt (11,089)": "Q-head-prompt-qwen3.5-4b-seed0"}


def run_id(cond: str, n: int, s: int) -> str:
    return f"LD-{cond}-n{n}-s{s}"


def compare(args) -> None:
    out = Path(args.compare_dir)
    out.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    for n in args.sizes:
        for s in args.seeds:
            d = Path(args.runs) / run_id("D-basic", n, s) / "preds"
            q = Path(args.runs) / run_id("Q-head-prompt", n, s) / "preds"
            for name, rel in SETS.items():
                cmd = [sys.executable, "-m", "eval.score", "--data", str(data_root / rel),
                       "--preds", str(d / f"{name}.jsonl"), "--compare-preds", str(q / f"{name}.jsonl"),
                       "--out", str(out / f"n{n}-s{s}__{name}.json")]
                if name != VAL:
                    cmd += ["--threshold-data", str(data_root / SETS[VAL]),
                            "--threshold-preds", str(d / f"{VAL}.jsonl"),
                            "--compare-threshold-preds", str(q / f"{VAL}.jsonl")]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            print(f"compared n{n} s{s}", flush=True)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def model_numbers(report: dict) -> dict:
    full = report["results"]["full"]
    row = {"auroc": full["roc_auc"], "det1": full["eval_set_fpr"]["detection_rate"]}
    if "transferred" in full:
        t = full["transferred"]["max_f1"]
        row.update(t_f1=t["f1"], t_det=t["detection_rate"], t_fpr=t["fpr"])
    elif "self_max_f1" in full:
        row.update(t_f1=full["self_max_f1"]["f1"])
    return row


def diff_numbers(report: dict) -> dict:
    c = report["results"]["comparison"]
    row = {"auroc": c["roc_auc"], "det1": c["detection_rate_at_eval_set_fpr"]}
    if "transferred" in c:
        t = c["transferred"]["max_f1"]
        row.update(t_f1=t["f1"], t_det=t["detection_rate"], t_fpr=t["fpr"])
    return row


def ci(x: dict | None, pct: bool = False, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    v = x.get("point", x.get("diff"))
    f = (lambda a: f"{a * 100:+.1f}" if signed else f"{a * 100:.1f}") if pct else (
        lambda a: f"{a:+.4f}" if signed else f"{a:.4f}")
    return f"{f(v)} ({f(x['lo'])}..{f(x['hi'])})"


def point(x):
    return x.get("point", x.get("diff"))


def excludes_zero(x) -> int:
    return 1 if x["lo"] > 0 else -1 if x["hi"] < 0 else 0


def table(args) -> None:
    runs, ref_runs, cdir = Path(args.runs), Path(args.ref_runs), Path(args.compare_dir)
    lines, data = [], {"per_seed": [], "summary": [], "references": []}
    metrics = [("auroc", "AUROC", False), ("det1", "detection at 1% FPR (%)", True)]
    tmetrics = [("t_f1", "F1", False), ("t_det", "detection (%)", True), ("t_fpr", "FPR (%)", True)]
    for name in SETS:
        lines += [f"## {name}", "", "Threshold-free (bootstrap 95% intervals; diff = D-basic minus Q-head-prompt, paired):", "",
                  "| n | seed | D-basic AUROC | Q-head-prompt AUROC | diff AUROC | D-basic det@1% | Q-head-prompt det@1% | diff det@1% |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        summary_rows = []
        for n in args.sizes:
            per = []
            for s in args.seeds:
                d = model_numbers(load(runs / run_id("D-basic", n, s) / "reports" / f"{name}.json"))
                q = model_numbers(load(runs / run_id("Q-head-prompt", n, s) / "reports" / f"{name}.json"))
                c = diff_numbers(load(cdir / f"n{n}-s{s}__{name}.json"))
                per.append((d, q, c))
                data["per_seed"].append({"set": name, "n": n, "seed": s, "D-basic": d, "Q-head-prompt": q, "diff": c})
                lines.append(f"| {n} | {s} | {ci(d['auroc'])} | {ci(q['auroc'])} | {ci(c['auroc'], signed=True)} | "
                             f"{ci(d['det1'], True)} | {ci(q['det1'], True)} | {ci(c['det1'], True, True)} |")
            summary_rows.append((n, per))
        lines += ["", "Per size over the three subset seeds: mean (min..max) of the point values; "
                  "'CI>0 / CI<0' counts seeds whose paired interval lies above / below zero:", "",
                  "| n | metric | D-basic | Q-head-prompt | diff | seeds CI>0 / CI<0 |", "| --- | --- | --- | --- | --- | --- |"]
        for n, per in summary_rows:
            for key, label, pct in metrics + (tmetrics if name != VAL else []):
                vals = {k: [point(x[i][key]) for x in per] for i, k in enumerate(("D", "Q", "diff"))}
                scale = 100 if pct else 1
                fmt = (lambda v: f"{v * scale:.1f}") if pct else (lambda v: f"{v:.4f}")
                sfmt = (lambda v: f"{v * scale:+.1f}") if pct else (lambda v: f"{v:+.4f}")
                signs = [excludes_zero(x[2][key]) for x in per]
                cell = lambda vs, f: f"{f(statistics.mean(vs))} ({f(min(vs))}..{f(max(vs))})"
                lines.append(f"| {n} | {label if key[:2] != 't_' else 'transferred ' + label} | {cell(vals['D'], fmt)} | "
                             f"{cell(vals['Q'], fmt)} | {cell(vals['diff'], sfmt)} | {signs.count(1)} / {signs.count(-1)} |")
                data["summary"].append({"set": name, "n": n, "metric": key, "D-basic": vals["D"],
                                        "Q-head-prompt": vals["Q"], "diff": vals["diff"], "ci_signs": signs})
        if name != VAL:
            lines += ["", "Transferred threshold (max F1 on S-Labs validation of the same run), per seed:", "",
                      "| n | seed | D F1 | Q F1 | D det (%) | Q det (%) | D FPR (%) | Q FPR (%) | diff FPR (points) |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for n, per in summary_rows:
                for s, (d, q, c) in zip(args.seeds, per):
                    lines.append(f"| {n} | {s} | {point(d['t_f1']):.3f} | {point(q['t_f1']):.3f} | "
                                 f"{point(d['t_det']) * 100:.1f} | {point(q['t_det']) * 100:.1f} | "
                                 f"{ci(d['t_fpr'], True)} | {ci(q['t_fpr'], True)} | {ci(c['t_fpr'], True, True)} |")
        lines += ["", "Reference rows (existing reports, not rerun):", "",
                  "| model | AUROC | det@1% (%) | transferred F1 | transferred det (%) | transferred FPR (%) |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for label, rid in REFS.items():
            r = model_numbers(load(ref_runs / rid / "reports" / f"{name}.json"))
            data["references"].append({"set": name, "model": label, **r})
            t = lambda k, pct: ("n/a" if k not in r else (f"{point(r[k]) * 100:.1f}" if pct else f"{point(r[k]):.3f}"))
            lines.append(f"| {label} | {ci(r['auroc'])} | {ci(r['det1'], True)} | {t('t_f1', False)} | "
                         f"{t('t_det', True)} | {t('t_fpr', True)} |")
        ro = ref_runs / "ablation-compare" / f"readout__{name}.json"
        if ro.exists():
            c = diff_numbers(load(ro))
            data["references"].append({"set": name, "model": "diff at 11,089", **c})
            lines.append(f"| diff D-basic minus Q-head-prompt at 11,089 | {ci(c['auroc'], signed=True)} | "
                         f"{ci(c['det1'], True, True)} | | | {ci(c.get('t_fpr'), True, True)} |")
        lines.append("")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["compare", "table"])
    p.add_argument("--runs", default="runs")
    p.add_argument("--ref-runs", default="runs")
    p.add_argument("--data-root", default="data")
    p.add_argument("--compare-dir", default="runs/lowdata-compare")
    p.add_argument("--out", default="runs/lowdata-compare/summary.md")
    p.add_argument("--sizes", type=int, nargs="+", default=[100, 1000])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    compare(args) if args.mode == "compare" else table(args)


if __name__ == "__main__":
    main()

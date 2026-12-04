"""Re-read the final-table reports with thresholds picked on another validation set (review test 3).

For each condition and slot of configs/final/conditions.yaml whose cell uses a
threshold transferred from extended/validation, this runs eval.score again with
the report's own arguments (data, predictions, breakdowns, clusters, resamples,
seed), changing only --threshold-data and --threshold-preds, and writes
<out>/<condition>/<slot>.json. A table then puts the old and the new reading
side by side (threshold, detection, FPR, pair accuracy; both rules). Every
number is read from an eval.score report; nothing is computed here.

The new threshold predictions are <run>/preds/<--threshold-preds-name> in the
run folder of the old ones (scripts/mismatch_preds.py writes them).

Usage:
    uv run python -I scripts/rethreshold_reports.py --conditions B D-noreq D \
        --threshold-data data/processed/extended-mismatch/validation.jsonl \
        --threshold-preds-name extended-mismatch__validation.jsonl --out runs/review-test3
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SLOTS = ("slabs_val", "insert", "agentdojo", "tau", "replay", "contrast_draft", "contrast_human")
PROJECT_MARKER = re.compile(r"^.*?prompt-injection-project[\\/](?:\.claude[\\/]worktrees[\\/][^\\/]+[\\/])?")


def rel(path: str | None) -> str | None:
    """A path from a report's args, relative to the repository root (reports from other machines too)."""
    if path is None:
        return None
    return PROJECT_MARKER.sub("", path).replace("\\", "/")


def report_path(spec) -> str | None:
    if spec is None:
        return None
    if isinstance(spec, str):
        return spec
    if spec.get("thr", "max_f1") in ("max_f1", "fpr"):
        return spec["file"]
    return None  # self or frozen thresholds do not come from extended/validation


def command(args: dict, threshold_data: str, threshold_preds: str, out: Path) -> list[str]:
    cmd = [sys.executable, "-m", "eval.score", "--data", rel(args["data"]), "--preds", rel(args["preds"]),
           "--out", str(out), "--threshold-data", threshold_data, "--threshold-preds", threshold_preds,
           "--target-fpr", str(args["target_fpr"]), "--n-resamples", str(args["n_resamples"]),
           "--seed", str(args["seed"])]
    for field in args.get("breakdown_by") or []:  # one flag per field
        cmd += ["--breakdown-by", field]
    if args.get("length_edges"):
        cmd += ["--length-edges", ",".join(str(e) for e in args["length_edges"])]
    for path in args.get("exclude_ids") or []:
        cmd += ["--exclude-ids", rel(path)]
    if args.get("cluster_by"):
        cmd += ["--cluster-by", args["cluster_by"]]
    if args.get("frozen_config") or args.get("compare_preds"):
        raise SystemExit(f"{args['out']}: frozen or compare reports are not re-read here")
    return cmd


def point(entry: dict, key: str):
    value = entry.get(key)
    return value.get("point") if isinstance(value, dict) else value


def cells(report: dict, rule: str) -> dict:
    full = report["results"]["full"]
    t = full["transferred"][rule]
    return {
        "threshold": t["threshold"],
        "det": point(t, "detection_rate") if full.get("n_injection") else None,
        "fpr": point(t, "fpr") if full.get("n_benign") else None,
        "pair": point(t, "pair_accuracy"),
    }


def fmt(old, new, pct=True) -> str:
    if old is None and new is None:
        return "—"
    show = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.4f}")
    if new is None or old is None:
        return show(old if new is None else new)
    return show(old) if abs(old - new) < 5e-4 else f"{show(old)} → {show(new)}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", nargs="+", required=True)
    parser.add_argument("--threshold-data", required=True)
    parser.add_argument("--threshold-preds-name", required=True)
    parser.add_argument("--registry", default=str(ROOT / "configs/final/conditions.yaml"))
    parser.add_argument("--runs", default=str(ROOT / "runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse", action="store_true", help="keep reports that already exist")
    args = parser.parse_args(argv)
    registry = yaml.safe_load(open(args.registry, encoding="utf-8"))
    runs = Path(args.runs)
    rows = []
    for cond in args.conditions:
        entry = registry["conditions"][cond]
        for slot in SLOTS:
            old_path = report_path(entry["reports"].get(slot))
            if old_path is None or not (runs / old_path).exists():
                continue
            old = json.load(open(runs / old_path, encoding="utf-8"))
            old_args = old["args"]
            old_tp = rel(old_args["threshold_preds"])
            if rel(old_args["threshold_data"]) != "data/processed/extended/validation.jsonl":
                continue
            new_tp = str(Path(old_tp).with_name(args.threshold_preds_name).as_posix())
            out = args.out / cond / f"{slot}.json"
            if not (args.reuse and out.exists()):
                out.parent.mkdir(parents=True, exist_ok=True)
                cmd = command(old_args, args.threshold_data, new_tp, out)
                done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
                if done.returncode != 0:
                    raise SystemExit(f"{cond}/{slot}: eval.score failed\n{done.stderr[-2000:]}")
            new = json.load(open(out, encoding="utf-8"))
            rows.append((cond, slot, old_path, {r: (cells(old, r), cells(new, r)) for r in ("max_f1", "fpr")}))
            print(f"{cond}/{slot}: done", flush=True)

    lines = [
        "# 검증 세트에 요청과 내용이 어긋난 정상 행을 더했을 때 (리뷰 테스트 3)",
        "",
        f"임계값을 고른 세트: `data/processed/extended/validation.jsonl` → `{args.threshold_data}`. "
        "평가 세트의 점수는 그대로이고, 임계값만 바뀝니다. 셀은 `이전 → 이후` (같으면 한 값), 단위는 %.",
        "",
    ]
    for rule, title in (("max_f1", "검증 최대 F1 규칙"), ("fpr", "검증 FPR 1% 규칙")):
        lines += [f"## {title}", "",
                  "| 조건 | 세트 | 임계값 | 탐지율 | 오탐률 | 쌍 정확도 |", "| --- | --- | --- | --- | --- | --- |"]
        for cond, slot, _, by_rule in rows:
            o, n = by_rule[rule]
            lines.append(f"| {cond} | {registry['sets'][slot]['label']} | {fmt(o['threshold'], n['threshold'], pct=False)} "
                         f"| {fmt(o['det'], n['det'])} | {fmt(o['fpr'], n['fpr'])} | {fmt(o['pair'], n['pair'])} |")
        lines.append("")
    lines += ["## 읽은 보고서", ""] + [f"- {cond}/{slot}: `{old}` → `{args.out.as_posix()}/{cond}/{slot}.json`"
                                     for cond, slot, old, _ in rows]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

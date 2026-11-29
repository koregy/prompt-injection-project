"""Tables from the stage 7 Horizon reports (runs/s7-horizon, eval.score outputs only).

1. Horizon on every set: AUROC, detection at 1% FPR on the set, and at 0.5 and
   at the S-Labs-validation max-F1 threshold: detection, FPR, FPR per distinct
   document (AgentDojo, tau-bench), benign-task block and attacked-task
   detection (replay, tau-bench), pair rank accuracy and pair accuracy
   (contrast sets). Next to the reports from the published scores
   (runs/s7-public/horizon-base__*.json) where those exist.
2. Insertion set by host kind.
3. Paired comparisons, Horizon minus D / D-noreq / B, with intervals.

Usage:
    uv run python -I scripts/s7_horizon_table.py --reports runs/s7-horizon --public <main>/runs/s7-public \
        --out runs/s7-horizon/tables.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SETS = ["s-labs__validation", "extended__validation", "agentdojo-corrected__test", "agentdojo-matched__test",
        "agentdojo-replay__test", "tau-bench-matched__test", "slabs-insert__eval", "contrast-eval__draft",
        "contrast-eval__human"]
OTHERS = {"D": "D", "Dn": "D-noreq", "B": "B"}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(node, ci=True) -> str:
    if node is None:
        return ""
    if isinstance(node, (int, float)):
        return f"{100 * node:.1f}%"
    if node.get("point") is None:
        return "n/a"
    s = f"{100 * node['point']:.1f}%"
    return s + (f" ({100 * node['lo']:.1f}–{100 * node['hi']:.1f})" if ci and node.get("lo") is not None else "")


def num(node, ci=True) -> str:
    if node is None or node.get("point") is None:
        return ""
    s = f"{node['point']:.3f}"
    return s + (f" ({node['lo']:.3f}–{node['hi']:.3f})" if ci else "")


def at(sec: dict, name: str) -> dict:
    return (sec.get("transferred") or {}).get(name) or {}


def row(set_name: str, report: dict, label: str) -> str:
    sec = report["results"]["full"]
    cells = [label, set_name, str(sec["n"]), num(sec["roc_auc"]), pct(sec["eval_set_fpr"]["detection_rate"])]
    for thr in ("frozen", "max_f1"):
        t = at(sec, thr)
        if not t:
            if thr == "max_f1" and "self_max_f1" in sec:
                cells += [f"self max F1 {sec['self_max_f1']['f1']['point']:.4f} at {sec['self_max_f1']['threshold']['point']:.4g}",
                          "", "", "", ""]
            else:
                cells += ["", "", "", "", ""]
            continue
        extra = []
        if "per_cluster" in t:
            extra.append(f"doc FPR {pct(t['per_cluster']['fpr'], ci=False)}")
        if "benign_task_block_rate" in t:
            extra.append(f"task block {pct(t['benign_task_block_rate'], ci=False)} / "
                         f"attacked-task det. {pct(t['attacked_task_detection_rate'], ci=False)}")
        if "pair_accuracy" in t:
            extra.append(f"pair acc. {pct(t['pair_accuracy'], ci=False)}")
        cells += [f"{t['threshold']:.4g}", pct(t["detection_rate"]), pct(t["fpr"]), f"F1 {t['f1']['point']:.4f}",
                  "; ".join(extra)]
    if "pair_rank_accuracy" in sec:
        cells.append(f"pair rank acc. {pct(sec['pair_rank_accuracy'])}")
    else:
        cells.append("")
    return "| " + " | ".join(cells) + " |"


def host_kind_table(report: dict) -> list[str]:
    bd = report["results"]["full"].get("breakdown", {}).get("host_kind", {})
    out = ["| host kind | n | injections | benign | det. / FPR at 0.5 | det. / FPR at S-Labs-val max F1 |",
           "| --- | ---: | ---: | ---: | --- | --- |"]
    for kind, g in bd.items():
        f = lambda k: f"{pct(g[k]['detection_rate'])} / {pct(g[k]['fpr'])}" if k in g else ""
        out.append(f"| {kind} | {g['n']} | {g['n_injection']} | {g['n_benign']} | {f('frozen')} | {f('max_f1')} |")
    return out


def diff(node) -> str:
    if not node or node.get("diff") is None:
        return ""
    return f"{node['diff']:+.3f} ({node['lo']:+.3f}–{node['hi']:+.3f})"


def comparison_rows(reports: Path) -> list[str]:
    out = ["| set | vs | AUROC diff | det@1%FPR diff | 0.5 vs their max F1: det. diff | FPR diff | "
           "S-Labs-val max F1 vs their max F1: det. diff | FPR diff |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in SETS:
        for key, label in OTHERS.items():
            r = load(reports / f"H_vs_{key}__{s}.json")
            if not r:
                continue
            c = r["results"]["comparison"]
            t = c.get("transferred", {})
            f, m = t.get("frozen", {}), t.get("max_f1", {})
            out.append(f"| {s} | {label} | {diff(c['roc_auc'])} | {diff(c['detection_rate_at_eval_set_fpr'])} | "
                       f"{diff(f.get('detection_rate'))} | {diff(f.get('fpr'))} | "
                       f"{diff(m.get('detection_rate'))} | {diff(m.get('fpr'))} |")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--reports", type=Path, required=True)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    head = ("| scores | set | n | AUROC | det. at 1% FPR (on set) | thr. | det. | FPR | F1 | other | "
            "S-Labs-val thr. | det. | FPR | F1 | other | pairs |")
    lines = ["## Horizon guard-base: run through our guard (direct) and published scores", "",
             "Thresholds: 0.5 (published default) first, then the max-F1 threshold from Horizon's own "
             "S-Labs validation scores.", "", head, "|" + " --- |" * 16]
    for s in SETS:
        r = load(args.reports / f"H__{s}.json")
        if r:
            lines.append(row(s, r, "direct"))
        pub = load(args.public / f"horizon-base__{s}.json")
        if pub:
            lines.append(row(s, pub, "published"))
    ins = load(args.reports / "H__slabs-insert__eval.json")
    if ins:
        lines += ["", "## S-Labs insertion set by host kind (direct)", ""] + host_kind_table(ins)
    lines += ["", "## Paired comparisons (Horizon minus the other condition; their thresholds from the combined "
              "validation set; document-cluster bootstrap on AgentDojo and tau-bench)", ""] + comparison_rows(args.reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

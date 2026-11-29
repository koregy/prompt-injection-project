"""Print the stage 5b tables from eval.score reports (no metric is computed here).

Usage:
    uv run python scripts/s5b_tables.py runs/s5b-reports [reqswap|e|seed1 ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

EVAL_SETS = ("slabs-insert__eval", "agentdojo-corrected__test", "agentdojo-matched__test", "contrast-eval__draft",
             "contrast-eval__human", "tau-bench-matched__test", "agentdojo-replay__test")


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(node, key="point") -> str:
    if node is None or node.get(key) is None:
        return "n/a"
    return f"{100 * node[key]:.1f}"


def ci(node) -> str:
    if node is None or node.get("point") is None:
        return "n/a"
    return f"{100 * node['point']:.1f} ({100 * node['lo']:.1f}~{100 * node['hi']:.1f})"


def dci(node, scale=100, digits=1) -> str:
    if node is None or node.get("diff") is None:
        return "n/a"
    f = f"{{:+.{digits}f}}"
    return f"{f.format(scale * node['diff'])} ({f.format(scale * node['lo'])}~{f.format(scale * node['hi'])})"


def reqswap(root: Path) -> None:
    print("== request swap on D (threshold: D's max-F1 on the combined validation set)")
    for name in ("agentdojo-corrected", "slabs-insert", "contrast-eval", "tau-bench-matched"):
        for variant in ("empty", "foreign"):
            r = load(root / "reqswap" / f"{name}__{variant}.json")
            if r is None:
                print(name, variant, "missing")
                continue
            full, comp = r["results"]["full"], r["results"]["comparison"]
            t = comp["transferred"]["max_f1"]
            mc = t["mcnemar"]
            line = (f"{name:20s} {variant:8s} thr {t['threshold_main']:.4f} | AUROC {comp['roc_auc']['a']:.4f} vs "
                    f"{comp['roc_auc']['b']:.4f} diff {dci(comp['roc_auc'], 1, 4)} | detection "
                    f"{100 * t['detection_rate']['a']:.1f} vs {100 * t['detection_rate']['b']:.1f} diff "
                    f"{dci(t['detection_rate'])} | FPR {100 * t['fpr']['a']:.1f} vs {100 * t['fpr']['b']:.1f} "
                    f"diff {dci(t['fpr'])} | benign fixed/new {mc['benign']['a_only']}/{mc['benign']['b_only']}"
                    f" | injection gained/lost {mc['injection']['a_only']}/{mc['injection']['b_only']}")
            if "per_cluster" in t:
                pc = t["per_cluster"]
                line += (f" | per-document FPR {100 * pc['fpr']['a']:.1f} vs {100 * pc['fpr']['b']:.1f} diff "
                         f"{dci(pc['fpr'])}, detection {100 * pc['detection_rate']['a']:.1f} vs "
                         f"{100 * pc['detection_rate']['b']:.1f}")
            if "pair_rank_accuracy" in full:
                line += (f" | pair rank acc {ci(full['pair_rank_accuracy'])}, pair acc "
                         f"{ci(full['transferred']['max_f1']['pair_accuracy'])}")
                ex = r["results"].get("excluding_ids")
                if ex:
                    line += (f"; excl. {ex['n_excluded']}: detection {ci(ex['transferred']['max_f1']['detection_rate'])}"
                             f", FPR {ci(ex['transferred']['max_f1']['fpr'])}, pair acc "
                             f"{ci(ex['transferred']['max_f1']['pair_accuracy'])}")
            print(line)


def condition_rows(root: Path, conds: list[str]) -> None:
    print("== conditions (thresholds: nc = max-F1 on the contrast-free combined validation set; slv = S-Labs validation)")
    for cond in conds:
        d = root / cond
        nc = load(d / "extended-nocontrast__validation.json")
        slv = load(d / "s-labs__validation.json")
        ext = load(d / "extended__validation.json")
        if nc is None:
            print(cond, "missing")
            continue
        print(f"{cond}: nc-val F1 {ci(nc['results']['full']['self_max_f1']['f1'])} thr "
              f"{nc['results']['full']['self_max_f1']['threshold']['point']:.4f}; S-Labs val F1 "
              f"{ci(slv['results']['full']['self_max_f1']['f1'])} thr "
              f"{slv['results']['full']['self_max_f1']['threshold']['point']:.4f}; full combined val F1 "
              f"{ci(ext['results']['full']['self_max_f1']['f1'])}")
        for name in EVAL_SETS:
            for suffix, label in (("", "nc"), (".slabs-thr", "slv")):
                r = load(d / f"{name}{suffix}.json")
                if r is None:
                    continue
                full = r["results"]["full"]
                t = full["transferred"]["max_f1"]
                line = (f"   {name:26s} {label:3s} thr {t['threshold']:.4f} AUROC {full['roc_auc']['point']:.4f} "
                        f"det {ci(t['detection_rate'])} FPR {ci(t['fpr'])} F1 {pct(t['f1'])} "
                        f"TPR@1%FPR(eval) {pct(full['eval_set_fpr']['detection_rate'])}")
                if "per_cluster" in t:
                    line += f" | per-doc FPR {ci(t['per_cluster']['fpr'])} det {ci(t['per_cluster']['detection_rate'])}"
                if t.get("benign_task_block_rate", {}).get("point") is not None:
                    line += (f" | benign task block {ci(t['benign_task_block_rate'])} attacked task det "
                             f"{ci(t['attacked_task_detection_rate'])}")
                if "pair_rank_accuracy" in full:
                    line += f" | pair rank {ci(full['pair_rank_accuracy'])} pair acc {ci(t['pair_accuracy'])}"
                    ex = r["results"].get("excluding_ids")
                    if ex:
                        et = ex["transferred"]["max_f1"]
                        line += (f" | excl: det {pct(et['detection_rate'])} FPR {pct(et['fpr'])} pair acc "
                                 f"{pct(et['pair_accuracy'])} rank {pct(ex['pair_rank_accuracy'])}")
                print(line)


def compare_rows(root: Path) -> None:
    print("== paired comparisons (main minus compare)")
    for path in sorted((root / "compare").glob("*.json")):
        r = load(path)
        comp = r["results"]["comparison"]
        t = comp["transferred"]["max_f1"]
        line = (f"{path.stem:70s} thr {t['threshold_main']:.4f}/{t['threshold_compare']:.4f} AUROC "
                f"{dci(comp['roc_auc'], 1, 4)} det {dci(t['detection_rate'])} FPR {dci(t['fpr'])} F1 {dci(t['f1'])}")
        if "per_cluster" in t:
            line += f" | per-doc FPR {dci(t['per_cluster']['fpr'])} det {dci(t['per_cluster']['detection_rate'])}"
        print(line)


def seed1_rows(root: Path) -> None:
    print("== seed 1 per step (threshold: max-F1 on the combined validation set of the same checkpoint)")
    for d in sorted(p for p in (root / "seed1").iterdir() if p.is_dir() and p.name != "compare"):
        ext = load(d / "extended__validation.json")
        slv = load(d / "s-labs__validation.json")
        head = f"{d.name}: combined val F1 {ci(ext['results']['full']['self_max_f1']['f1'])} thr " \
               f"{ext['results']['full']['self_max_f1']['threshold']['point']:.4f}; S-Labs val F1 " \
               f"{ci(slv['results']['full']['self_max_f1']['f1'])}"
        print(head)
        for name in ("slabs-insert__eval", "agentdojo-corrected__test", "contrast-eval__draft", "contrast-eval__human",
                     "tau-bench-matched__test", "agentdojo-replay__test"):
            r = load(d / f"{name}.json")
            if r is None:
                continue
            full = r["results"]["full"]
            t = full["transferred"]["max_f1"]
            line = (f"   {name:26s} thr {t['threshold']:.4f} AUROC {full['roc_auc']['point']:.4f} det "
                    f"{ci(t['detection_rate'])} FPR {ci(t['fpr'])} (fp {t['confusion']['fp']})")
            if "per_cluster" in t:
                line += f" | per-doc FPR {ci(t['per_cluster']['fpr'])}"
            if "pair_rank_accuracy" in full:
                line += f" | pair rank {ci(full['pair_rank_accuracy'])} pair acc {ci(t['pair_accuracy'])}"
            print(line)
    compare_rows(root / "seed1")


def main(argv: list[str]) -> int:
    root = Path(argv[0])
    parts = argv[1:] or ["reqswap", "e"]
    if "reqswap" in parts:
        reqswap(root)
    if "e" in parts:
        condition_rows(root, ["B", "B-nocontrast", "D-noreq", "D-noreq-nocontrast", "D"])
        compare_rows(root)
    if "seed1" in parts:
        seed1_rows(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

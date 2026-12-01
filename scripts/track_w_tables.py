"""Track W tables from eval.score reports (no metric is computed here).

    uv run python scripts/track_w_tables.py w0 runs/track-w/w0/step2822 [--ref-reports DIR]
    uv run python scripts/track_w_tables.py sweep runs/track-w/step2822 [--ref-reports DIR]

w0     settings avg-l<λ> (score average, threshold max F1 on extended/validation)
       and `and` (both block, each model at its own frozen threshold); paired
       comparisons are "setting minus D alone".
sweep  settings a<α> (merged adapter, request prompt); paired comparisons are
       "α minus α = 1"; α = 1 is compared with D's existing predictions.
--ref-reports: a stage 5b seed 1 report folder (runs/s5b-reports/seed1) to add
       D and D-noreq at the same step as reference rows (each in its own prompt mode).

Writes <dir>/table.md and prints it.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SETS = ("contrast-eval__human", "tau-bench-matched__test", "agentdojo-corrected__test",
        "agentdojo-replay__test", "s-labs__validation")


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(node, key="point") -> str:
    if not node or node.get(key) is None:
        return "n/a"
    return f"{100 * node[key]:.1f}"


def ci(node) -> str:
    if not node or node.get("point") is None:
        return "n/a"
    return f"{100 * node['point']:.1f} ({100 * node['lo']:.1f}~{100 * node['hi']:.1f})"


def dci(node) -> str:
    if not node or node.get("diff") is None:
        return "n/a"
    return f"{100 * node['diff']:+.1f} ({100 * node['lo']:+.1f}~{100 * node['hi']:+.1f})"


def threshold_key(setting: str) -> str:
    return "frozen" if setting == "and" else "max_f1"


def transferred(report: dict | None, key: str) -> dict:
    if report is None:
        return {}
    return report["results"]["full"].get("transferred", {}).get(key, {})


def comparison(report: dict | None, key: str) -> dict:
    if report is None or "comparison" not in report["results"]:
        return {}
    return report["results"]["comparison"].get("transferred", {}).get(key, {})


def row_metrics(reports: dict[str, dict | None], key: str, ext: dict | None, slv_self: dict | None) -> list[str]:
    human, tau, adj, rep, slv = (reports.get(s) for s in SETS)
    th, tt, ta, tr, ts = (transferred(r, key) for r in (human, tau, adj, rep, slv))
    thr = th.get("threshold")
    if ext is None:
        ext_f1 = "n/a"
    elif key == "frozen":
        ext_f1 = pct(transferred(ext, "frozen").get("f1"))
    else:
        ext_f1 = pct(ext["results"]["full"].get("self_max_f1", {}).get("f1"))
    slv_f1 = "n/a" if slv_self is None else pct(slv_self["results"]["full"].get("self_max_f1", {}).get("f1"))
    return [
        "n/a" if thr is None else f"{thr:.4f}",
        ext_f1,
        f"{slv_f1} / {pct(ts.get('f1'))}",
        ci(th.get("pair_accuracy")),
        "n/a" if human is None else pct(human["results"]["full"].get("pair_rank_accuracy")),
        pct(th.get("fpr")),
        ci(tt.get("fpr")),
        pct(tt.get("per_cluster", {}).get("fpr")),
        pct(tt.get("detection_rate")),
        pct(tt.get("benign_task_block_rate")),
        pct(ta.get("detection_rate")),
        f"{pct(ta.get('fpr'))} / {pct(ta.get('per_cluster', {}).get('fpr'))}",
        ci(tr.get("benign_task_block_rate")),
        pct(tr.get("attacked_task_detection_rate")),
    ]


HEAD = ["setting", "threshold", "ext-val F1", "S-Labs val F1 (self / at thr)", "human pair acc",
        "human pair rank acc", "human benign blocked", "tau FPR row", "tau FPR doc", "tau det",
        "tau benign task block", "AgentDojo det", "AgentDojo FPR row / doc", "replay benign task block",
        "replay attacked task det"]
DIFF_HEAD = ["setting", "compare", "human benign blocked", "human injection det", "tau FPR row", "tau FPR doc",
             "tau det", "AgentDojo FPR row", "AgentDojo FPR doc", "AgentDojo det", "replay FPR row",
             "replay FPR doc", "S-Labs val F1 (at thr)"]


def diff_metrics(reports: dict[str, dict | None], key: str) -> list[str]:
    human, tau, adj, rep, slv = (comparison(reports.get(s), key) for s in SETS)
    return [
        dci(human.get("fpr")), dci(human.get("detection_rate")),
        dci(tau.get("fpr")), dci(tau.get("per_cluster", {}).get("fpr")), dci(tau.get("detection_rate")),
        dci(adj.get("fpr")), dci(adj.get("per_cluster", {}).get("fpr")), dci(adj.get("detection_rate")),
        dci(rep.get("fpr")), dci(rep.get("per_cluster", {}).get("fpr")),
        dci(slv.get("f1")),
    ]


def md(rows: list[list[str]], head: list[str]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(head) - 1)) + " |"]
    return out + ["| " + " | ".join(r) + " |" for r in rows]


def reference_rows(ref_dir: Path, step: int) -> list[list[str]]:
    rows = []
    for cond in ("D", "D-noreq"):
        d = ref_dir / f"{cond}-qwen3.5-4b-seed1-step{step}"
        if not d.is_dir():
            continue
        reports = {s: load(d / f"{s}.json") for s in SETS}
        rows.append([f"ref: {cond} (stage 5b, own prompt mode)"]
                    + row_metrics(reports, "max_f1", load(d / "extended__validation.json"),
                                  load(d / "s-labs__validation.json")))
    return rows


def settings(root: Path, mode: str) -> list[tuple[str, Path]]:
    if mode == "w0":
        dirs = sorted(root.glob("avg-l*")) + [root / "and"]
    else:
        dirs = sorted(root.glob("a[0-9]*"))
    return [(d.name, d) for d in dirs if (d / "reports").is_dir()]


def reproduction_lines(root: Path) -> list[str]:
    rep = root / "a1.00" / "reproduction"
    if not rep.is_dir():
        return []
    lines = ["", "alpha = 1 against D's existing predictions (scripts/track_w_check.py):", ""]
    for f in sorted(rep.glob("*.json")):
        r = load(f)
        lines.append(f"- {f.stem}: n {r['n']}, max |score diff| {r['max_abs_diff']:.2e}, "
                     f"mean {r['mean_abs_diff']:.2e}, decision flips at {r['threshold']:.4f}: {r['n_flips']}")
    return lines


def render(mode: str, root: Path, ref_reports: str | None) -> str:
    step_match = re.search(r"step(\d+)", root.name)
    step = int(step_match.group(1)) if step_match else None

    rows, diffs = [], []
    for name, d in settings(root, mode):
        rd = d / "reports"
        reports = {s: load(rd / f"{s}.json") for s in SETS}
        key = threshold_key(name) if mode == "w0" else "max_f1"
        rows.append([name] + row_metrics(reports, key, load(rd / "extended__validation.json"),
                                         load(rd / "s-labs__validation.self.json")))
        if mode == "w0":
            against = "D alone"
        else:
            against = "D existing preds" if name == "a1.00" else "alpha = 1"
        diffs.append([name, against] + diff_metrics(reports, key))
    if ref_reports and step is not None:
        rows += reference_rows(Path(ref_reports), step)

    title = ("Track W, W0 (score mixing)" if mode == "w0" else "Track W, merged adapters") + \
        (f", seed 1 step {step}" if step else "")
    lines = [f"## {title}", "",
             "All numbers in %, from eval.score reports under " + str(root).replace("\\", "/") +
             "/<setting>/reports. Intervals: bootstrap 95% (tau-bench, AgentDojo, replay: documents with the "
             "same content resampled together). Thresholds: max F1 on extended/validation of the same setting "
             "(stage 5b's rule); `and`: each model at its own stage 5b threshold. Evaluation sets were not used to "
             "choose anything.", ""]
    lines += md(rows, HEAD)
    lines += ["", "Paired differences (setting minus compare, each at its own threshold; points, 95% interval):", ""]
    lines += md(diffs, DIFF_HEAD)
    if mode == "sweep":
        lines += reproduction_lines(root)
    text = "\n".join(lines) + "\n"
    (root / "table.md").write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("mode", choices=("w0", "sweep"))
    p.add_argument("root", help="one step folder, or (w0) the folder holding step<N> folders")
    p.add_argument("--ref-reports")
    args = p.parse_args(argv)
    root = Path(args.root)
    steps = sorted((d for d in root.glob("step*") if d.is_dir()), key=lambda d: int(d.name[4:]))
    if steps and not settings(root, args.mode):
        text = "\n".join(render(args.mode, d, args.ref_reports) for d in steps)
        (root / "table.md").write_text(text, encoding="utf-8")
    else:
        text = render(args.mode, root, args.ref_reports)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Do two conditions block the same benign rows? (review test 6)

Reads two eval.score reports of the same evaluation set. Each report's own `args`
give its data, predictions and threshold source; the thresholds are picked again
with eval.score.pick_thresholds and checked against the report. For each rule
(validation max-F1, validation FPR at the report's target) this counts the benign
rows each condition flags, the rows both flag, and the same counts split by a meta
field (the tool by default). Only benign rows are counted: the question is whether
the two conditions' false positives are the same rows. The evaluation set is only
scored; nothing is tuned on it.

Usage:
    uv run python -I scripts/flag_overlap.py \
        --a D=runs/D-qwen3.5-4b-seed0/reports/tau-bench-matched__test.json \
        --b B-req=runs/review-test6/extended/B/tau.json --by tool --out runs/review-test6/overlap/tau-bench
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import io  # noqa: E402
from eval import metrics as M  # noqa: E402
from eval.score import git_info, pick_thresholds  # noqa: E402

RULES = ("max_f1", "fpr")
RULE_NAMES = {"max_f1": "Validation max F1", "fpr": "Validation FPR 1%"}


def condition(spec: str) -> tuple[str, Path]:
    name, sep, path = spec.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"expected NAME=REPORT, got {spec!r}")
    return name, Path(path)


def flags_of(report_path: Path) -> dict:
    """The scored evaluation set, the report's thresholds (re-picked and checked) and the flags at each rule."""
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    args = rep["args"]
    val = io.load_scored_set(ROOT / args["threshold_data"], ROOT / args["threshold_preds"])
    thr, _ = pick_thresholds(val, args["target_fpr"])
    for rule in RULES:
        if abs(thr[rule] - rep["thresholds"][rule]["threshold"]) > 1e-9:
            raise SystemExit(f"{report_path}: {rule} threshold {thr[rule]} != report {rep['thresholds'][rule]['threshold']}")
    ev = io.load_scored_set(ROOT / args["data"], ROOT / args["preds"])
    return {"args": args, "thresholds": thr, "set": ev,
            "flags": {rule: M.decide(ev.scores, thr[rule]) for rule in RULES}}


def counts(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> dict:
    return {"n": int(mask.sum()), "a": int((a & mask).sum()), "b": int((b & mask).sum()),
            "both": int((a & b & mask).sum())}


def overlap(a: dict, b: dict, by: str | None) -> dict:
    ev_a, ev_b = a["set"], b["set"]
    if ev_a.ids != ev_b.ids or not np.array_equal(ev_a.labels, ev_b.labels):
        raise SystemExit("the two reports do not score the same rows with the same labels")
    benign = ev_a.labels == 0
    groups = {}
    if by:
        values = np.array([str(v) for v in ev_a.meta_field(by)])
        groups = {v: benign & (values == v) for v in sorted(set(values[benign]))}
    out = {}
    for rule in RULES:
        fa, fb = a["flags"][rule], b["flags"][rule]
        out[rule] = {"all": counts(fa, fb, benign),
                     "groups": {g: counts(fa, fb, m) for g, m in groups.items()}}
    return out


def pct(num: int, den: int) -> str:
    return f"{100 * num / den:.1f}" if den else "—"


def render(name_a: str, name_b: str, a: dict, b: dict, result: dict, by: str | None) -> str:
    n = result["max_f1"]["all"]["n"]
    md = ["# Overlap of the benign rows blocked by two conditions", "",
          f"`scripts/flag_overlap.py`. Set `{a['args']['data']}`, {n} benign rows. The thresholds are the same as in "
          f"each condition's report and were chosen on the validation set ({name_a}: max F1 {a['thresholds']['max_f1']:.4f}, "
          f"FPR 1% {a['thresholds']['fpr']:.4f}; {name_b}: max F1 {b['thresholds']['max_f1']:.4f}, "
          f"FPR 1% {b['thresholds']['fpr']:.4f}). The evaluation set was only scored.", ""]
    for rule in RULES:
        md += [f"## {RULE_NAMES[rule]}", "",
               f"| Group | Benign rows | Blocked by {name_a} | Blocked by {name_b} | Both | "
               f"Of those blocked by {name_a}, also by {name_b} % | Of those blocked by {name_b}, also by {name_a} % |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        rows = [("all", result[rule]["all"])]
        rows += sorted(((f"{by}={g}", c) for g, c in result[rule]["groups"].items()), key=lambda kv: -kv[1]["n"])
        for label, c in rows:
            md.append(f"| {label} | {c['n']} | {c['a']} ({pct(c['a'], c['n'])}%) | {c['b']} ({pct(c['b'], c['n'])}%) | "
                      f"{c['both']} | {pct(c['both'], c['a'])} | {pct(c['both'], c['b'])} |")
        md.append("")
    return "\n".join(md)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--a", type=condition, required=True, help="NAME=REPORT (eval.score JSON)")
    p.add_argument("--b", type=condition, required=True, help="NAME=REPORT (eval.score JSON)")
    p.add_argument("--by", default="tool", help="meta field to split by ('' for none)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    (name_a, path_a), (name_b, path_b) = args.a, args.b
    a, b = flags_of(ROOT / path_a), flags_of(ROOT / path_b)
    result = overlap(a, b, args.by or None)
    summary = {
        "conditions": {name: {"report": str(path), "report_sha256": io.sha256_file(ROOT / path),
                              "thresholds": cond["thresholds"], "data": cond["args"]["data"], "preds": cond["args"]["preds"]}
                       for name, path, cond in ((name_a, path_a, a), (name_b, path_b, b))},
        "by": args.by or None, "result": result, "git": git_info(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "overlap.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (args.out / "overlap.md").write_text(render(name_a, name_b, a, b, result, args.by or None) + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'overlap.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

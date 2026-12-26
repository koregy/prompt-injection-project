"""Side-by-side view of the final tables under the two threshold rules.

Reads the long-format CSVs that scripts/final_tables.py writes twice (default
rule, i.e. the validation max-F1 threshold, in --a; `--rule fpr`, the validation
FPR-1% threshold, in --b) and writes one markdown file whose cells show both
points as `max-F1 → FPR 1%` (one value when they agree). No report is read and
no metric is computed here.

Usage:
    uv run python -I scripts/dual_rule_tables.py [--a runs/final] [--b runs/final-fpr]
        [--out runs/final-dual/tables.md]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ("t2_drop", "t3_tasks", "t4a_contrast", "t4b_reqswap", "t5_controls", "t6_baselines",
          "t8_attack", "t8_host_kind", "t8_tau_tool", "t8_a_length")


def read(path: Path) -> tuple[list[str], list[tuple[str, str]], dict]:
    rows, cols, cells = [], [], {}
    with open(path, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["row"] not in rows:
                rows.append(r["row"])
            if (r["column"], r["column_label"]) not in cols:
                cols.append((r["column"], r["column_label"]))
            cells[(r["row"], r["column"])] = r
    return rows, cols, cells


def short(cell: dict | None) -> str:
    if cell is None:
        return ""
    if cell["status"] != "ok" or cell["point"] in ("", None):
        return cell["display"]
    p = float(cell["point"])
    kind = cell["kind"]
    if kind == "pct":
        return f"{100 * p:.1f}"
    if kind == "thr":
        return f"{p:.4f}"
    if kind == "num":
        return f"{p:.3f}"
    return cell["display"]


def dual(a: dict | None, b: dict | None) -> str:
    sa, sb = short(a), short(b)
    return sa if sa == sb else f"{sa} → **{sb}**"


def table_md(key: str, dir_a: Path, dir_b: Path, title: str) -> str:
    rows, cols, ca = read(dir_a / f"{key}.csv")
    _, _, cb = read(dir_b / f"{key}.csv")
    labels = {r: ca[(r, c)]["row_label"] for r in rows for c, _ in cols if (r, c) in ca}
    out = [f"## {title}", "", "| Condition | " + " | ".join(l for _, l in cols) + " |",
           "| --- | " + " | ".join("---:" for _ in cols) + " |"]
    for r in rows:
        out.append(f"| {labels.get(r, r)} | " + " | ".join(dual(ca.get((r, c)), cb.get((r, c))) for c, _ in cols) + " |")
    return "\n".join(out) + "\n"


def titles(dir_a: Path) -> dict:
    """Table titles from the markdown that final_tables.py wrote (the '## ' lines, in order)."""
    md = (dir_a / "tables.md").read_text(encoding="utf-8").splitlines()
    heads = [l[3:] for l in md if l.startswith("## ")]
    keys = ["t1_challenge", "t2_drop", "t3_tasks", "t4a_contrast", "t4b_reqswap", "t5_controls", "t6_baselines",
            "t7_cost", "t8_attack", "t8_host_kind", "t8_tau_tool", "t8_a_length"]
    return dict(zip(keys, heads))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--a", type=Path, default=ROOT / "runs/final")
    p.add_argument("--b", type=Path, default=ROOT / "runs/final-fpr")
    p.add_argument("--out", type=Path, default=ROOT / "runs/final-dual/tables.md")
    a = p.parse_args(argv)
    names = titles(a.a)
    md = ["# Final comparison tables under the two threshold rules", "",
          "Each cell is the point estimate `validation max-F1 threshold → validation FPR 1% threshold`. When the two "
          "values agree, only one is written. Detection rate, FPR and pair accuracy are in %, thresholds as they are. "
          "Intervals and sources are in each rule's `tables.md` and `provenance.json`. Fixed thresholds (such as 0.5 "
          "for the public detectors) and values on a set's own threshold do not change with the rule.", ""]
    for key in TABLES:
        if (a.a / f"{key}.csv").exists() and (a.b / f"{key}.csv").exists():
            md.append(table_md(key, a.a, a.b, names.get(key, key)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Markdown tables from the stage 7 breakdown reports (runs/s7-breakdown).

Reads only eval.score reports, the driver's manifest.json and conditions.json,
and (for the reproduction check) the earlier reports in the main repository's
runs/. Computes no metric of its own.

Usage (worktree root):
    uv run python -I scripts/s7_breakdown_tables.py [--out runs/s7-breakdown] [--main-root PATH]
        [--only repro,overall,cells,compare] [--set KEY] [--field NAME] [--write tables.md]

Cell notation: "97.3 (95.1-98.6)" is the point and 95% interval from the
cell's own view; a bare value marked "~" comes from eval.score's breakdown
(no interval) because the cell has fewer than MIN_N rows of that class; "-"
means the cell has no row of that class. "n" is the number of rows of the
class the table is about (injections for detection, benign rows for FPR).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SET_LABELS = {
    "slabs-insert__eval": "S-Labs insertion set",
    "agentdojo-corrected__test": "AgentDojo (corrected labels)",
    "tau-bench-matched__test": "tau-bench (TB-Matched)",
}
# Columns in this order; keys with "__slv" are the S-Labs-validation threshold of C / Ja.
COLUMN_ORDER = ["A", "A-window", "D-basic", "B", "B-nocontrast", "D-noreq", "D-noreq-nocontrast", "D", "D-empty",
                "C", "C__slv", "Ja", "Ja__slv"]

# metric name -> (view kind, path inside a section, class the table counts)
METRICS = {
    "det": ("det", "transferred.max_f1.detection_rate", 1),
    "tpr1": ("det", "eval_set_fpr.detection_rate", 1),
    "fpr": ("fpr", "transferred.max_f1.fpr", 0),
    "cfpr": ("fpr", "transferred.max_f1.per_cluster.fpr", 0),
}


def default_main_root() -> Path:
    parts = ROOT.parts
    return Path(*parts[: parts.index(".claude")]) if ".claude" in parts else ROOT


# --------------------------------------------------------------------------
# Reading reports
# --------------------------------------------------------------------------

def load(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def dig(node, dotted: str):
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def ci(section: dict | None, dotted: str) -> tuple | None:
    """(point, lo, hi) of an interval node, or None."""
    node = dig(section, dotted) if section else None
    if isinstance(node, dict) and "point" in node:
        return node["point"], node["lo"], node["hi"]
    return None


def _norm(path: str) -> str:
    return str(Path(path).resolve()).lower()


def view_sections(report: dict, views: list[dict]) -> dict:
    """{(field, value, kind): section} for every excluding_ids* section, matched by its ids file."""
    by_file = {_norm(v["exclude_ids"]): (v["field"], v["value"], v["kind"]) for v in views}
    out = {}
    for name, section in report["results"].items():
        if name.startswith("excluding_ids"):
            key = by_file.get(_norm(section["ids_file"]))
            if key is None:
                raise ValueError(f"section {name}: ids file {section['ids_file']} is not in the manifest")
            out[key] = section
    return out


def cell_counts(report: dict, field: str) -> dict:
    """{value: breakdown entry} from the full section (all cells, including small ones)."""
    return dig(report, f"results.full.breakdown.{field}") or {}


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------

def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def fmt_ci(t: tuple | None) -> str:
    if t is None:
        return ""
    p, lo, hi = t
    if p is None:
        return "n/a"
    if lo is None or hi is None:
        return pct(p)
    return f"{pct(p)} ({pct(lo)}-{pct(hi)})"


def fmt_diff(node: dict | None) -> str:
    """Paired difference in points with interval; '*' when the interval excludes 0."""
    if not node or node.get("diff") is None:
        return ""
    d, lo, hi = node["diff"], node.get("lo"), node.get("hi")
    if lo is None or hi is None:
        return f"{100 * d:+.1f}"
    star = "*" if lo > 0 or hi < 0 else ""
    return f"{100 * d:+.1f} ({100 * lo:+.1f}, {100 * hi:+.1f}){star}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def cell_value(metric: str, report: dict, views: dict, field: str, value: str, min_n: int) -> str:
    """One table entry for a condition and a cell."""
    kind, path, label = METRICS[metric]
    counts = cell_counts(report, field).get(value)
    if counts is None:
        return "-"
    n = counts["n_injection"] if label == 1 else counts["n_benign"]
    if n == 0:
        return "-"
    section = views.get((field, value, kind))
    if section is None and n == (report["results"]["full"]["n_injection" if label == 1 else "n_benign"]):
        section = report["results"]["full"]  # the cell is the whole class
    if section is not None:
        return fmt_ci(ci(section, path))
    if metric in ("det", "fpr"):
        point = dig(counts, "max_f1." + ("detection_rate" if metric == "det" else "fpr"))
        return f"~{pct(point)}" if n < min_n else pct(point)
    return "~" if n < min_n else ""


# --------------------------------------------------------------------------
# Sections of the output
# --------------------------------------------------------------------------

class Ctx:
    def __init__(self, out: Path, main_root: Path):
        self.out = out
        self.main = main_root
        self.manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.conds = json.loads((out / "conditions.json").read_text(encoding="utf-8"))
        self.pairs = self.conds.pop("_pairs")
        self.min_n = self.manifest["min_n"]
        self._cache: dict = {}

    def columns(self) -> list[str]:
        cols = []
        for c in COLUMN_ORDER:
            base = c.split("__")[0]
            if base in self.conds and (c == base or any(s == "__slv" for s, _, _ in self.conds[base]["thresholds"])):
                cols.append(c)
        return cols

    def label(self, col: str) -> str:
        base, _, sfx = col.partition("__")
        return self.conds[base]["label"] + (" (S-Labs thr)" if sfx == "slv" else "")

    def single(self, col: str, set_key: str) -> dict | None:
        key = (col, set_key)
        if key not in self._cache:
            self._cache[key] = load(self.out / "single" / f"{col}__{set_key}.json")
        return self._cache[key]

    def views(self, col: str, set_key: str) -> dict:
        r = self.single(col, set_key)
        return view_sections(r, self.manifest["sets"][set_key]["views"]) if r else {}

    def reference(self, col: str, set_key: str) -> Path | None:
        """The earlier report whose overall numbers this one must reproduce."""
        base, _, sfx = col.partition("__")
        runs = self.main / "runs"
        if base in ("A", "A-window", "D-basic", "B", "D-noreq", "D"):
            return runs / self.conds[base]["run"] / "reports" / f"{set_key}.json"
        if base in ("C", "Ja"):
            return runs / "stage6-reports" / f"{base}__{set_key}{'__slv' if sfx else ''}.json"
        if base in ("B-nocontrast", "D-noreq-nocontrast"):
            return runs / "s5b-reports" / base / f"{set_key}.slabs-thr.json"
        if base == "D-empty":
            return runs / "s5b-reports" / "reqswap" / f"{set_key.split('__')[0]}__empty.json"
        return None


REPRO_FIELDS = [
    ("threshold", "thresholds.max_f1.threshold"),
    ("AUROC", "results.full.roc_auc.point"),
    ("TPR@1%FPR (eval set)", "results.full.eval_set_fpr.detection_rate.point"),
    ("det", "results.full.transferred.max_f1.detection_rate.point"),
    ("FPR", "results.full.transferred.max_f1.fpr.point"),
    ("F1", "results.full.transferred.max_f1.f1.point"),
    ("FPR per document", "results.full.transferred.max_f1.per_cluster.fpr.point"),
]
REPRO_INTERVALS = ["results.full.roc_auc", "results.full.transferred.max_f1.fpr",
                   "results.full.transferred.max_f1.detection_rate"]


def compare_reports(ours: dict, ref: dict) -> tuple[float, int, list[str]]:
    """(largest absolute difference, number of values compared, notes)."""
    worst, n, notes = 0.0, 0, []
    for name, path in REPRO_FIELDS:
        a, b = dig(ours, path), dig(ref, path)
        if a is None or b is None:
            if b is not None:
                notes.append(f"{name} missing here")
            continue
        worst, n = max(worst, abs(a - b)), n + 1
    same_cluster = dig(ours, "args.cluster_by") == dig(ref, "args.cluster_by")
    if same_cluster:
        for path in REPRO_INTERVALS:
            for end in ("lo", "hi"):
                a, b = dig(ours, f"{path}.{end}"), dig(ref, f"{path}.{end}")
                if a is not None and b is not None:
                    worst, n = max(worst, abs(a - b)), n + 1
    else:
        notes.append(f"cluster_by {dig(ref, 'args.cluster_by')} in reference: points only")
    return worst, n, notes


def section_repro(ctx: Ctx) -> str:
    rows = []
    for set_key in ctx.manifest["sets"]:
        for col in ctx.columns():
            ours = ctx.single(col, set_key)
            ref_path = ctx.reference(col, set_key)
            ref = load(ref_path) if ref_path else None
            if ours is None:
                rows.append([SET_LABELS[set_key], ctx.label(col), "missing", "", "", ""])
                continue
            if ref is None:
                rows.append([SET_LABELS[set_key], ctx.label(col), "no reference", "", "", str(ref_path)])
                continue
            worst, n, notes = compare_reports(ours, ref)
            thr = dig(ours, "thresholds.max_f1.threshold")
            rows.append([SET_LABELS[set_key], ctx.label(col), f"{thr:.4f}", str(n),
                         "yes" if worst < 1e-9 else f"NO (max diff {worst:.2g})",
                         "; ".join([str(ref_path.relative_to(ctx.main))] + notes)])
    return "## Reproduction of the earlier overall numbers\n\n" + md_table(
        ["set", "condition", "threshold", "values compared", "identical", "reference"], rows)


def section_overall(ctx: Ctx) -> str:
    parts = ["## Overall (full set)"]
    for set_key in ctx.manifest["sets"]:
        rows = []
        for col in ctx.columns():
            r = ctx.single(col, set_key)
            if r is None:
                continue
            full = r["results"]["full"]
            rows.append([ctx.label(col), f"{dig(r, 'thresholds.max_f1.threshold'):.4f}",
                         f"{ci(full, 'roc_auc')[0]:.3f}", fmt_ci(ci(full, "eval_set_fpr.detection_rate")),
                         fmt_ci(ci(full, "transferred.max_f1.detection_rate")),
                         fmt_ci(ci(full, "transferred.max_f1.fpr")),
                         fmt_ci(ci(full, "transferred.max_f1.per_cluster.fpr"))])
        parts.append(f"### {SET_LABELS[set_key]}\n\n" + md_table(
            ["condition", "threshold", "AUROC", "TPR@1%FPR (eval set)", "detection (transferred)",
             "FPR (transferred)", "FPR per document"], rows))
    return "\n\n".join(parts)


def cells_table(ctx: Ctx, set_key: str, field: str, metric: str, cols: list[str] | None = None) -> str | None:
    cols = [c for c in (cols or ctx.columns()) if ctx.single(c, set_key)]
    if not cols:
        return None
    label = METRICS[metric][2]
    first = ctx.single(cols[0], set_key)
    counts = cell_counts(first, field)
    values = [v for v, c in counts.items() if (c["n_injection"] if label else c["n_benign"]) > 0]
    if not values or (metric == "cfpr" and not ctx.manifest["sets"][set_key]["cluster"]):
        return None
    view_maps = {c: ctx.views(c, set_key) for c in cols}
    rows = []
    for v in values:
        n = counts[v]["n_injection"] if label else counts[v]["n_benign"]
        rows.append([v, str(n)] + [cell_value(metric, ctx.single(c, set_key), view_maps[c], field, v, ctx.min_n)
                                   for c in cols])
    return md_table([field, "n"] + [ctx.label(c) for c in cols], rows)


METRIC_TITLES = {"det": "detection rate, transferred threshold (%)",
                 "tpr1": "detection rate at 1% FPR on the set's benign rows (%)",
                 "fpr": "FPR, transferred threshold (%)",
                 "cfpr": "FPR per document, transferred threshold (%)"}


def section_cells(ctx: Ctx, set_filter=None, field_filter=None, metrics=("det", "tpr1", "fpr", "cfpr")) -> str:
    parts = ["## Breakdown by cell"]
    for set_key, s in ctx.manifest["sets"].items():
        if set_filter and set_key != set_filter:
            continue
        parts.append(f"### {SET_LABELS[set_key]}")
        for field in s["fields"]:
            if field_filter and field != field_filter:
                continue
            for metric in metrics:
                t = cells_table(ctx, set_key, field, metric)
                if t:
                    parts.append(f"#### {field}: {METRIC_TITLES[metric]}\n\n{t}")
    return "\n\n".join(parts)


def section_compare(ctx: Ctx, set_filter=None, field_filter=None) -> str:
    parts = ["## Paired differences by cell (main minus compare, points; * = interval excludes 0)"]
    for set_key, s in ctx.manifest["sets"].items():
        if set_filter and set_key != set_filter:
            continue
        parts.append(f"### {SET_LABELS[set_key]}")
        for a, b in ctx.pairs:
            pdir = ctx.out / "compare" / f"{a}_vs_{b}" / set_key
            full = load(pdir / "full.json")
            if full is None:
                continue
            comp = full["results"]["comparison"]
            head = (f"#### {ctx.label(a)} − {ctx.label(b)}\n\nfull set: AUROC {fmt_diff(comp.get('roc_auc'))}, "
                    f"detection {fmt_diff(dig(comp, 'transferred.max_f1.detection_rate'))}, "
                    f"FPR {fmt_diff(dig(comp, 'transferred.max_f1.fpr'))}")
            if s["cluster"]:
                head += f", FPR per document {fmt_diff(dig(comp, 'transferred.max_f1.per_cluster.fpr'))}"
            rows = []
            for v in s["views"]:
                if "subset_data" not in v or (field_filter and v["field"] != field_filter):
                    continue
                r = load(pdir / f"{v['index']:03d}.{v['kind']}.json")
                if r is None:
                    continue
                c = r["results"]["comparison"]
                if v["kind"] == "det":
                    row = [v["field"], v["value"], "detection", str(v["n_cell"]),
                           fmt_diff(dig(c, "transferred.max_f1.detection_rate")), ""]
                else:
                    row = [v["field"], v["value"], "FPR", str(v["n_cell"]), fmt_diff(dig(c, "transferred.max_f1.fpr")),
                           fmt_diff(dig(c, "transferred.max_f1.per_cluster.fpr")) if s["cluster"] else ""]
                rows.append(row)
            parts.append(head + "\n\n" + md_table(["field", "cell", "metric", "n", "difference", "per document"], rows))
    return "\n\n".join(parts)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=ROOT / "runs/s7-breakdown")
    p.add_argument("--main-root", type=Path, default=default_main_root())
    p.add_argument("--only", default="repro,overall,cells,compare")
    p.add_argument("--set", dest="set_key")
    p.add_argument("--field")
    p.add_argument("--metrics", default="det,tpr1,fpr,cfpr")
    p.add_argument("--write", type=Path, help="also write the output to this file")
    args = p.parse_args(argv)
    ctx = Ctx(args.out.resolve(), args.main_root.resolve())
    only = args.only.split(",")
    parts = []
    if "repro" in only:
        parts.append(section_repro(ctx))
    if "overall" in only:
        parts.append(section_overall(ctx))
    if "cells" in only:
        parts.append(section_cells(ctx, args.set_key, args.field, tuple(args.metrics.split(","))))
    if "compare" in only:
        parts.append(section_compare(ctx, args.set_key, args.field))
    text = "\n\n".join(parts) + "\n"
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

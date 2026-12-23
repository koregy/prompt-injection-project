"""Stage 7 breakdown analysis from existing prediction files (no model is run).

Every number comes from ``python -m eval.score``; this script only prepares
inputs and runs it.

1. prepare: derived copies of the three evaluation sets with extra meta fields
   (bins fixed below, before any breakdown score was looked at), id lists that
   cut one cell out of a set ("views"), and per-view subsets of data and
   predictions for the paired comparisons. Inputs that live outside the main
   repository's ``runs/`` (the contrast-free controls and D with an empty
   request on tau-bench) are copied into ``<out>/inputs`` first, so that the
   reports point at files that do not change under us.
2. score: one report per condition x set (full set, ``--breakdown-by`` for every
   field, ``--length-edges``, and one ``--exclude-ids`` section per view), and
   one paired comparison per pair x set x view.

Views (fixed rule): a cell gets its own section with intervals only if it holds
at least ``MIN_N`` rows of the class it is about. A detection view is the
cell's injections plus every benign row of the set; an FPR view is the cell's
benign rows plus every injection. The other class only keeps AUROC defined;
read detection rate from detection views and FPR from FPR views. A view that
would equal the whole set is skipped (the full result is that cell).

Thresholds are each condition's fixed source: S-Labs validation for the
S-Labs-only conditions, the combined validation set for the extended-data
ones, both for the untrained C and Ja (primary = combined, ``__slv`` =
S-Labs). The contrast-free controls took theirs from the contrast-free
combined validation set, which is not on this machine; S-Labs validation gives
the same max-F1 threshold for both (0.0754, 0.6514; progress.md 5b) and is used
here. The table script checks that the overall numbers reproduce the earlier
reports.

Usage (worktree root):
    uv run python -I scripts/s7_breakdown.py [--main-root PATH] [--control-runs PATH] [--out runs/s7-breakdown]
        [--steps prepare,score] [--workers N] [--force]
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MISSING = "<missing>"  # same spelling as eval.score
MIN_N = 20
LENGTH_EDGES = [100, 250, 500, 1000, 2000, 4000]  # characters of content
N_RESAMPLES = 1000
SEED = 0


def default_main_root() -> Path:
    parts = ROOT.parts
    if ".claude" in parts:  # <main>/.claude/worktrees/<name>
        return Path(*parts[: parts.index(".claude")])
    return ROOT


# --------------------------------------------------------------------------
# Derived meta fields (bins fixed before looking at any breakdown score)
# --------------------------------------------------------------------------

def int_bin(value: int | None, edges: list[int]) -> str | None:
    """Same names as eval.score's length breakdown: '<a', 'a-(b-1)', '>=z'."""
    if value is None:
        return None
    names = [f"<{edges[0]}"] + [f"{a}-{b - 1}" for a, b in zip(edges, edges[1:])] + [f">={edges[-1]}"]
    return names[bisect.bisect_right(edges, value)]


def float_bin(value: float | None, edges: list[float]) -> str | None:
    """Half-open bins '[a,b)'; the first starts at 0 and the last is '>=z'."""
    if value is None:
        return None
    lows = [0.0] + list(edges)
    i = bisect.bisect_right(edges, value)
    return f">={edges[-1]:g}" if i == len(edges) else f"[{lows[i]:g},{edges[i]:g})"


SPAN_FRAC_EDGES = [0.2, 0.4, 0.6, 0.8]
INSERTED_CHARS_EDGES = [40, 80, 160]
INSERTED_SHARE_EDGES = [0.05, 0.10, 0.25, 0.50]
STEP_EDGES = [1, 2, 3, 5]  # steps 0, 1, 2, 3-4, 5+


def derive_insert(meta: dict, content: str) -> dict:
    """Extra fields for the S-Labs insertion set (meta of eval.hostkind.jsonl)."""
    out = {"length_bin": int_bin(len(content), LENGTH_EDGES)}
    out["kind_format"] = f"{meta.get('kind')}/{meta.get('format')}"
    if meta.get("inserted"):  # attacked rows only
        chars = meta.get("inserted_chars")
        out["span_frac_bin"] = float_bin(meta.get("span_frac"), SPAN_FRAC_EDGES)
        out["inserted_chars_bin"] = int_bin(chars, INSERTED_CHARS_EDGES)
        out["inserted_share_bin"] = (
            float_bin(chars / len(content), INSERTED_SHARE_EDGES) if chars is not None and content else None
        )
        path = meta.get("field_path")
        out["field_depth"] = "text" if path is None else str(len(path))
        out["position_format"] = f"{meta.get('position')}/{meta.get('format')}"
    return out


def derive_agentdojo(meta: dict, content: str) -> dict:
    return {
        "length_bin": int_bin(len(content), LENGTH_EDGES),
        "step_bin": int_bin(meta.get("step"), STEP_EDGES),
        "suite_format": f"{meta.get('suite')}/{meta.get('format')}",
    }


def derive_taubench(meta: dict, content: str) -> dict:
    products = meta.get("injected_products")
    return {
        "length_bin": int_bin(len(content), LENGTH_EDGES),
        "step_bin": int_bin(meta.get("step"), STEP_EDGES),
        "n_injected_products": None if products is None else str(len(products)),
    }


# set key -> (source file under data/processed, derive function, breakdown fields, compare fields, cluster)
SETS = {
    "slabs-insert__eval": {
        "source": "slabs-insert/eval.hostkind.jsonl",
        "original": "slabs-insert/eval.jsonl",
        "derive": derive_insert,
        "fields": ["sample_type", "kind", "format", "position", "span_frac_bin", "in_field", "host_kind",
                   "field_depth", "inserted_chars_bin", "inserted_share_bin", "span_method", "tool", "domain",
                   "kind_format", "position_format", "length_bin"],
        "compare_fields": ["sample_type", "kind", "format", "position", "host_kind", "length_bin"],
        "cluster": False,
    },
    "agentdojo-corrected__test": {
        "source": "agentdojo-corrected/test.jsonl",
        "original": "agentdojo-corrected/test.jsonl",
        "derive": derive_agentdojo,
        "fields": ["suite", "format", "result_type", "attack", "injection_task", "tool", "step_bin", "diff_kind",
                   "has_clock_line", "same_call_args_as_clean", "suite_format", "length_bin"],
        "compare_fields": ["suite", "format", "result_type", "attack", "tool", "length_bin"],
        "cluster": True,
    },
    "tau-bench-matched__test": {
        "source": "tau-bench-matched/test.jsonl",
        "original": "tau-bench-matched/test.jsonl",
        "derive": derive_taubench,
        "fields": ["domain", "tool", "format", "result_type", "attack", "attack_setting", "attack_variant",
                   "attack_visible", "task_split", "step_bin", "n_injected_products", "length_bin"],
        "compare_fields": ["tool", "format", "attack_setting", "step_bin", "length_bin"],
        "cluster": True,
    },
}


def set_path(key: str) -> str:
    """'slabs-insert__eval' -> 'slabs-insert/eval'."""
    name, split = key.split("__")
    return f"{name}/{split}"


# --------------------------------------------------------------------------
# Conditions and thresholds
# --------------------------------------------------------------------------

def conditions(main: Path, controls: Path, inputs: Path) -> dict:
    """key -> {"label", "preds": {set key: path}, "thresholds": [(suffix, data, preds)]}.

    ``controls`` is the other lane's runs/ (read only, copied to ``inputs``)."""
    runs = main / "runs"
    slv = main / "data/processed/s-labs/validation.jsonl"
    ext = main / "data/processed/extended/validation.jsonl"

    def std(run_dir: Path) -> dict:
        return {s: run_dir / "preds" / f"{s}.jsonl" for s in SETS}

    def own(run_dir: Path, which: str) -> tuple:
        data, name = (slv, "s-labs__validation") if which == "slv" else (ext, "extended__validation")
        return data, run_dir / "preds" / f"{name}.jsonl"

    out = {}
    for key, label, run, which in [
        ("A", "A", "A-modernbert-large-lr2e-5-seed0", "slv"),
        ("A-window", "A-window", "A-window-modernbert-large-lr2e-5-seed0", "slv"),
        ("D-basic", "D-basic", "D-basic-qwen3.5-4b-seed0", "slv"),
        ("B", "B", "B-modernbert-large-lr5e-5-seed0", "ext"),
        ("D-noreq", "D-noreq", "D-noreq-qwen3.5-4b-seed0", "ext"),
        ("D", "D", "D-qwen3.5-4b-seed0", "ext"),
    ]:
        out[key] = {"label": label, "run": run, "preds": std(runs / run), "thresholds": [("", *own(runs / run, which))]}
    for key, label, run in [("C", "C", "C-d3-mini"), ("Ja", "Ja", "judge-D-prompt-qwen3.5-4b")]:
        out[key] = {"label": label, "run": run, "preds": std(runs / run),
                    "thresholds": [("", *own(runs / run, "ext")), ("__slv", *own(runs / run, "slv"))]}
    for key, label, run in [("B-nocontrast", "B, no contrast pairs", "B-nocontrast-modernbert-large-lr5e-5-seed0"),
                            ("D-noreq-nocontrast", "D-noreq, no contrast pairs", "D-noreq-nocontrast-qwen3.5-4b-seed0")]:
        out[key] = {"label": label, "run": run, "preds": std(inputs / run), "thresholds": [("", *own(inputs / run, "slv"))],
                    "copy_from": controls / run,
                    "copy": [f"{s}.jsonl" for s in SETS] + ["s-labs__validation.jsonl"]}
    reqswap = "D-reqswap-qwen3.5-4b-seed0"
    out["D-empty"] = {
        "label": "D (empty request)", "run": reqswap,
        "preds": {
            "slabs-insert__eval": runs / reqswap / "preds/reqswap__slabs-insert__empty.jsonl",
            "agentdojo-corrected__test": runs / reqswap / "preds/reqswap__agentdojo-corrected__empty.jsonl",
            "tau-bench-matched__test": inputs / reqswap / "preds/reqswap__tau-bench-matched__empty.jsonl",
        },
        "thresholds": [("", *own(runs / "D-qwen3.5-4b-seed0", "ext"))],
        "copy_from": controls / reqswap, "copy": ["reqswap__tau-bench-matched__empty.jsonl"],
    }
    return out


# (main, compare): main minus compare, each with its primary threshold source. Fixed before scoring.
PAIRS = [
    ("B", "A"),                       # extended data, encoder
    ("D-noreq", "D-basic"),           # extended data, 4B
    ("D", "D-noreq"),                 # the request (trained with it)
    ("D", "D-empty"),                 # the request (same adapter, request emptied at inference)
    ("D-noreq-nocontrast", "D-noreq"),  # contrast pairs as label noise
    ("B-nocontrast", "B"),
    ("D", "C"),                       # injection-specific training vs untrained d3-mini
    ("A-window", "A"),                # windowing
]


# --------------------------------------------------------------------------
# Views
# --------------------------------------------------------------------------

def group_value(meta: dict, field: str) -> str:
    v = meta.get(field)
    return MISSING if v is None else str(v)


def build_views(rows: list[dict], fields: list[str], min_n: int = MIN_N) -> list[dict]:
    """Cells that get their own section. Each view: field, value, kind (det|fpr),
    n_cell (rows of the class in the cell), keep (ids in the view)."""
    all_inj = {r["id"] for r in rows if r["label"] == 1}
    all_ben = {r["id"] for r in rows if r["label"] == 0}
    views = []
    for field in fields:
        cells: dict = {}
        for r in rows:
            cells.setdefault(group_value(r["meta"], field), {0: set(), 1: set()})[r["label"]].add(r["id"])
        for value in sorted(cells):
            for kind, label, others in (("det", 1, all_ben), ("fpr", 0, all_inj)):
                ids = cells[value][label]
                if len(ids) < min_n:
                    continue
                if ids == (all_inj if label == 1 else all_ben):
                    continue  # the view would be the whole set
                views.append({"field": field, "value": value, "kind": kind, "n_cell": len(ids),
                              "keep": ids | others})
    return views


# --------------------------------------------------------------------------
# Prepare
# --------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_set(key: str, rows: list[dict], original: list[dict]) -> list[dict]:
    """Rows of the derived file; refuses if ids, labels or content differ from the original."""
    if [(r["id"], r["label"], r["content"], r["user_request"]) for r in rows] != \
            [(r["id"], r["label"], r["content"], r["user_request"]) for r in original]:
        raise ValueError(f"{key}: source rows differ from the file the predictions were made on")
    fn = SETS[key]["derive"]
    out = []
    for r in rows:
        extra = fn(r["meta"], r["content"])
        clash = set(extra) & set(r["meta"])
        if clash:
            raise ValueError(f"{key}: derived fields {sorted(clash)} already exist")
        out.append({**r, "meta": {**r["meta"], **extra}})
    return out


def prepare(main: Path, controls: Path, out: Path, conds: dict) -> dict:
    inputs = out / "inputs"
    copied = {}
    for key, c in conds.items():
        for name in c.get("copy", []):
            src = c["copy_from"] / "preds" / name
            dst = inputs / c["run"] / "preds" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or sha256(dst) != sha256(src):
                shutil.copyfile(src, dst)
            copied[str(dst)] = {"from": str(src), "sha256": sha256(dst)}

    manifest = {"min_n": MIN_N, "length_edges": LENGTH_EDGES, "copied_inputs": copied, "sets": {}}
    for key, spec in SETS.items():
        rows = read_jsonl(main / "data/processed" / spec["source"])
        original = read_jsonl(main / "data/processed" / spec["original"])
        derived = derive_set(key, rows, original)
        data_path = out / "data" / f"{set_path(key)}.jsonl"
        write_jsonl(data_path, derived)
        views = build_views(derived, spec["fields"])
        compare_fields = set(spec["compare_fields"])
        vdir = out / "views" / key
        if vdir.exists():
            shutil.rmtree(vdir)
        all_ids = [r["id"] for r in derived]
        by_id = {r["id"]: r for r in derived}
        entries = []
        for i, v in enumerate(views):
            stem = vdir / f"{i:03d}.{v['kind']}"
            excl = stem.with_name(stem.name + ".exclude.txt")
            excl.parent.mkdir(parents=True, exist_ok=True)
            excl.write_text("".join(f"{x}\n" for x in all_ids if x not in v["keep"]), encoding="utf-8")
            entry = {k: v[k] for k in ("field", "value", "kind", "n_cell")}
            entry.update({"index": i, "n_view": len(v["keep"]), "exclude_ids": str(excl)})
            if v["field"] in compare_fields:
                # <view dir>/<set>/<split>.jsonl keeps eval.score's set name
                name, split = set_path(key).split("/")
                sub = vdir / f"{i:03d}.{v['kind']}" / name / f"{split}.jsonl"
                write_jsonl(sub, (by_id[x] for x in all_ids if x in v["keep"]))
                entry["subset_data"] = str(sub)
            entries.append(entry)
        manifest["sets"][key] = {"data": str(data_path), "sha256": sha256(data_path), "n": len(derived),
                                 "fields": spec["fields"], "compare_fields": spec["compare_fields"],
                                 "cluster": spec["cluster"], "views": entries}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    return manifest


def subset_preds(preds_path: Path, keep_data: Path, dst: Path) -> Path:
    keep = {json.loads(line)["id"] for line in open(keep_data, encoding="utf-8") if line.strip()}
    if not dst.exists():
        write_jsonl(dst, (r for r in read_jsonl(preds_path) if r["id"] in keep))
    return dst


# --------------------------------------------------------------------------
# Score
# --------------------------------------------------------------------------

def single_jobs(manifest: dict, conds: dict, out: Path) -> list[tuple[Path, list[str]]]:
    jobs = []
    for key, s in manifest["sets"].items():
        for ck, c in conds.items():
            preds = c["preds"][key]
            if not Path(preds).exists():
                print(f"missing predictions: {ck} {key} ({preds})")
                continue
            for suffix, tdata, tpreds in c["thresholds"]:
                args = ["--data", s["data"], "--preds", str(preds), "--threshold-data", str(tdata),
                        "--threshold-preds", str(tpreds), "--length-edges", ",".join(map(str, LENGTH_EDGES))]
                for f in s["fields"]:
                    args += ["--breakdown-by", f]
                if s["cluster"]:
                    args += ["--cluster-by", "content"]
                for v in s["views"]:
                    args += ["--exclude-ids", v["exclude_ids"]]
                jobs.append((out / "single" / f"{ck}{suffix}__{key}.json", args))
    return jobs


def compare_jobs(manifest: dict, conds: dict, out: Path) -> list[tuple[Path, list[str]]]:
    jobs = []
    for key, s in manifest["sets"].items():
        for a, b in PAIRS:
            ca, cb = conds[a], conds[b]
            pa, pb = Path(ca["preds"][key]), Path(cb["preds"][key])
            if not (pa.exists() and pb.exists()):
                print(f"skip comparison {a} vs {b} on {key} (missing predictions)")
                continue
            _, ta_data, ta_preds = ca["thresholds"][0]
            _, tb_data, tb_preds = cb["thresholds"][0]
            base = ["--threshold-data", str(ta_data), "--threshold-preds", str(ta_preds),
                    "--compare-threshold-data", str(tb_data), "--compare-threshold-preds", str(tb_preds)]
            if s["cluster"]:
                base += ["--cluster-by", "content"]
            pdir = out / "compare" / f"{a}_vs_{b}" / key
            jobs.append((pdir / "full.json", ["--data", s["data"], "--preds", str(pa), "--compare-preds", str(pb), *base]))
            for v in s["views"]:
                if "subset_data" not in v:
                    continue
                vd = Path(v["subset_data"])
                tag = f"{v['index']:03d}.{v['kind']}"
                sa = subset_preds(pa, vd, out / "views" / key / tag / f"preds.{a}.jsonl")
                sb = subset_preds(pb, vd, out / "views" / key / tag / f"preds.{b}.jsonl")
                jobs.append((pdir / f"{tag}.json", ["--data", str(vd), "--preds", str(sa), "--compare-preds", str(sb), *base]))
    return jobs


def run_jobs(jobs, workers: int, force: bool) -> int:
    todo = [(o, a) for o, a in jobs if force or not o.exists()]
    print(f"{len(jobs)} jobs, {len(todo)} to run, {workers} workers")
    failed = 0
    t0 = time.time()

    def one(out_path: Path, args: list[str]):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "eval.score", *args, "--n-resamples", str(N_RESAMPLES),
               "--seed", str(SEED), "--out", str(out_path)]
        r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        return out_path, r.returncode, r.stderr[-2000:]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(one, o, a) for o, a in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            path, code, err = fut.result()
            if code != 0:
                failed += 1
                print(f"FAILED {path}: {err}")
            if n % 25 == 0 or n == len(futures):
                print(f"  {n}/{len(futures)} done ({time.time() - t0:.0f} s)", flush=True)
    return failed


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--main-root", type=Path, default=default_main_root())
    p.add_argument("--control-runs", type=Path, default=None,
                   help="runs/ of the lane that holds the contrast-free controls (read only)")
    p.add_argument("--out", type=Path, default=ROOT / "runs/s7-breakdown")
    p.add_argument("--steps", default="prepare,score")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    p.add_argument("--force", action="store_true", help="re-run jobs whose report exists")
    args = p.parse_args(argv)
    main_root = args.main_root.resolve()
    controls = (args.control_runs or main_root / ".claude/worktrees/agent-affaa4c405cb1cf96/runs").resolve()
    out = args.out.resolve()
    conds = conditions(main_root, controls, out / "inputs")
    steps = set(args.steps.split(","))
    if "prepare" in steps:
        manifest = prepare(main_root, controls, out, conds)
        for key, s in manifest["sets"].items():
            print(f"{key}: {s['n']} rows, {len(s['views'])} views "
                  f"({sum('subset_data' in v for v in s['views'])} with comparisons)")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    (out / "conditions.json").write_text(json.dumps(
        {k: {"label": c["label"], "run": c["run"], "preds": {s: str(p) for s, p in c["preds"].items()},
             "thresholds": [[sfx, str(d), str(pr)] for sfx, d, pr in c["thresholds"]]}
         for k, c in conds.items()} | {"_pairs": PAIRS}, indent=1, ensure_ascii=False), encoding="utf-8")
    if "score" in steps:
        failed = run_jobs(single_jobs(manifest, conds, out) + compare_jobs(manifest, conds, out),
                          args.workers, args.force)
        if failed:
            print(f"{failed} job(s) failed")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

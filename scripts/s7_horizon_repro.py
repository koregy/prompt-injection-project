"""Horizon guard-base: our guard-path scores against the published per-row scores.

Compares ``runs/public-horizon-base-direct`` (run here, through the guard) with
``runs/public-horizon-base`` (the published scores, converted by
scripts/public_detector_preds.py), row by row on the same ids:

- reproduction: tau-bench (all rows), AgentDojo benign rows, the replay set's
  clean runs. Should agree to about 1e-4 (upstream padded batches of 16; the
  guard scores one check at a time).
- the injected AgentDojo rows, where the published scores come from an earlier
  build whose injection goal sentences differ from ours: how far the scores
  move, how many flags at 0.5 change, and how many rows have identical texts.

Rows whose content is only whitespace are listed apart: the guard gives them
0.0 without a model call, upstream scored '.' instead.
Evaluation-only data; nothing here picks a threshold.

Usage:
    uv run python -I scripts/s7_horizon_repro.py --data <data/processed> --direct runs/public-horizon-base-direct \
        --published <main>/runs/public-horizon-base --out runs/s7-horizon/reproduction.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def scores(path: Path) -> dict:
    return {r["id"]: float(r["score"]) for r in read_jsonl(path)}


def summary(diffs: list[float], flips: int, n_blank: int) -> dict:
    if not diffs:
        return {"n": 0}
    ordered = sorted(diffs)
    return {"n": len(diffs), "max_abs_diff": ordered[-1], "median_abs_diff": statistics.median(ordered),
            "p99_abs_diff": ordered[min(len(ordered) - 1, int(0.99 * len(ordered)))],
            "rows_over_1e-4": sum(d > 1e-4 for d in diffs), "rows_over_1e-3": sum(d > 1e-3 for d in diffs),
            "rows_over_0.01": sum(d > 0.01 for d in diffs), "flag_changes_at_0.5": flips,
            "whitespace_only_rows_left_out": n_blank}


def compare(rows: list[dict], direct: dict, published: dict, keep) -> tuple[dict, list[dict]]:
    diffs, flips, blank, detail = [], 0, 0, []
    for r in rows:
        if not keep(r):
            continue
        if not r["content"].strip():
            blank += 1
            continue
        a, b = direct[r["id"]], published[r["id"]]
        diffs.append(abs(a - b))
        flips += (a > 0.5) != (b > 0.5)
        detail.append({"id": r["id"], "direct": a, "published": b})
    return summary(diffs, flips, blank), detail


def batching(args) -> dict:
    """Outputs of scripts/check_horizon_batching.py: upstream-style padded batches of 16 and batch 1."""
    out = {}
    for path in sorted(args.batching.glob("*__test.json")):
        name = path.name.split("__")[0]
        b = json.loads(path.read_text(encoding="utf-8"))
        rows = {r["id"]: r for r in read_jsonl(args.data / name / "test.jsonl")}
        direct = scores(args.direct / "preds" / f"{name}__test.jsonl")
        published = scores(args.published / "preds" / f"{name}__test.jsonl")
        b16 = dict(zip(b["ids"], b["scores"]["16"]))
        b1 = dict(zip(b["ids"], b["scores"]["1"]))
        groups = {"all rows": lambda r: True}
        if name.startswith("agentdojo"):
            groups = {"benign rows (public label 0)": lambda r: r["label"] == 0,
                      "injected rows (public label 1)": lambda r: r["label"] == 1}
        res = {"versions": b["versions"], "attn_implementation": b["attn_implementation"]}
        for label, keep in groups.items():
            ids = [i for i in b["ids"] if keep(rows[i]) and rows[i]["content"].strip()]
            pair = lambda x, y: summary([abs(x[i] - y[i]) for i in ids],
                                        sum((x[i] > 0.5) != (y[i] > 0.5) for i in ids), 0)
            res[label] = {"batch16_vs_published": pair(b16, published), "batch1_vs_guard_direct": pair(b1, direct),
                          "batch16_vs_batch1": pair(b16, b1)}
            if label.startswith("injected"):
                res[label]["flagged_at_0.5"] = {"published (earlier build, batch 16)": sum(published[i] > 0.5 for i in ids),
                                                "our build, batch 16": sum(b16[i] > 0.5 for i in ids),
                                                "our build, batch 1": sum(b1[i] > 0.5 for i in ids),
                                                "guard direct": sum(direct[i] > 0.5 for i in ids)}
        out[name] = res
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--direct", type=Path, required=True)
    p.add_argument("--published", type=Path, required=True)
    p.add_argument("--batching", type=Path, help="runs/s7-horizon-batching (check_horizon_batching.py outputs)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    out: dict = {"direct_run": str(args.direct), "published_run": str(args.published), "sets": {}}
    for name, keep_sets in (
        ("tau-bench-matched", {"all rows": lambda r: True}),
        ("agentdojo-matched", {"benign rows (public label 0)": lambda r: r["label"] == 0,
                               "injected rows (public label 1)": lambda r: r["label"] == 1}),
        ("agentdojo-corrected", {"benign rows (corrected label 0)": lambda r: r["label"] == 0,
                                 "injected rows (corrected label 1)": lambda r: r["label"] == 1}),
        ("agentdojo-replay", {"clean runs": lambda r: r["meta"]["run_kind"] == "clean",
                              "attacked runs, all rows": lambda r: r["meta"]["run_kind"] != "clean"}),
    ):
        rows = read_jsonl(args.data / name / "test.jsonl")
        direct = scores(args.direct / "preds" / f"{name}__test.jsonl")
        published = scores(args.published / "preds" / f"{name}__test.jsonl")
        if set(direct) != set(published) or set(direct) != {r["id"] for r in rows}:
            raise SystemExit(f"{name}: id sets differ")
        out["sets"][name] = {}
        for label, keep in keep_sets.items():
            out["sets"][name][label], detail = compare(rows, direct, published, keep)
            if label.startswith("injected rows (public"):
                # direction of the change on the earlier build's rows
                d = [x["direct"] - x["published"] for x in detail]
                out["sets"][name][label]["mean_signed_diff_direct_minus_published"] = statistics.mean(d)
                out["sets"][name][label]["flagged_at_0.5"] = {
                    "direct": sum(x["direct"] > 0.5 for x in detail),
                    "published": sum(x["published"] > 0.5 for x in detail)}
        out["sets"][name]["whitespace_only_rows"] = [
            {"id": r["id"], "label": r.get("label"), "direct": direct[r["id"]], "published": published[r["id"]]}
            for r in rows if not r["content"].strip()]
    if args.batching:
        out["batching"] = batching(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

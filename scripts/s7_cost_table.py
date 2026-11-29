"""Latency table of the stage 7 session (runs/s7-cost/pass1, pass2) next to earlier measurements.

Per condition and length: median and p90 latency at batch 1 in each pass, the
spread between the passes (|pass1 - pass2| / mean of the two), peak memory,
generated tokens (reason judge), best checks per second over the measured
batch sizes, and the earlier provisional median where one exists
(runs/cost-benchmark = stage 1b, runs/stage6-cost = stage 6). Reads
benchmark_cost.py outputs only. Also states the GPU load recorded during each
measurement, so a row measured on a busy machine can be seen.

Usage:
    uv run python -I scripts/s7_cost_table.py --cost runs/s7-cost --earlier <main>/runs --out runs/s7-cost/table.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ORDER = ["A", "A-window", "B", "Horizon", "D-basic", "D-noreq", "D", "Q-head", "Q-head-prompt", "Ja", "C", "Jb"]
EARLIER = {  # condition: [(label, file under --earlier)]
    "A": [("1b", "cost-benchmark/A.json")],
    "A-window": [("1b", "cost-benchmark/A-window.json")],
    "Q-head": [("1b", "cost-benchmark/Q-head.json")],
    "Q-head-prompt": [("1b", "cost-benchmark/Q-head-prompt.json")],
    "D-basic": [("1b", "cost-benchmark/D-basic.json"), ("6", "stage6-cost/D-basic.json")],
    "Ja": [("6", "stage6-cost/judge-verdict.json")],
    "C": [("6", "stage6-cost/C.json")],
    "Jb": [("6", "stage6-cost/judge-reason.json")],
}
SPREAD_LIMIT = 0.05


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def by_length(report: dict) -> dict:
    return {e["content_tokens_target"]: e for e in report.get("batch1", [])}


def best_throughput(report: dict) -> dict:
    best = {}
    for e in report.get("throughput", []):
        if e.get("oom"):
            continue
        n = e["content_tokens"]
        if n not in best or e["checks_per_second"] > best[n]["checks_per_second"]:
            best[n] = e
    return best


def spread(a: float, b: float) -> float:
    return abs(a - b) / ((a + b) / 2)


def build(cost: Path, earlier: Path) -> tuple[str, dict]:
    lines, summary = [], {"conditions": {}, "spread_limit": SPREAD_LIMIT}
    lengths = [50, 200, 1000, 4000]
    head = ("| condition | tokens | windows | pass 1 median / p90 (ms) | pass 2 median / p90 (ms) | spread of medians "
            "| peak memory (GB) | generated tokens (median) | earlier median (ms) |")
    lines += [head, "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    tput_lines = ["| condition | content tokens | pass 1 checks/s (batch) | pass 2 checks/s (batch) | spread |",
                  "| --- | ---: | ---: | ---: | ---: |"]
    load_lines = ["| condition | pass | measured GPU util. median (%) | other GPU util. median (%) "
                  "| foreign memory on measured GPU, max (MB) |", "| --- | --- | ---: | --- | ---: |"]
    for name in ORDER:
        reports = [load(cost / f"pass{k}" / f"{name}.json") for k in (1, 2)]
        if not any(reports):
            continue
        p = [by_length(r) if r else {} for r in reports]
        info = {"lengths": {}, "throughput": {}}
        old = [(label, load(earlier / f)) for label, f in EARLIER.get(name, [])]
        for n in lengths:
            e1, e2 = p[0].get(n), p[1].get(n)
            if not e1 and not e2:
                continue
            ref = e1 or e2
            cell = lambda e: "n/a" if not e else f"{e['latency_ms_median']:,.1f} / {e.get('latency_ms_p90', float('nan')):,.1f}"
            sp = spread(e1["latency_ms_median"], e2["latency_ms_median"]) if e1 and e2 else None
            gen = ref.get("generated_tokens_median")
            mem = max(e["peak_memory_gb"] for e in (e1, e2) if e)
            olds = []
            for label, r in old:
                if r and n in by_length(r):
                    olds.append(f"{by_length(r)[n]['latency_ms_median']:,.0f} ({label})")
            flag = "" if sp is None or sp <= SPREAD_LIMIT else " **over 5%**"
            lines.append(f"| {name} | {n:,} | {ref['n_windows']} | {cell(e1)} | {cell(e2)} | "
                         f"{'n/a' if sp is None else f'{sp:.1%}'}{flag} | {mem:.2f} | {'' if gen is None else gen} | "
                         f"{', '.join(olds)} |")
            info["lengths"][n] = {"pass1": e1 and {k: e1.get(k) for k in ("latency_ms_median", "latency_ms_p90")},
                                  "pass2": e2 and {k: e2.get(k) for k in ("latency_ms_median", "latency_ms_p90")},
                                  "spread_of_medians": sp, "n_windows": ref["n_windows"], "peak_memory_gb": mem,
                                  "generated_tokens_median": gen,
                                  "earlier_medians": {label: by_length(r)[n]["latency_ms_median"]
                                                      for label, r in old if r and n in by_length(r)}}
        t = [best_throughput(r) if r else {} for r in reports]
        for n in sorted(set(t[0]) | set(t[1])):
            a, b = t[0].get(n), t[1].get(n)
            sp = spread(a["checks_per_second"], b["checks_per_second"]) if a and b else None
            c = lambda e: "n/a" if not e else f"{e['checks_per_second']:,.2f} ({e['batch_size']})"
            tput_lines.append(f"| {name} | {n:,} | {c(a)} | {c(b)} | {'n/a' if sp is None else f'{sp:.1%}'} |")
            info["throughput"][n] = {"pass1": a, "pass2": b, "spread": sp}
        for k, r in enumerate(reports, start=1):
            if r:
                ld = r.get("load_during_measurement", {})
                load_lines.append(f"| {name} | {k} | {ld.get('measured_gpu_utilization_pct_median')} | "
                                  f"{ld.get('other_gpus_utilization_pct_median')} | "
                                  f"{ld.get('measured_gpu_foreign_memory_mb_max')} |")
        info["parameters"] = (reports[0] or reports[1]).get("parameters")
        summary["conditions"][name] = info
    spreads = [v["spread_of_medians"] for c in summary["conditions"].values() for v in c["lengths"].values()
               if v["spread_of_medians"] is not None]
    summary["max_spread_of_medians"] = max(spreads) if spreads else None
    summary["n_rows_over_limit"] = sum(s > SPREAD_LIMIT for s in spreads)
    text = ("## Latency at batch 1 (content tokens 50 / 200 / 1,000 / 4,000)\n\n" + "\n".join(lines)
            + "\n\n## Best throughput over batch sizes\n\n" + "\n".join(tput_lines)
            + "\n\n## GPU load during each measurement\n\n" + "\n".join(load_lines) + "\n")
    return text, summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cost", type=Path, required=True)
    p.add_argument("--earlier", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    text, summary = build(args.cost, args.earlier)
    args.out.write_text(text, encoding="utf-8")
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(text)
    print("max spread of medians:", summary["max_spread_of_medians"], "rows over 5%:", summary["n_rows_over_limit"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

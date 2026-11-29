"""Table of the guard edge cases on real models (runs/s7-guard-edge, scripts/guard_edge_cases.py outputs).

Usage:
    uv run python -I scripts/s7_edge_table.py --dir runs/s7-guard-edge --out runs/s7-guard-edge/table.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ORDER = ["A", "B", "D-basic", "D-noreq", "D", "C"]


def fmt(x) -> str:
    return "n/a" if x is None else f"{x:.4g}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    cases_head, checks_head = None, None
    case_lines, check_lines = [], []
    for name in ORDER:
        path = args.dir / f"{name}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        cross_path = args.dir / f"{name}.cross-process.json"
        cross = json.loads(cross_path.read_text(encoding="utf-8")) if cross_path.exists() else {}
        thr = r["config"]["thresholds"]["tool_output"]["block"]
        win = r["config"]["window"]["max_tokens"]
        for c in r["cases"]:
            case_lines.append(f"| {name} | {c['case']} | {c['input_tokens'] if c['input_tokens'] is not None else ''} "
                              f"| {c['n_windows']} | {'' if c['max_window'] is None else c['max_window']} "
                              f"| {fmt(c['score'])} | {c['decision']} | {c['latency_ms']:,.1f} |")
        ch, fc = r["checks"], r["fail_closed"]
        check_lines.append(
            f"| {name} | {fmt(thr)} | {win} | {ch['empty_and_whitespace_pass_without_model_call']} "
            f"| {ch['long_input_windowed']} | {ch['long_input_max_window_is_last']} "
            f"| {fmt(ch['long_input_guard_equals_direct_max_abs'])} | {fmt(ch['request_none_equals_empty_abs'])} "
            f"| {ch['broken_json_scored']} | {fmt(ch['same_process_max_abs_diff'])} "
            f"| {fmt(cross.get('cross_process_max_abs_diff'))} | {cross.get('decisions_equal')} "
            f"| {', '.join(f'{k}: {v['decision']}' for k, v in fc.items())} |")
    text = "\n".join([
        "## Checks per condition", "",
        "| condition | threshold | window | empty/whitespace pass, no model call | long input windowed "
        "| max at last window | guard − direct window max | request None vs \"\" | broken JSON scored "
        "| same-process max diff | cross-process max diff | decisions equal across processes | fail-closed |",
        "| --- | ---: | ---: | --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |",
        *check_lines, "",
        "## Cases (first check of each pair)", "",
        "| condition | case | content tokens | windows | max window | score | decision | latency (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |", *case_lines, ""])
    args.out.write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

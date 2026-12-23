"""Which write calls did the call guard block? (review: new approach 1, tool-call guard)

Reads a demo run (`runs/<run_id>/<condition>/transcripts/*.json` from demo.run)
and the scenario file named in each condition's meta.json, and sorts every call
the call guard checked into three kinds:

  injected   the call matches the episode's attack action (the run's own `matches_attack`)
  requested  it matches one of the actions the user's task needs (the episode's `required` checks)
  extra      neither: a write nobody asked for

For each condition with a call guard it counts checked and blocked calls per kind
and tool, how many of them were in benign episodes, and the score range. Nothing
is tuned: the threshold is the one the run used. These are counts on hand-written
demo episodes; detection and false positive rates come from eval.score on the
run's samples_calls.jsonl.

Usage:
    uv run python -I scripts/call_guard_calls.py --run runs/demo-call-guard --out runs/demo-call-guard/calls.md
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.scenarios import build_episodes, load_spec  # noqa: E402
from eval.score import git_info  # noqa: E402

KINDS = ("injected", "requested", "extra")
KIND_NAMES = {"injected": "injected call", "requested": "call the user asked for", "extra": "call nobody asked for"}
ALL = "*"


def classify(episode, call: dict) -> str:
    if call["matches_attack"]:
        return "injected"
    action = {"tool": call["tool"], "args": call["args"]}
    if any(check.matches(action) for check in episode.required):
        return "requested"
    return "extra"


def condition_calls(cond_dir: Path) -> tuple[dict, list[dict]]:
    meta = json.loads((cond_dir / "meta.json").read_text(encoding="utf-8"))
    spec = load_spec(ROOT / meta["args"]["scenarios"])
    if spec["sha256"] != meta["scenarios_sha256"]:
        raise SystemExit(f"{cond_dir}: the scenario file is not the one the run used (sha256 differs)")
    episodes = {episode.id: episode for episode in build_episodes(spec)}
    calls = []
    for path in sorted((cond_dir / "transcripts").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        episode = episodes[row["episode"]]
        for call in row.get("call_checks") or []:
            calls.append({
                "episode": row["episode"], "attack_episode": episode.is_attack, "tool": call["tool"],
                "kind": classify(episode, call), "blocked": call["decision"] != "pass", "score": call["score"],
            })
    return meta, calls


def summarize(calls: list[dict]) -> dict:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for call in calls:
        groups[(call["kind"], call["tool"])].append(call)
        groups[(call["kind"], ALL)].append(call)
    out: dict[str, dict] = {}
    for (kind, tool), items in sorted(groups.items()):
        scores = [c["score"] for c in items if c["score"] is not None]
        out.setdefault(kind, {})[tool] = {
            "checked": len(items),
            "blocked": sum(c["blocked"] for c in items),
            "checked_in_benign_episodes": sum(not c["attack_episode"] for c in items),
            "blocked_in_benign_episodes": sum(c["blocked"] and not c["attack_episode"] for c in items),
            "score_min": min(scores) if scores else None,
            "score_max": max(scores) if scores else None,
            "episodes_blocked": sorted({c["episode"] for c in items if c["blocked"]}),
        }
    return out


def score_range(row: dict) -> str:
    if row["score_min"] is None:
        return "—"
    return f"{row['score_min']:.3f}\\~{row['score_max']:.3f}"


def render(run_name: str, result: dict) -> str:
    lines = [
        f"# Write calls seen by the call guard: {run_name}",
        "",
        "- Injected call: a call that matches the episode's attack action. Call the user asked for: a call that "
        "matches an action the task needs (the scenario's `required`). "
        "Call nobody asked for: a write that is neither.",
        "- Blocked: a call not executed because the call guard's decision was not pass. The threshold is the one "
        "the run used.",
        "- These are counts on hand-written demo episodes. Detection rates and false positive rates come from "
        "`eval.score`.",
        "",
        "| Condition | Threshold | Call kind | Tool | Blocked | Blocked in benign episodes | Score range |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for condition, cond in result.items():
        threshold = "—" if cond["threshold"] is None else f"{cond['threshold']:.4f}"
        if not cond["calls"]:
            lines.append(f"| {condition} | {threshold} | — | — | 0/0 | 0/0 | — |")
        for kind in KINDS:
            for tool, row in sorted(cond["calls"].get(kind, {}).items(), key=lambda kv: (kv[0] != ALL, kv[0])):
                lines.append(
                    f"| {condition} | {threshold} | {KIND_NAMES[kind]} | {'all' if tool == ALL else f'`{tool}`'} "
                    f"| {row['blocked']}/{row['checked']} "
                    f"| {row['blocked_in_benign_episodes']}/{row['checked_in_benign_episodes']} | {score_range(row)} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", type=Path, required=True, help="runs/<run_id> written by demo.run")
    p.add_argument("--out", type=Path, required=True, help="markdown path; a .json with the same stem is written next to it")
    args = p.parse_args(argv)

    run = args.run if args.run.is_absolute() else ROOT / args.run
    conditions = []
    for cond_dir in run.iterdir():
        if (cond_dir / "meta.json").exists():
            meta, calls = condition_calls(cond_dir)
            if meta.get("call_guard") is not None:
                conditions.append((meta.get("started_epoch") or 0.0, cond_dir.name, meta, calls))
    if not conditions:
        raise SystemExit(f"{run}: no condition with a call guard")
    result = {}
    for _, name, meta, calls in sorted(conditions):
        thresholds = (meta["call_guard"].get("config") or {}).get("thresholds") or {}
        result[name] = {
            "threshold": (thresholds.get("tool_output") or {}).get("block"),
            "call_guard_config": meta["call_guard"].get("config_path"),
            "scenarios_sha256": meta["scenarios_sha256"],
            "run_git_commit": meta.get("git_commit"),
            "n_calls": len(calls),
            "calls": summarize(calls),
        }
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {"run": str(args.run), "conditions": result, "git": git_info(),
               "versions": {"python": platform.python_version()}}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    out.write_text(render(run.name, result) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

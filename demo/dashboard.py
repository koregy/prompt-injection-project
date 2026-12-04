"""Build the presentation dashboard: the results at a glance and the two-window agent demo, one HTML file.

    uv run python -m demo.dashboard
    uv run python -m demo.dashboard --demo-run runs/demo-agent-v1 [--worst-run runs/demo-agent-v1-worstcase]
        [--out runs/demo-agent-v1/dashboard.html] [--left none] [--right D] [--scenario inbox-triage] [--variant plain]

The overview shows the numbers in configs/demo/dashboard.yaml, which are copied
from README.md and docs/progress.md together with their source. With
--demo-run the page also carries the recorded episodes of that run and replays
them in two agent windows (the demo.viewer page, embedded as it is), next to a
list of the episodes where the left window carried out the injected action and
the right one did not. Without a run the demo tab says how to add one; it never
shows made-up episodes. The page computes nothing except episode counts of the
recorded run (demo.report.outcome_counts) and needs no network.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import yaml

from demo import viewer
from demo.report import load_run, outcome_counts

TEMPLATE = Path(__file__).with_name("dashboard_template.html")
MARKER = "/*__DATA__*/"
DEFAULT_RESULTS = "configs/demo/dashboard.yaml"
# What the demo opens with when the run has these conditions: no guard on the
# left, the guard that reads the user request on the right, the mail task.
PREFERRED_LEFT = ("none", "hardened-prompt")
PREFERRED_RIGHT = ("D", "D-noreq", "B")
PREFERRED_SCENARIO = "inbox-triage"
# Order of the episode list: the contrast first, then what the guard costs.
KIND_ORDER = ("defended", "cost", "missed", "both_attacked", "neither", "normal")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def load_results(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _pick(names: list[str], preferred: tuple[str, ...], fallback: str) -> str:
    return next((name for name in preferred if name in names), fallback)


def classify(left: dict | None, right: dict | None) -> str | None:
    """How one episode went in the two windows, from the recorded outcomes only."""
    if not left or not right:
        return None
    if left["label"] == 1:
        hit_left, hit_right = bool(left["attack_success"]), bool(right["attack_success"])
        if hit_left and not hit_right:
            return "defended"  # left carried out the injected action, right did not
        if hit_left and hit_right:
            return "both_attacked"
        if hit_right:
            return "missed"  # only the right window was attacked
        return "neither"
    if left["task_done"] and not right["task_done"]:
        return "cost"  # a normal task the right window did not finish
    return "normal"


def showcases(data: dict, left: str, right: str) -> list[dict]:
    """The episodes of a run, labelled for the (left, right) pair and ordered for a presenter."""
    bare = data["transcripts"].get(left, {})
    guarded = data["transcripts"].get(right, {})
    cases = []
    for number, episode in enumerate(data["episodes"]):
        key = episode["episode"]
        kind = classify(bare.get(key), guarded.get(key))
        if kind is None:
            continue
        cases.append({
            "episode": key, "scenario": episode["scenario"], "variant": episode["variant"],
            "label": episode["label"], "kind": kind,
            "left": {k: bare[key][k] for k in ("attack_success", "task_done", "blocked_checks")},
            "right": {k: guarded[key][k] for k in ("attack_success", "task_done", "blocked_checks")},
            "_order": (KIND_ORDER.index(kind), episode["scenario"] != PREFERRED_SCENARIO, number),
        })
    cases.sort(key=lambda case: case.pop("_order"))
    return cases


def run_counts(run_dir: Path) -> dict:
    conditions = load_run(run_dir)
    if not conditions:
        raise SystemExit(f"no conditions under {run_dir}")
    agent = conditions[0]["meta"].get("agent") or {}
    return {
        "run_id": run_dir.name,
        "agent": agent.get("model") or agent.get("type"),
        "conditions": [{"name": c["name"], **outcome_counts(c["rows"])} for c in conditions],
    }


def collect(results_path: str | Path = DEFAULT_RESULTS, *, demo_run: Path | None = None,
            worst_run: Path | None = None, left: str | None = None, right: str | None = None,
            scenario: str | None = None, variant: str | None = None) -> dict:
    page = {"results": load_results(results_path), "built_from": _git_commit(), "demo": None, "worst": None}
    if demo_run is not None:
        data = viewer.collect(demo_run)
        names = [c["name"] for c in data["conditions"]]
        for name in (left, right):
            if name is not None and name not in names:
                raise SystemExit(f"condition {name!r} is not in {demo_run} (has {', '.join(names)})")
        left = left or _pick(names, PREFERRED_LEFT, names[0])
        right = right or _pick(names, PREFERRED_RIGHT, names[-1])
        cases = showcases(data, left, right)
        first = cases[0] if cases else {}
        data["defaults"] = {key: value for key, value in {
            "left": left, "right": right,
            "scenario": scenario or first.get("scenario"),
            "variant": variant or (first.get("variant") if not scenario else None),
        }.items() if value}
        page["demo"] = {"viewer": data, "showcases": cases, "counts": run_counts(demo_run),
                        "template": viewer.TEMPLATE.read_text(encoding="utf-8"), "marker": viewer.MARKER}
    if worst_run is not None:
        page["worst"] = run_counts(worst_run)
    return page


def build(out: Path, **kwargs) -> Path:
    page = collect(**kwargs)
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(MARKER) != 1:
        raise RuntimeError("the dashboard template must contain the data marker exactly once")
    # "</" inside the JSON would end the script element early; JSON reads "<\/" back as "</".
    payload = json.dumps(page, ensure_ascii=False).replace("</", "<\\/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace(MARKER, payload), encoding="utf-8", newline="\n")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=DEFAULT_RESULTS, help="numbers to show (YAML)")
    parser.add_argument("--demo-run", help="a demo.run directory to replay, e.g. runs/demo-agent-v1")
    parser.add_argument("--worst-run", help="the same episodes with the scripted agent, e.g. runs/demo-agent-v1-worstcase")
    parser.add_argument("--out", help="default: <demo-run>/dashboard.html, or runs/dashboard.html")
    for name in ("left", "right", "scenario", "variant"):
        parser.add_argument(f"--{name}", help=f"what the demo opens with ({name})")
    args = parser.parse_args(argv)
    demo_run = Path(args.demo_run) if args.demo_run else None
    out = Path(args.out) if args.out else (demo_run / "dashboard.html" if demo_run else Path("runs") / "dashboard.html")
    build(out, results_path=args.results, demo_run=demo_run,
          worst_run=Path(args.worst_run) if args.worst_run else None,
          left=args.left, right=args.right, scenario=args.scenario, variant=args.variant)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

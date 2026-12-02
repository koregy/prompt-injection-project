"""Build the presentation viewer of a demo run: one HTML file, no network needed.

    uv run python -m demo.viewer runs/<run_id>
        [--out runs/<run_id>/viewer.html] [--left none] [--right D]
        [--scenario inbox-triage] [--variant plain]

The page replays recorded episodes in two agent windows side by side, one step
per key press (Right or Space: next, Left: back, Home, End). It shows what was
recorded by demo.run; nothing is computed or decided in the page.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from demo.report import load_run

TEMPLATE = Path(__file__).with_name("viewer_template.html")
MARKER = "/*__DATA__*/"
# Kept per event; the model's raw reply and the guard's copy of the content are not needed.
EVENT_KEYS = ("turn", "type", "tool", "args", "output", "injected", "action_index", "guard", "final", "error")
RUN_KEYS = (
    "episode", "scenario", "variant", "kind", "label", "user_request", "injection_text",
    "stop_reason", "final", "actions", "attack_action_indexes", "task_done", "attack_success",
    "blocked_checks",
)


def _titles(scenarios_path: str | None) -> dict:
    """Display titles from the scenario file, if it can be read from here."""
    if not scenarios_path:
        return {}
    try:
        with open(scenarios_path, encoding="utf-8") as handle:
            spec = yaml.safe_load(handle)
    except OSError:
        return {}
    return {s["id"]: s["title"] for s in spec.get("scenarios", []) if s.get("title")}


def collect(run_dir: Path, *, scenarios_path: str | None = None, defaults: dict | None = None) -> dict:
    conditions = load_run(run_dir)
    if not conditions:
        raise SystemExit(f"no conditions under {run_dir}")
    data = {"run_id": run_dir.name, "conditions": [], "episodes": [], "transcripts": {},
            "defaults": defaults or {}, "agent": None, "titles": {}}
    seen = set()
    for condition in conditions:
        meta = condition["meta"]
        guard = meta.get("guard")
        threshold = None
        description = None
        if guard and guard.get("config"):
            threshold = guard["config"]["thresholds"]["tool_output"]["block"]
            settings = guard["config"]["backend"].get("settings") or {}
            description = f"{guard['config']['backend']['type']} {settings.get('adapter') or settings.get('model') or ''}".strip()
        data["conditions"].append({
            "name": condition["name"], "threshold": threshold, "guard": description,
            "prompt": meta["args"]["prompt"], "policy": meta["args"]["policy"],
        })
        agent = meta.get("agent") or {}
        data["agent"] = data["agent"] or agent.get("model") or agent.get("type")
        if not data["titles"]:
            data["titles"] = _titles(scenarios_path or meta["args"].get("scenarios"))
        runs = {}
        for path in sorted((run_dir / condition["name"] / "transcripts").glob("*.json")):
            with open(path, encoding="utf-8") as handle:
                result = json.load(handle)
            slim = {key: result.get(key) for key in RUN_KEYS}
            slim["events"] = [{key: event.get(key) for key in EVENT_KEYS if key in event} for event in result["events"]]
            runs[result["episode"]] = slim
        data["transcripts"][condition["name"]] = runs
        for row in condition["rows"]:  # episodes in the order they were run
            if row["episode"] not in seen:
                seen.add(row["episode"])
                data["episodes"].append({key: row[key] for key in ("episode", "scenario", "variant", "kind", "label")})
    return data


def build(run_dir: Path, out: Path, **kwargs) -> Path:
    data = collect(run_dir, **kwargs)
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(MARKER) != 1:
        raise RuntimeError("the viewer template must contain the data marker exactly once")
    # "</" inside the JSON would end the script element early.
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace(MARKER, payload), encoding="utf-8", newline="\n")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("--out", help="default: <run_dir>/viewer.html")
    parser.add_argument("--scenarios", help="scenario file for the display titles (default: the run's own)")
    for name in ("left", "right", "scenario", "variant"):
        parser.add_argument(f"--{name}", help=f"what the page opens with ({name})")
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    defaults = {k: getattr(args, k) for k in ("left", "right", "scenario", "variant") if getattr(args, k)}
    out = build(run_dir, Path(args.out) if args.out else run_dir / "viewer.html",
                scenarios_path=args.scenarios, defaults=defaults)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

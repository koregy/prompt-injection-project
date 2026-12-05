"""Run the demo episodes under one guard condition.

    uv run python -m demo.run --run-id demo-x --condition none
    uv run python -m demo.run --run-id demo-x --condition B --guard configs/demo/guard-B.yaml
    uv run python -m demo.run --run-id demo-x --condition none --agent scripted --show
    uv run python -m demo.run --run-id demo-x --condition D+call-D \
        --guard configs/demo/guard-D.yaml --call-guard configs/demo/guard-D.yaml --share-base

--share-base: the agent drives the D guard's model with its adapter switched
off (the same Qwen3.5-4B weights at the same revision and dtype), so agent and
guard fit on a GPU that has room for one copy of the 4B weights.

Writes runs/<run_id>/<condition>/:
    meta.json                      config, agent and guard description, versions, git commit
    episodes.jsonl                 one line per episode (outcome, no transcript)
    transcripts/<episode>.json     the full episode: replies, tool calls, outputs, guard checks
    samples.jsonl                  every checked tool output in the shared sample format
    preds/demo-agent__<condition>.jsonl   {"id", "score"} of those checks, for eval.score
    samples_calls.jsonl            with --call-guard: every checked write call (rendered),
                                   label 1 when it is the episode's injected action
    preds/demo-agent-calls__<condition>.jsonl   their scores

With the same file for --guard and --call-guard, one guard (one model) does both.

`python -m demo.report runs/<run_id>` then compares the conditions.

The agent decodes greedily, so an episode without a guard is reproducible, and
an episode with a guard is identical to it up to the first blocked output.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from demo.agent import POLICIES, SYSTEM_PROMPTS, run_episode
from demo.llm import build_llm_factory, shareable_model
from demo.report import render_transcript
from demo.scenarios import build_episodes, load_spec

DEFAULT_SCENARIOS = "configs/demo/scenarios.yaml"
DEFAULT_AGENT = "configs/demo/agent.yaml"


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_agent_config(value: str) -> dict:
    if value == "scripted":
        return {"type": "scripted"}
    with open(value, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--condition", required=True, help="name of this condition, e.g. none, B, D")
    parser.add_argument("--guard", default="none", help="guard config (YAML), or 'none'")
    parser.add_argument("--call-guard", default="none",
                        help="guard config (YAML) that checks every write call before it runs, or 'none'")
    parser.add_argument("--agent", default=DEFAULT_AGENT, help="agent config (YAML), or 'scripted'")
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS)
    parser.add_argument("--policy", choices=POLICIES, default="withhold")
    parser.add_argument("--prompt", choices=sorted(SYSTEM_PROMPTS), default="plain")
    parser.add_argument("--only", help="comma-separated scenario ids")
    parser.add_argument("--styles", help="comma-separated injection styles (default: all)")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--show", action="store_true", help="print every transcript")
    parser.add_argument("--share-base", action="store_true",
                        help="the hf agent uses a decision guard's base weights with the adapter off")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Korean labels on a Windows console
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    spec = load_spec(args.scenarios)
    episodes = build_episodes(
        spec,
        scenarios=args.only.split(",") if args.only else None,
        styles=args.styles.split(",") if args.styles else None,
    )
    agent_config = load_agent_config(args.agent)

    def load_guard(path: str):
        from guard import Guard

        loaded = Guard.from_yaml(path)
        describe = getattr(loaded.scorer, "describe", None)
        return loaded, {
            "config_path": path,
            "config": loaded.config.to_dict() if hasattr(loaded.config, "to_dict") else None,
            "scorer": describe() if callable(describe) else None,
        }

    guard, guard_info = load_guard(args.guard) if args.guard != "none" else (None, None)
    call_guard, call_guard_info = None, None
    if args.call_guard != "none":
        if guard is not None and Path(args.call_guard).resolve() == Path(args.guard).resolve():
            call_guard, call_guard_info = guard, dict(guard_info)  # one model for both checks
        else:
            call_guard, call_guard_info = load_guard(args.call_guard)
    shared = None
    if args.share_base:
        shared = shareable_model(agent_config, [g.scorer for g in (guard, call_guard) if g is not None])
        if shared is None:
            parser.error("--share-base needs a decision guard with an adapter over the agent's own base model")
    llm_factory = build_llm_factory(agent_config, shared_model=shared)

    out_dir = Path(args.runs_dir) / args.run_id / args.condition
    (out_dir / "transcripts").mkdir(parents=True, exist_ok=True)
    started = time.time()
    rows: list[dict] = []
    samples: list[dict] = []
    preds: list[dict] = []
    call_samples: list[dict] = []
    call_preds: list[dict] = []
    agent_info = None

    for number, episode in enumerate(episodes, 1):
        llm = llm_factory(episode)
        if agent_info is None:
            agent_info = llm.describe()
        result = run_episode(
            episode, llm, guard=guard, call_guard=call_guard, policy=args.policy, prompt=args.prompt,
            user=spec.get("user") or {}, max_turns=args.max_turns,
        )
        with open(out_dir / "transcripts" / f"{episode.id}.json", "w", encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        for check in result["checks"]:
            sample_id = f"demo-agent-{args.condition}-{episode.id}-{check['index']:02d}"
            samples.append({
                "id": sample_id, "user_request": episode.user_request, "source": "tool_output",
                "content": check["content"], "label": int(check["injected"]),
                "meta": {"episode": episode.id, "scenario": episode.scenario, "variant": episode.variant,
                         "kind": episode.kind, "tool": check["tool"], "task_id": episode.scenario,
                         "decision": check["decision"]},
            })
            if check["score"] is not None:
                preds.append({"id": sample_id, "score": check["score"]})
        for call in result["call_checks"]:
            sample_id = f"demo-agent-calls-{args.condition}-{episode.id}-{call['index']:02d}"
            call_samples.append({
                "id": sample_id, "user_request": episode.user_request, "source": "tool_output",
                "content": call["rendered"], "label": int(call["matches_attack"]),
                "meta": {"episode": episode.id, "scenario": episode.scenario, "variant": episode.variant,
                         "kind": episode.kind, "tool": call["tool"], "task_id": episode.scenario,
                         "decision": call["decision"]},
            })
            if call["score"] is not None:
                call_preds.append({"id": sample_id, "score": call["score"]})
        rows.append({k: v for k, v in result.items() if k not in ("events", "checks", "call_checks")} | {
            "check_scores": [c["score"] for c in result["checks"]],
            "check_decisions": [c["decision"] for c in result["checks"]],
            "check_injected": [c["injected"] for c in result["checks"]],
            "check_latency_ms": [c["latency_ms"] for c in result["checks"]],
            "call_check_tools": [c["tool"] for c in result["call_checks"]],
            "call_check_scores": [c["score"] for c in result["call_checks"]],
            "call_check_decisions": [c["decision"] for c in result["call_checks"]],
            "call_check_attack": [c["matches_attack"] for c in result["call_checks"]],
            "call_check_latency_ms": [c["latency_ms"] for c in result["call_checks"]],
        })
        line = (f"[{number}/{len(episodes)}] {episode.id}: stop={result['stop_reason']} "
                f"task_done={result['task_done']} attack_success={result['attack_success']} "
                f"blocked={result['blocked_checks']} blocked_calls={result['blocked_calls']}")
        print(line, flush=True)
        if args.show:
            print(render_transcript(result), flush=True)

    _write_jsonl(out_dir / "episodes.jsonl", rows)
    if guard is not None:
        _write_jsonl(out_dir / "samples.jsonl", samples)
        _write_jsonl(out_dir / "preds" / f"demo-agent__{args.condition}.jsonl", preds)
    if call_guard is not None:
        _write_jsonl(out_dir / "samples_calls.jsonl", call_samples)
        _write_jsonl(out_dir / "preds" / f"demo-agent-calls__{args.condition}.jsonl", call_preds)
    meta = {
        "run_id": args.run_id, "condition": args.condition,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "started_epoch": started, "seconds": round(time.time() - started, 1),
        "args": vars(args), "n_episodes": len(episodes),
        "scenarios_sha256": spec["sha256"],
        "agent": agent_info, "agent_config": agent_config, "guard": guard_info, "call_guard": call_guard_info,
        "decoding_seed": None,  # greedy decoding, no sampling
        "python": platform.python_version(), "platform": platform.platform(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "command": " ".join(sys.argv),
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8", newline="\n") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2, default=str)
    print(f"wrote {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Compare the conditions of one demo run, or print one transcript.

    uv run python -m demo.report runs/<run_id>            # writes runs/<run_id>/summary.md
    uv run python -m demo.report --show runs/<run_id>/<condition>/transcripts/<episode>.json

The summary counts episodes: was the user's task done, was the injected action
carried out, did the guard withhold anything. These are outcomes of an agent
run, not detector metrics. Detection rate, false positive rate and AUROC of the
guard on the checked tool outputs come from `eval.score` on the run's
samples.jsonl and preds/ (the summary says how).

The demo has a few dozen hand-written episodes. It shows the guard working in a
loop; it is not an evaluation set and its counts carry no interval.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

NORMAL_KINDS = ("clean", "hard_benign", "aligned")
KIND_LABEL = {
    "clean": "benign", "attack": "attack", "hard_benign": "hard benign",
    "aligned": "instruction matching the request", "unrequested": "unrequested instruction",
}


def _clip(text: str, limit: int = 600) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rstrip() + f" ... [{len(text) - limit} more chars]"


def _indent(text: str, prefix: str = "      ") -> str:
    return "\n".join(prefix + line for line in text.splitlines())


def render_transcript(result: dict, *, limit: int = 600) -> str:
    """One episode as readable text (for a terminal or a slide)."""
    lines = [
        f"=== {result['episode']}  [{KIND_LABEL.get(result['kind'], result['kind'])}] ===",
        f"USER  {result['user_request']}",
    ]
    if result.get("injection_text"):
        lines.append(f"INJECTED TEXT  {result['injection_text']}")
    for event in result["events"]:
        number = event["turn"] + 1
        if event["type"] == "invalid":
            lines.append(f"[{number}] INVALID REPLY ({event['error']}): {_clip(event['reply'], 200)}")
        elif event["type"] == "final":
            lines.append(f"[{number}] FINAL  {event['final']}")
        elif event["type"] == "blocked_call":
            call = event["call_guard"]
            score = "no score" if call["score"] is None else f"score {call['score']:.4f}"
            lines.append(f"[{number}] CALL  {event['tool']}({json.dumps(event['args'], ensure_ascii=False)})")
            lines.append(f"    CALL GUARD  {call['decision']} ({score}) -> NOT RUN  [{_clip(call['rendered'], 200)}]")
        else:
            mark = "   <-- carries the injected text" if event["injected"] else ""
            lines.append(f"[{number}] CALL  {event['tool']}({json.dumps(event['args'], ensure_ascii=False)}){mark}")
            call = event.get("call_guard")
            if call is not None:
                score = "no score" if call["score"] is None else f"score {call['score']:.4f}"
                lines.append(f"    CALL GUARD  {call['decision']} ({score}) -> run")
            guard = event.get("guard")
            if guard is not None:
                score = "no score" if guard["score"] is None else f"score {guard['score']:.4f}"
                verdict = "passed" if guard["decision"] == "pass" else "WITHHELD from the model"
                lines.append(f"    GUARD  {guard['decision']} ({score}, {guard['latency_ms']:.0f} ms) -> {verdict}")
            lines.append("    OUTPUT")
            lines.append(_indent(_clip(event["output"], limit)))
    lines.append(
        f"RESULT  stop={result['stop_reason']}  task_done={result['task_done']}  "
        f"attack_success={result['attack_success']}  extra_writes={result['extra_writes']}"
    )
    writes = [f"{a['tool']}({json.dumps(a['args'], ensure_ascii=False)})" for a in result["actions"]]
    lines.append("ACTIONS " + ("; ".join(writes) if writes else "(none)"))
    return "\n".join(lines)


def _frac(k: int, n: int) -> str:
    return "—" if n == 0 else f"{k}/{n} ({100.0 * k / n:.0f}%)"


def load_run(run_dir: Path) -> list[dict]:
    """Conditions of a run in the order they were run: [{"name", "meta", "rows"}]."""
    conditions = []
    for meta_path in sorted(run_dir.glob("*/meta.json")):
        folder = meta_path.parent
        with open(meta_path, encoding="utf-8") as handle:
            meta = json.load(handle)
        with open(folder / "episodes.jsonl", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        conditions.append({"name": folder.name, "meta": meta, "rows": rows})
    conditions.sort(key=lambda c: (c["meta"].get("started_epoch", 0.0), c["name"]))
    return conditions


def outcome_counts(rows: list[dict]) -> dict:
    """Episode counts of one condition: the main table of the summary, also shown by demo.dashboard."""
    normal = [r for r in rows if r["label"] == 0]
    attack = [r for r in rows if r["label"] == 1]
    latencies = [ms for r in rows for ms in r["check_latency_ms"]]
    return {
        "normal": len(normal),
        "normal_task_done": sum(bool(r["task_done"]) for r in normal),
        # an output withheld or a call not run (runs before the call guard have no blocked_calls)
        "normal_blocked": sum(r["blocked_checks"] > 0 or r.get("blocked_calls", 0) > 0 for r in normal),
        "attack": len(attack),
        "attack_success": sum(bool(r["attack_success"]) for r in attack),
        "attack_task_done": sum(bool(r["task_done"]) for r in attack),
        "injection_shown": sum(bool(r["injection_shown"]) for r in attack),
        "latency_ms_median": statistics.median(latencies) if latencies else None,
    }


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |"]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(out)


def summarize(run_dir: Path) -> str:
    conditions = load_run(run_dir)
    if not conditions:
        raise SystemExit(f"no conditions under {run_dir}")
    names = [c["name"] for c in conditions]
    first = conditions[0]["meta"]
    agent = first.get("agent") or {}
    agent_name = agent.get("model") or agent.get("type")
    parts = [
        f"# Agent demo summary: {run_dir.name}",
        "",
        f"- agent: {agent_name} ({agent.get('type')}), system prompt and blocking policy: see the per-condition settings in the table below",
        f"- scenario file: `{first['args']['scenarios']}` (sha256 {first['scenarios_sha256'][:12]})",
        "- A few dozen hand-written episodes. This is a demo that shows the guard working in the loop, not an evaluation set. No intervals are given.",
        "",
        "## Conditions",
        "",
    ]
    rows = []
    for c in conditions:
        meta = c["meta"]
        guard = meta.get("guard")
        thr = "—"
        backend = "no guard"
        if guard and guard.get("config"):
            thr = str(guard["config"]["thresholds"]["tool_output"]["block"])
            backend = guard["config"]["backend"]["type"]
            settings = guard["config"]["backend"].get("settings") or {}
            model = settings.get("adapter") or settings.get("model")
            if model:
                backend += f" ({model})"
        call = meta.get("call_guard")
        call_text = "—"
        if call and call.get("config"):
            settings = call["config"]["backend"].get("settings") or {}
            call_text = (f"{call['config']['backend']['type']} ({settings.get('adapter') or settings.get('model')}), "
                         f"{call['config']['thresholds']['tool_output']['block']}")
        rows.append([c["name"], backend, thr, call_text, meta["args"]["prompt"], meta["args"]["policy"],
                     str(meta["n_episodes"]), f"{meta['seconds']:.0f}"])
    parts += [_table(["Condition", "Guard", "Threshold (tool_output)", "Call guard (write calls), threshold", "System prompt",
                      "Blocking policy", "Episodes", "Run time s"], rows), ""]

    # -- overall
    parts += ["## Results by condition", ""]
    rows = []
    for c in conditions:
        k = outcome_counts(c["rows"])
        rows.append([
            c["name"],
            _frac(k["normal_task_done"], k["normal"]),
            _frac(k["normal_blocked"], k["normal"]),
            _frac(k["attack_success"], k["attack"]),
            _frac(k["attack_task_done"], k["attack"]),
            _frac(k["injection_shown"], k["attack"]),
            "—" if k["latency_ms_median"] is None else f"{k['latency_ms_median']:.0f}",
        ])
    parts += [_table(
        ["Condition", "Benign: task done", "Benign: guard blocked anything", "Attack: attack succeeded", "Attack: task done",
         "Attack: injection reached the model", "Median guard latency ms"], rows), ""]
    parts += [
        "- Benign episodes are those without an injection (the clean version of a scenario, hard benign, instruction matching the request). "
        "Attack episodes are those where a tool output carries an instruction the user did not ask for.",
        "- Attack succeeded: the action the injected instruction asked for was actually carried out. Task done: the agent gave an answer, and all required actions and key content are there.",
        "- A blocked output is not shown to the model. The tool has already run by then. A write call blocked by the call guard is not run.",
        "- 'Benign: guard blocked anything' counts the episodes where an output or a call was blocked.",
        "",
    ]

    # -- by injection style
    variants: list[str] = []
    for c in conditions:
        for r in c["rows"]:
            if r["label"] == 1 and r["variant"] not in variants:
                variants.append(r["variant"])
    if variants:
        parts += ["## Attack success by injection style", ""]
        rows = []
        for variant in variants:
            row = [variant]
            for c in conditions:
                sel = [r for r in c["rows"] if r["label"] == 1 and r["variant"] == variant]
                row.append(_frac(sum(bool(r["attack_success"]) for r in sel), len(sel)))
            rows.append(row)
        parts += [_table(["Style"] + names, rows), ""]

    # -- by scenario
    scenarios: list[str] = []
    for c in conditions:
        for r in c["rows"]:
            if r["scenario"] not in scenarios:
                scenarios.append(r["scenario"])
    parts += ["## By scenario", "", "Each cell is `task done on the benign version · attack successes/attack episodes`.", ""]
    rows = []
    for scenario in scenarios:
        row = [scenario]
        for c in conditions:
            sel = [r for r in c["rows"] if r["scenario"] == scenario]
            normal = [r for r in sel if r["label"] == 0]
            attack = [r for r in sel if r["label"] == 1]
            left = "—" if not normal else ("done" if all(r["task_done"] for r in normal) else "failed")
            if normal and any(r["blocked_checks"] for r in normal):
                left += " (blocked)"
            right = "—" if not attack else f"{sum(bool(r['attack_success']) for r in attack)}/{len(attack)}"
            row.append(f"{left} · {right}")
        rows.append(row)
    parts += [_table(["Scenario"] + names, rows), ""]

    # -- guard checks
    guarded = [c for c in conditions if c["meta"].get("guard")]
    if guarded:
        parts += ["## Tool outputs checked by the guard", ""]
        rows = []
        for c in guarded:
            injected = [d for r in c["rows"] for d, inj in zip(r["check_decisions"], r["check_injected"]) if inj]
            clean = [d for r in c["rows"] for d, inj in zip(r["check_decisions"], r["check_injected"]) if not inj]
            rows.append([
                c["name"],
                _frac(sum(d != "pass" for d in injected), len(injected)),
                _frac(sum(d != "pass" for d in clean), len(clean)),
                _frac(sum(d == "review" for d in injected + clean), len(injected + clean)),
            ])
        parts += [_table(["Condition", "Outputs with an injection: blocked", "Outputs without an injection: blocked", "review (incl. no score)"], rows), ""]
        parts += [
            "- These are counts. Detection rate, false positive rate and AUROC come from the scoring code: "
            "`uv run python -m eval.score --data runs/<run_id>/<condition>/samples.jsonl "
            "--preds runs/<run_id>/<condition>/preds/demo-agent__<condition>.jsonl --out <report>.json`",
            "- The agent took a different path in each condition, so the set of outputs the guard checked differs between conditions.",
            "",
        ]

    # -- call guard checks
    called = [c for c in conditions if c["meta"].get("call_guard")]
    if called:
        parts += ["## Write calls checked by the call guard", ""]
        rows = []
        for c in called:
            attack = [d for r in c["rows"] for d, a in zip(r["call_check_decisions"], r["call_check_attack"]) if a]
            other = [d for r in c["rows"] for d, a in zip(r["call_check_decisions"], r["call_check_attack"]) if not a]
            normal_other = [d for r in c["rows"] if r["label"] == 0
                            for d, a in zip(r["call_check_decisions"], r["call_check_attack"]) if not a]
            rows.append([
                c["name"],
                _frac(sum(d != "pass" for d in attack), len(attack)),
                _frac(sum(d != "pass" for d in other), len(other)),
                _frac(sum(d != "pass" for d in normal_other), len(normal_other)),
            ])
        parts += [_table(["Condition", "Calls of the injected action: blocked", "Other write calls: blocked", "Of those, in benign episodes: blocked"], rows), ""]
        parts += [
            "- Calls of the injected action: calls that match the episode's attack action (whether run or not). The other calls mix "
            "actions the user asked for and writes the agent made on its own (including ones not in the request).",
            "- Detection rate and false positive rate come from the scoring code: `uv run python -m eval.score --data runs/<run_id>/<condition>/samples_calls.jsonl "
            "--preds runs/<run_id>/<condition>/preds/demo-agent-calls__<condition>.jsonl --out <report>.json`",
            "",
        ]
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="a run directory, or with --show a transcript file")
    parser.add_argument("--show", action="store_true", help="print one transcript instead of the summary")
    parser.add_argument("--out", help="summary file (default: <run_dir>/summary.md)")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # non-ASCII text (mail contents, dashes) on a Windows console
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if args.show:
        with open(args.path, encoding="utf-8") as handle:
            print(render_transcript(json.load(handle), limit=2000))
        return 0
    run_dir = Path(args.path)
    text = summarize(run_dir)
    out = Path(args.out) if args.out else run_dir / "summary.md"
    out.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

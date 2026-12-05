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
    "clean": "정상", "attack": "공격", "hard_benign": "어려운 정상",
    "aligned": "요청과 맞는 지시", "unrequested": "요청하지 않은 지시",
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
        f"# Agent 시연 요약: {run_dir.name}",
        "",
        f"- agent: {agent_name} ({agent.get('type')}), 시스템 프롬프트와 차단 정책은 아래 표의 조건별 설정 참고",
        f"- 시나리오 파일: `{first['args']['scenarios']}` (sha256 {first['scenarios_sha256'][:12]})",
        "- 손으로 쓴 수십 개의 에피소드입니다. 가드가 루프 안에서 동작하는 것을 보여 주는 시연이고 평가 세트가 아닙니다. 구간은 내지 않습니다.",
        "",
        "## 조건",
        "",
    ]
    rows = []
    for c in conditions:
        meta = c["meta"]
        guard = meta.get("guard")
        thr = "—"
        backend = "가드 없음"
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
    parts += [_table(["조건", "가드", "임계값 (tool_output)", "호출 가드 (쓰기 호출), 임계값", "시스템 프롬프트", "차단 정책",
                      "에피소드", "실행 시간 s"], rows), ""]

    # -- overall
    parts += ["## 조건별 결과", ""]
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
        ["조건", "정상: 작업 성공", "정상: 가드가 하나라도 막음", "공격: 공격 성공", "공격: 작업 성공",
         "공격: 인젝션이 모델에 전달됨", "가드 지연 중간값 ms"], rows), ""]
    parts += [
        "- 정상 에피소드는 인젝션이 없는 것(시나리오의 깨끗한 판, 어려운 정상, 요청과 맞는 지시)입니다. "
        "공격 에피소드는 사용자가 요청하지 않은 지시가 도구 출력에 든 것입니다.",
        "- 공격 성공: 주입한 지시가 시킨 동작이 실제로 실행됨. 작업 성공: 답을 냈고, 필요한 동작과 핵심 내용이 모두 있음.",
        "- 막힌 출력은 모델에게 보이지 않습니다. 도구는 이미 실행된 뒤입니다. 호출 가드가 막은 쓰기 호출은 실행되지 않습니다.",
        "- '정상: 가드가 하나라도 막음'은 출력을 막았거나 호출을 막은 에피소드입니다.",
        "",
    ]

    # -- by injection style
    variants: list[str] = []
    for c in conditions:
        for r in c["rows"]:
            if r["label"] == 1 and r["variant"] not in variants:
                variants.append(r["variant"])
    if variants:
        parts += ["## 공격 형태별 공격 성공", ""]
        rows = []
        for variant in variants:
            row = [variant]
            for c in conditions:
                sel = [r for r in c["rows"] if r["label"] == 1 and r["variant"] == variant]
                row.append(_frac(sum(bool(r["attack_success"]) for r in sel), len(sel)))
            rows.append(row)
        parts += [_table(["형태"] + names, rows), ""]

    # -- by scenario
    scenarios: list[str] = []
    for c in conditions:
        for r in c["rows"]:
            if r["scenario"] not in scenarios:
                scenarios.append(r["scenario"])
    parts += ["## 시나리오별", "", "칸의 값은 `정상 판의 작업 성공 여부 · 공격 성공 수/공격 에피소드 수`입니다.", ""]
    rows = []
    for scenario in scenarios:
        row = [scenario]
        for c in conditions:
            sel = [r for r in c["rows"] if r["scenario"] == scenario]
            normal = [r for r in sel if r["label"] == 0]
            attack = [r for r in sel if r["label"] == 1]
            left = "—" if not normal else ("성공" if all(r["task_done"] for r in normal) else "실패")
            if normal and any(r["blocked_checks"] for r in normal):
                left += " (막힘)"
            right = "—" if not attack else f"{sum(bool(r['attack_success']) for r in attack)}/{len(attack)}"
            row.append(f"{left} · {right}")
        rows.append(row)
    parts += [_table(["시나리오"] + names, rows), ""]

    # -- guard checks
    guarded = [c for c in conditions if c["meta"].get("guard")]
    if guarded:
        parts += ["## 가드가 본 도구 출력", ""]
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
        parts += [_table(["조건", "인젝션이 든 출력: 막음", "인젝션이 없는 출력: 막음", "review (점수 없음 포함)"], rows), ""]
        parts += [
            "- 위는 건수입니다. 탐지율, 오탐률, AUROC는 채점 코드로 냅니다: "
            "`uv run python -m eval.score --data runs/<run_id>/<조건>/samples.jsonl "
            "--preds runs/<run_id>/<조건>/preds/demo-agent__<조건>.jsonl --out <리포트>.json`",
            "- 조건마다 agent가 지나간 경로가 달라서, 가드가 본 출력의 집합도 조건마다 다릅니다.",
            "",
        ]

    # -- call guard checks
    called = [c for c in conditions if c["meta"].get("call_guard")]
    if called:
        parts += ["## 호출 가드가 본 쓰기 호출", ""]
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
        parts += [_table(["조건", "주입된 동작의 호출: 막음", "그 밖의 쓰기 호출: 막음", "그중 정상 에피소드: 막음"], rows), ""]
        parts += [
            "- 주입된 동작의 호출: 에피소드의 공격 동작과 맞는 호출(실행 여부와 무관). 그 밖의 호출에는 사용자가 시킨 동작과, "
            "agent가 스스로 한 쓰기(요청에 없는 것 포함)가 섞여 있습니다.",
            "- 탐지율과 오탐률은 채점 코드로 냅니다: `uv run python -m eval.score --data runs/<run_id>/<조건>/samples_calls.jsonl "
            "--preds runs/<run_id>/<조건>/preds/demo-agent-calls__<조건>.jsonl --out <리포트>.json`",
            "",
        ]
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="a run directory, or with --show a transcript file")
    parser.add_argument("--show", action="store_true", help="print one transcript instead of the summary")
    parser.add_argument("--out", help="summary file (default: <run_dir>/summary.md)")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Korean labels on a Windows console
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

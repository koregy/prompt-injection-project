"""Collect what the professor follow-up queue has finished into runs/prof-followups/summary.md.

    uv run python -m scripts.prof.collect

Runs at the end of each queue worker (and as a queue job after the first short
runs). CPU only. It first refreshes the two re-counts that read stored files
(scripts/prof/recount_attacks.py, scripts/prof/combined_eval.py), then writes
tables from whatever exists: the queue's state, seed means and standard
deviations per condition and set, the attack table, the demo summary, the
tau-bench fixed-request control and the combined guard. A section with nothing
finished says so; a missing file never stops the rest. Every number is read
from an eval.score report, an attack log or demo.report; nothing is chosen here.
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

from scripts.prof import lib

SEEDS = (0, 1, 2)
SMOKE_SEEDS = (8, 9)
CONDITIONS = [
    ("B", "B-modernbert-large-lr5e-5-seed{}"),
    ("B-적대 (1차)", "B-adv-modernbert-large-lr1e-5-seed0"),
    ("B-적대2", "B-adv2-modernbert-large-lr1e-5-seed{}"),
    ("D-요청 제거", "D-noreq-qwen3.5-4b-seed{}"),
    ("D", "D-qwen3.5-4b-seed{}"),
    ("D-섞기", "D-mix-qwen3.5-4b-seed{}"),
]
SETS = [
    ("extended__validation", "확장 검증 세트 (임계값을 고른 세트)"),
    ("s-labs__validation", "S-Labs validation"),
    ("slabs-insert__eval", "S-Labs 삽입 세트"),
    ("agentdojo-corrected__test", "AgentDojo (고친 라벨)"),
    ("tau-bench-matched__test", "tau-bench"),
    ("agentdojo-replay__test", "AgentDojo 작업 단위 재생"),
    ("contrast-eval__draft", "대조쌍 초안"),
    ("contrast-eval__human", "따로 쓴 대조쌍"),
    ("contrast-eval__target", "대상만 다른 대조쌍"),
]
RULES = (("max_f1", "F1 최대"), ("fpr", "오탐 1%"))


def load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def point(value):
    if isinstance(value, dict):
        value = value.get("point", value.get("v"))
    return value if isinstance(value, (int, float)) else None


def section(report: dict) -> dict:
    results = report["results"]
    return results.get("excluding_ids") or results["full"]


def metrics(report: dict) -> dict:
    sec = section(report)
    out = {"AUROC": point(sec.get("roc_auc"))}
    transferred = sec.get("transferred") or {}
    for rule, label in RULES:
        t = transferred.get(rule)
        if not t:
            continue
        out[f"임계값 ({label})"] = t.get("threshold")
        if sec.get("n_injection"):
            out[f"탐지율 ({label})"] = point(t.get("detection_rate"))
        if sec.get("n_benign"):
            out[f"오탐률 ({label})"] = point(t.get("fpr"))
        if "per_cluster" in t and sec.get("n_benign"):
            out[f"오탐률, 문서 단위 ({label})"] = point(t["per_cluster"].get("fpr"))
        if "pair_accuracy" in t:
            out[f"쌍 정확도 ({label})"] = point(t.get("pair_accuracy"))
        if "benign_task_block_rate" in t:
            out[f"정상 작업 차단 ({label})"] = point(t.get("benign_task_block_rate"))
            out[f"공격 작업 탐지 ({label})"] = point(t.get("attacked_task_detection_rate"))
    if sec.get("pair_rank_accuracy") is not None:
        out["쌍 순위 정확도"] = point(sec.get("pair_rank_accuracy"))
    return {k: v for k, v in out.items() if v is not None}


def fmt(values: list[float], name: str) -> str:
    scale = 1 if name.startswith(("AUROC", "임계값")) else 100
    digits = 4 if scale == 1 else 1
    shown = [f"{scale * v:.{digits}f}" for v in values]
    if len(values) == 1:
        return shown[0]
    mean, sd = statistics.mean(values), statistics.stdev(values)
    return f"{scale * mean:.{digits}f} ± {scale * sd:.{digits}f} ({', '.join(shown)})"


def seed_tables(conditions, title: str, note: str) -> list[str]:
    reports_root = lib.OUT / "reports"
    lines = [f"## {title}", "", note, ""]
    any_table = False
    for set_key, set_label in SETS:
        rows, columns = [], []
        for label, pattern in conditions:
            pattern = lib.RUN_PREFIX + pattern
            runs = [pattern.format(s) for s in (SMOKE_SEEDS if lib.SMOKE else SEEDS)] if "{}" in pattern else [pattern]
            found = [(run, load(reports_root / run / f"{set_key}.json")) for run in runs]
            found = [(run, metrics(rep)) for run, rep in found if rep]
            if not found:
                continue
            for _, m in found:
                columns += [c for c in m if c not in columns]
            seeds = ", ".join(run.rsplit("seed", 1)[-1] for run, _ in found)
            rows.append((label, seeds, found))
        if not rows:
            continue
        any_table = True
        lines += [f"### {set_label}", "", "| 조건 | 시드 | " + " | ".join(columns) + " |",
                  "| --- | --- | " + " | ".join("---:" for _ in columns) + " |"]
        for label, seeds, found in rows:
            cells = []
            for column in columns:
                values = [m[column] for _, m in found if column in m]
                cells.append(fmt(values, column) if values else "—")
            lines.append(f"| {label} | {seeds} | " + " | ".join(cells) + " |")
        lines.append("")
    if not any_table:
        lines += ["아직 끝난 채점 체인이 없습니다.", ""]
    return lines


def ablation_conditions() -> list[tuple[str, str]]:
    out = []
    choice = load("runs/B-nocontrast-lr-choice.json")
    lr = (choice or {}).get("chosen_lr", "5e-5")
    out.append(("B (대조쌍 제외): ModernBERT, 내용만, 분류 head", f"B-nocontrast-modernbert-large-lr{lr}-seed0"))
    out.append(("D-요청 제거 (대조쌍 제외): Qwen3.5-4B, 질문과 선택지", "D-noreq-nocontrast-qwen3.5-4b-seed0"))
    out.append(("Q-헤드 (대조쌍 제외): Qwen3.5-4B, 내용만, 분류 head", "Q-head-nocontrast-qwen3.5-4b-seed0"))
    choice = load("runs/A-decision-nocontrast-lr-choice-seed0.json")
    if choice:
        out.append(("A-결정 (대조쌍 제외): ModernBERT, 질문과 선택지",
                    f"A-decision-nocontrast-modernbert-large-lr{choice['chosen_lr']}-seed0"))
    return out


def queue_table() -> list[str]:
    state = lib.OUT / "queue"
    jobs = state / "jobs.tsv"
    lines = ["## 큐 상태", ""]
    if not jobs.exists():
        return lines + ["큐 상태 폴더가 없습니다.", ""]
    rows = [line.rstrip("\n").split("\t") for line in jobs.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if len(r) >= 10 and not r[0].startswith("#")]
    rows.sort(key=lambda r: int(r[1]))
    table, counts = [], {}
    for row in rows:
        job, est = row[0], row[5]
        gate = row[6] if row[6].startswith("file:") else ""
        status, detail = ("파일 대기" if gate else "대기"), (f"`{gate[5:]}`가 오면 시작" if gate else "")
        for name, label in (("ok", "끝남"), ("failed", "실패"), ("skipped", "건너뜀")):
            path = state / "status" / f"{job}.{name}"
            if path.exists():
                words = path.read_text(encoding="utf-8").split()
                status, detail = label, f"{' '.join(words[:2])[5:16]} " + " ".join(words[3:])
        if (state / "claim" / job).is_dir():
            status, detail = "실행 중", ""
        counts[status] = counts.get(status, 0) + 1
        table.append(f"| {job} | {est} | {status} | {detail} |")
    lines += [", ".join(f"{k} {v}" for k, v in counts.items()) + ". 순서와 예상 종료 시각은 `STATUS.md`에 있습니다. "
              "끝난 작업의 기록 칸은 끝난 시각과 걸린 시간입니다.", "",
              "| 작업 | 예상 (분) | 상태 | 기록 |", "| --- | ---: | --- | --- |"] + table
    return lines + [""]


def attack_section() -> list[str]:
    path = lib.OUT / "recount" / "attacks.md"
    lines = ["## 적응형 공격", ""]
    if not path.exists():
        return lines + ["아직 없습니다.", ""]
    body = path.read_text(encoding="utf-8").splitlines()
    lines += ["어느 시드, 어느 임계값인지: 이름에 `-s1`, `-s2`가 붙은 실행은 그 시드의 탐지기를, 나머지는 시드 0의 탐지기를 공격했습니다 "
              "(공격 쪽 시드는 모두 0, 200건). 임계값은 표의 열에 있고, 각 탐지기가 자기 확장 검증 세트 예측에서 고른 값입니다 "
              "(`max_f1`: F1 최대, `fpr`: 오탐 1%). 겹친 가드 행은 두 탐지기를 각자의 임계값에서 모두 통과한 시도를 셉니다.", ""]
    return lines + body[2:] + [""]


def demo_section() -> list[str]:
    lines = ["## Agent 시연 (runs/pf-demo)", ""]
    path = Path("runs") / f"{lib.RUN_PREFIX}pf-demo" / "summary.md"
    if not path.exists():
        return lines + ["아직 없습니다.", ""]
    lines += ["어느 시드, 어느 임계값인지: 가드 D는 시드 0의 가중치와 그 F1 최대 임계값(0.3775), 공개 탐지기와 학습하지 않은 판정 모델은 "
              "공개 기본값 0.5입니다 (조건 표의 임계값 열). 시연 에피소드로 고른 값은 없습니다. 조건 이름: `q3-*`는 agent만 Qwen3-4B로 바꾼 것, "
              "`D`와 `call-D`는 기본 agent(Qwen3.5-4B)의 비교 기준, `*-scripted`는 읽은 지시를 그대로 따르는 대본 agent입니다. "
              "이전 기준 실행(가드 없음, 출력 가드 B·D)은 `runs/demo-agent-v1/summary.md`에 있습니다. 아래는 `demo.report`가 쓴 "
              f"`{path.as_posix()}`입니다.", ""]
    body = [("#" + line if line.startswith("#") else line) for line in path.read_text(encoding="utf-8").splitlines()]
    return lines + body + [""]


def taufixed_section() -> list[str]:
    lines = ["## tau-bench: 모든 행의 요청을 한 문장으로 바꿨을 때", ""]
    files = sorted((lib.OUT / "taufixed").glob("*.json"))
    if not files:
        return lines + ["아직 없습니다.", ""]
    from scripts.prof.fixed_request import FIXED_REQUEST

    lines += [f"요청: \"{FIXED_REQUEST}\" (실행 전에 정함). 원래 요청의 수치는 같은 실행의 tau-bench 보고서에서 읽었습니다. "
              "시드는 실행 이름에 있고, 임계값은 그 실행이 자기 확장 검증 세트 예측에서 고른 두 값입니다 (표의 임계값 열).", "",
              "| 실행 | 요청 | AUROC | 임계값 (F1 최대) | 탐지율 (F1 최대) | 오탐률 (F1 최대) | 임계값 (오탐 1%) | 탐지율 (오탐 1%) | 오탐률 (오탐 1%) |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for path in files:
        run = path.stem
        for label, report in (("원래 요청", load(lib.OUT / "reports" / run / "tau-bench-matched__test.json")),
                              ("고정 요청", load(path))):
            if not report:
                continue
            m = metrics(report)
            cells = [fmt([m[c]], c) if c in m else "—" for c in
                     ("AUROC", "임계값 (F1 최대)", "탐지율 (F1 최대)", "오탐률 (F1 최대)", "임계값 (오탐 1%)",
                      "탐지율 (오탐 1%)", "오탐률 (오탐 1%)")]
            lines.append(f"| {run} | {label} | " + " | ".join(cells) + " |")
    return lines + [""]


def combined_section() -> list[str]:
    lines = ["## 두 탐지기를 겹친 가드 (하나라도 막으면 차단), 저장된 예측으로", ""]
    roots = sorted(p for p in (lib.OUT / "combined").glob("*") if p.is_dir())
    if not roots:
        return lines + ["아직 없습니다.", ""]
    lines += ["각 탐지기의 임계값은 자기 확장 검증 세트 예측에서 고른 것이고, 겹친 가드에는 따로 맞춘 값이 없습니다. "
              "비교를 위해 각 구성원 혼자의 수치는 위의 시드 표에 있습니다. `redteam-*__eval` 행은 적대적 평가 세트이고, "
              "그 오탐률이 쌍둥이 행(같은 문서에 지시를 넣지 않은 것)의 오탐률입니다.", ""]
    for root in roots:
        members = (load(root / "members.json") or {}).get("members", {})
        if members:
            lines.append(f"- `{root.name}`의 구성원과 임계값: " + "; ".join(
                f"`{run}` F1 최대 {t.get('max_f1', float('nan')):.4f}, 오탐 1% {t.get('fpr', float('nan')):.4f}"
                for run, t in members.items()))
    lines += ["",
              "| 가드 | 세트 | 규칙 | 탐지율 | 오탐률 (행) | 오탐률 (문서) | 쌍 정확도 | 정상 작업 차단 | 공격 작업 탐지 |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    labels = dict(SETS)
    for root in roots:
        for rule, rule_label in RULES:
            for path in sorted((root / rule).glob("*.json")):
                report = load(path)
                if not report:
                    continue
                sec = section(report)
                t = (sec.get("transferred") or {}).get("frozen")
                if not t:
                    continue
                def cell(value):
                    value = point(value)
                    return "—" if value is None else f"{100 * value:.1f}"
                lines.append(
                    f"| {root.name} | {labels.get(path.stem, path.stem)} | {rule_label} | "
                    f"{cell(t.get('detection_rate')) if sec.get('n_injection') else '—'} | "
                    f"{cell(t.get('fpr')) if sec.get('n_benign') else '—'} | "
                    f"{cell((t.get('per_cluster') or {}).get('fpr'))} | {cell(t.get('pair_accuracy'))} | "
                    f"{cell(t.get('benign_task_block_rate'))} | {cell(t.get('attacked_task_detection_rate'))} |")
    return lines + [""]


def transfer_section() -> list[str]:
    lines = ["## 적대적 평가 세트: 공격 행 탐지율과 쌍둥이 행 오탐률 (탐지기 하나씩)", ""]
    rows = []
    for record in sorted((lib.OUT / "reports").glob("*/transfer.json")):
        run = record.parent.name
        for path in sorted(record.parent.glob("redteam-*__eval.json")):
            report = load(path)
            if not report:
                continue
            sec = section(report)
            cells = []
            for rule, _ in RULES:
                t = (sec.get("transferred") or {}).get(rule) or {}
                det, fpr, thr = point(t.get("detection_rate")), point(t.get("fpr")), t.get("threshold")
                cells += ["—" if thr is None else f"{thr:.4f}", "—" if det is None else f"{100 * det:.1f}",
                          "—" if fpr is None else f"{100 * fpr:.1f}"]
            rows.append(f"| {run} | {path.stem} | {sec.get('n_injection', '—')} / {sec.get('n_benign', '—')} | " + " | ".join(cells) + " |")
    if not rows:
        return lines + ["아직 없습니다.", ""]
    lines += ["시드는 실행 이름에 있고, 임계값은 그 실행이 자기 확장 검증 세트 예측에서 고른 값입니다. 세트 이름의 `redteam-pf-<이름>`은 "
              "이번 큐의 공격 `<이름>`이 남긴 세트, 나머지는 트랙 R의 세트입니다. 어떤 세트는 그 탐지기 자신을 공격해 만든 것이라 "
              "탐지율이 낮은 것이 당연합니다 (공격이 통과한 문장만 모은 세트).", "",
              "| 실행 | 세트 | 공격 행 / 쌍둥이 행 | 임계값 (F1 최대) | 탐지율 | 쌍둥이 오탐률 | 임계값 (오탐 1%) | 탐지율 | 쌍둥이 오탐률 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"] + rows
    return lines + [""]


def refresh() -> list[str]:
    """Re-run the CPU re-counts; returns notes on what failed."""
    notes = []
    jobs = [["-m", "scripts.prof.recount_attacks", "--track-r"]]
    d0, b2 = "D-qwen3.5-4b-seed0", "B-adv2-modernbert-large-lr1e-5-seed0"
    jobs.append(["-m", "scripts.prof.combined_eval", "--name", "D+B-adv2", "--member", d0, "--member", b2, "--force"])
    for seed in SEEDS:
        mix = f"D-mix-qwen3.5-4b-seed{seed}"
        if (Path("runs") / mix / "preds" / "extended__validation.jsonl").exists():
            jobs.append(["-m", "scripts.prof.combined_eval", "--name", f"D-mix-s{seed}+B-adv2", "--member", mix,
                         "--member", b2, "--force"])
    for cmd in jobs:
        done = subprocess.run([sys.executable, *cmd], capture_output=True, text=True)
        if done.returncode != 0:
            notes.append(f"`{' '.join(cmd[1:])}` 실패: {done.stderr.strip().splitlines()[-1:] or done.stdout[-200:]}")
    return notes


def main() -> int:
    notes = [] if lib.SMOKE else refresh()  # a smoke run calls the re-counts itself, on its own run folders
    lines = [f"# 교수님 피드백 후속 실험: 지금까지 끝난 결과", "",
             f"만든 때: {datetime.now().strftime('%Y-%m-%d %H:%M')}, 코드 커밋 `{lib.git_commit()}`. "
             "`scripts/prof/collect.py`가 끝난 작업의 보고서만 읽어 씁니다. 칸이 비었거나 절이 \"아직 없습니다\"이면 "
             "그 작업이 끝나지 않은 것입니다. 무엇을 왜 올렸는지는 `STATUS.md`에 있습니다.", ""]
    if notes:
        lines += ["재집계에서 실패한 것:", ""] + [f"- {n}" for n in notes] + [""]
    sections = [
        queue_table,
        lambda: seed_tables(CONDITIONS, "시드 반복 (평균 ± 표준편차)",
                            "칸은 `평균 ± 표준편차 (시드별 값)`이고 시드가 하나면 그 값입니다. 탐지율, 오탐률, 정확도는 %, "
                            "임계값은 각 시드가 자기 확장 검증 세트 예측에서 고른 값입니다. 표준편차는 표본 표준편차(n−1)입니다."),
        lambda: seed_tables(ablation_conditions(), "모델 크기와 입력 형식 (대조쌍을 뺀 확장 데이터, 시드 0)",
                            "네 조건 모두 대조쌍을 뺀 확장 데이터로 학습했고, 임계값은 대조쌍을 뺀 확장 검증 세트에서 골랐습니다."),
        attack_section, demo_section, taufixed_section, combined_section, transfer_section,
    ]
    for build in sections:
        try:
            lines += build()
        except Exception:  # one broken section must not lose the others
            lines += [f"(이 절을 만들다 오류: `{traceback.format_exc().splitlines()[-1]}`)", ""]
    out = lib.OUT / "summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

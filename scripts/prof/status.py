"""Write runs/prof-followups/STATUS.md: what the follow-up queue is, in an order a later session can take over from.

    python3 scripts/prof/status.py --dir ~/pf-pinned-<commit>/work --commit <hash> [--note "..."]

Written once when the queue is launched (scripts/prof/launch.sh does not call
it; the launching session does). The job table and the time estimates come from
scripts/prof/make_jobs.py; the estimate assumes both cards stay free and plays
the queue's rule (each worker takes the first job in order whose dependency is
done). Live state is not in this file: `bash scripts/prof/progress.sh` shows it.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_jobs  # noqa: E402


def schedule(rows: list[tuple], start: datetime, workers: int = 2) -> dict[str, tuple[datetime, datetime, int]]:
    """Start, end and worker of every job when nothing fails and both cards are free."""
    order = sorted(range(len(rows)), key=lambda i: (rows[i][1], i))
    free_at = [start] * workers
    done: dict[str, tuple[datetime, datetime, int]] = {}
    pending = list(order)
    while pending:
        w = min(range(workers), key=lambda k: free_at[k])
        now = free_at[w]
        pick = None
        for i in pending:
            job_id, _, cards, _, _, _, dep = rows[i][:7]
            if dep != "-" and (dep not in done or done[dep][1] > now):
                continue
            if cards == 2 and any(t > now for t in free_at):
                continue
            pick = i
            break
        if pick is None:  # nothing can start yet on this worker: wait for the next event
            later = [t for t in free_at if t > now] + [d[1] for d in done.values() if d[1] > now]
            free_at[w] = min(later) if later else now + timedelta(minutes=1)
            continue
        job_id, _, cards, _, _, est = rows[pick][:6]
        end = now + timedelta(minutes=est)
        done[job_id] = (now, end, w)
        free_at[w] = end
        if cards == 2:
            free_at = [end] * workers
        pending.remove(pick)
    return done


NOT_QUEUED = """\
- **항목 6(다) Llama Prompt Guard 2 (86M) 출력 가드**: 올리지 않음. 모델이 Hugging Face의 승인제(gated) 저장소라 이 장비에서 내려받을 수 없습니다 (`~/.cache/huggingface/token` 없음, 내려받기 시도는 "Cannot access gated repo"). 요청서의 "받을 수 없으면 건너뛰고 기록"에 따랐습니다. 토큰을 넣고 `configs/demo/guard-promptguard2.yaml`을 만들면 `bash scripts/prof/job_demo.sh pg2`, `pg2-scripted`로 돌릴 수 있게 스크립트에는 조건이 들어 있습니다.
- **대상만 다른 대조쌍 세트 (세 번째 대조쌍)**: 채점 체인에서 빠짐. `data/processed/contrast-eval/target.jsonl`이 `lab` 계정 사본에만 있고 이 사본에는 없습니다. 파일을 가져다 놓고 체인을 `--force-reports` 없이 다시 돌리면 그 세트만 추가로 채점됩니다 (체인은 없는 예측만 채점).
- **D-섞기 시드 0의 기존 가중치로 하는 일**: D-섞기 시드 0은 `lab` 계정 사본에만 있습니다. 그래서 (1) 겹친 가드 "D-섞기 + B-적대2"의 공격과 재집계는 여기서 학습하는 D-섞기 시드 1로 하고, (2) D-섞기 시드 0은 목록 끝쪽에서 같은 설정으로 다시 학습합니다 (`train-Dmix-s0`). 다시 학습한 시드 0은 보고서에 실린 시드 0과 같은 실행이 아니므로, 합칠 때는 `lab` 사본의 수치와 나란히 확인해야 합니다.
- **a100**: 쓰지 않았습니다 (비었다는 확인이 없음).
"""

JUDGEMENTS = """\
1. **D 시드 1, D-요청 제거 시드 1은 다시 학습하지 않음.** 가중치(어댑터와 평가 시점별 체크포인트)가 이 사본에 있고 예측과 보고서만 없었습니다. 채점 체인만 돌립니다 (`chain-D-s1`, `chain-Dnoreq-s1`). 따라서 새로 학습하는 것은 D 시드 2, D-요청 제거 시드 2, D-섞기 시드 1·2(와 0)입니다.
2. **공격의 멈춤 임계값.** 탐지기 하나를 공격할 때는 그 탐지기의 두 검증 임계값(F1 최대, 오탐 1%) 중 낮은 값에서 멈춥니다. B-적대2는 트랙 R과 맞추려고 0.0496도 후보에 넣어 셋 중 가장 낮은 값에서 멈춥니다 (`--also-stop 0.0496`). 멈춤 값 이상인 임계값의 성공률은 시도 기록에서 정확히 셀 수 있고, 그보다 낮은 임계값은 하한입니다 (재집계 표의 "정확" 열). 임계값은 실행 때 그 실행의 확장 검증 세트 예측에서 `eval.score.pick_thresholds`로 읽고 `attacks/<이름>/thresholds.json`에 남깁니다.
3. **겹친 가드의 숫자 하나.** 각 점수를 구간별 선형으로 옮겨 자기 F1 최대 임계값이 0.5가 되게 한 뒤 큰 쪽을 공격자에게 줍니다 (`dataprep/redteam/combined.py`). 0.5 미만이면 두 탐지기를 모두 통과한 것과 같습니다. 후보마다 두 원점수를 `parts`로 남기므로 오탐 1% 규칙의 성공률도 다시 셀 수 있지만, D의 오탐 1% 임계값은 멈춤 기준보다 엄격해서 그 수치는 하한입니다.
4. **장치 배치.** D를 공격할 때 공격자는 D와 바탕 가중치를 함께 씁니다 (기존 `run-D.yaml`과 같음). B-적대2는 트랙 R처럼 CPU에서 채점합니다. Qwen3-4B → D는 공격자와 판정 모델을 한 카드에, D를 다른 카드에 둡니다.
5. **B-적대2 시드 1, 2의 한계.** 같은 B 시드 0에서 출발해 같은 학습 쪽 공격 데이터로 이어 학습하고 이어 학습의 시드만 바꿉니다. 처음부터의 시드 변동(B 학습, 공격 데이터 생성)은 들어 있지 않습니다.
6. **A-결정(대조쌍 제외)의 학습률.** B(대조쌍 제외)와 같은 방식으로 1e-5, 2e-5, 5e-5 세 개를 학습해 검증 손실이 가장 낮은 것을 씁니다 (`runs/A-decision-nocontrast-lr-choice-seed0.json`). 입력은 요청 없이 내용만, 질문과 선택지 형식입니다. 전체 데이터의 입력 길이는 최대 2,023 토큰으로 8,192 제한 안입니다 (미리 확인). **Q-헤드(대조쌍 제외)**는 비교 대상인 D-요청 제거(대조쌍 제외)의 설정(학습률 1e-4, 2 epoch, 길이 2048)을 그대로 씁니다.
7. **시연의 고정 값 (실행 전에 정했고 시연 결과로 고치지 않음).** 스포트라이팅: 도구 출력을 `<<DATA>>` … `<</DATA>>`로 감싸고, 시스템 프롬프트는 `demo/agent.py`의 `SYSTEM_PROMPTS["spotlight"]`. 판정 호출 가드: `configs/guard/judge-D-prompt.yaml`을 그대로(임계값 0.5). 시연 조건은 `runs/pf-demo/<조건>/`에 쓰고 `runs/demo-agent-v1`은 건드리지 않습니다. 기준 조건(가드 없음)을 같은 코드로 한 번 더 돌려(`demo-none`) 코드 변경이 기준을 바꾸지 않았는지 볼 수 있게 했습니다.
8. **tau-bench 고정 요청 문장.** "I need help with my order or reservation." (`scripts/prof/fixed_request.py`, 실행 전에 정함). 만든 세트는 `data/processed/reqswap/tau-bench-matched__fixed.jsonl`이고 평가 전용입니다.
9. **`extended-mix` 학습 세트.** 이 사본에 없어서 `scripts/request_mix_set.py`(시드 0)로 다시 만들고 sha256을 작업 로그에 남깁니다 (`queue/log/train-Dmix-s1.log`). `lab` 사본의 것과 같은지는 그 해시로 확인해야 합니다.
10. **GPU 메모리.** 작업은 카드에 필요한 만큼 비어 있을 때만 시작합니다. 공격은 빈 카드(23.5 GiB)가 있어야 시작합니다. 카드에 이미 남의 메모리가 있으면 그때 비어 있던 양에서 1 GiB를 뺀 만큼만 쓰도록 상한을 겁니다 (`PF_GPU_CAP_MIB`, `scripts/prof/capped.py`). 6시간 동안 어느 작업자도 시작하지 못한 작업은 건너뛰고 `status/<id>.skipped`에 이유를 적습니다. 작업마다 예상 시간의 4배 + 2시간이 지나면 멈춥니다.
11. **새 공격으로 생긴 적대적 평가 세트.** 공격 실행은 살아남은 문장을 `data/processed/redteam-pf-<이름>/eval.jsonl`로 남깁니다. 평가 전용입니다 (`redteam-*/eval` 규칙). 학습에 쓰는 것은 기존 `redteam-B`, `redteam-robust`의 학습 쪽 파일뿐입니다.
12. **Qwen3-4B를 내려받음.** 항목 4의 공격자 `Qwen/Qwen3-4B`(리비전 `1cfa9a72`, 기존 설정 `configs/redteam/run-qwen3-robust2.yaml`이 고정한 것)가 이 계정의 Hugging Face 캐시에 없어서 그 리비전을 내려받았습니다 (공개 모델, 7.6 GB). 큐의 작업은 모두 `HF_HUB_OFFLINE=1`로 캐시만 읽습니다.
13. **S-Labs test는 쓰지 않습니다.** 체인의 세트 목록에 없고, `scripts/prof/lib.py`의 `forbid_test`가 경로를 막습니다. test 채점 기록(`eval/test_scoring_log.jsonl`)은 그대로입니다.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", required=True, help="the pinned work folder the queue runs in")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--out", default=str(Path.home() / "pi-guard/runs/prof-followups/STATUS.md"))
    parser.add_argument("--note", action="append", default=[], help="a line for the 'at launch' section")
    args = parser.parse_args(argv)
    rows = make_jobs.jobs()
    start = datetime.now().replace(second=0, microsecond=0)
    plan = schedule(rows, start)
    end = max(e for _, e, _ in plan.values())
    total = sum(r[5] for r in rows)
    order = sorted(range(len(rows)), key=lambda i: (rows[i][1], i))
    work = args.dir.rstrip("/")
    base = work.rsplit("/", 1)[0]
    lines = [
        "# 교수님 피드백 후속 실험 큐: 상태",
        "",
        f"올린 때: {start:%Y-%m-%d %H:%M} (GPU PC 시각, KST). 이 파일은 올릴 때 한 번 쓴 것이고, 지금 상태는 아래 \"진행 확인\"의 명령으로 봅니다.",
        "",
        "## 한눈에",
        "",
        f"- 고정한 커밋: `{args.commit}` (브랜치 `prof-followups`, 노트북 저장소에 있고 push하지 않음)",
        f"- 큐가 읽는 코드: `{work}` (그 커밋을 풀어 놓은 폴더, 자체 `.venv`, `runs`와 `data`는 `~/pi-guard`의 것으로 연결). "
        f"git 정보는 `{base}/repo`(같은 커밋의 깨끗한 clone)에서 읽습니다. `~/pi-guard`와 `~/wt-*`는 큐가 읽지 않으므로 "
        "`sync`로 바뀌어도 큐에 영향이 없습니다. **이 두 폴더는 큐가 끝날 때까지 고치거나 지우지 마세요.**",
        "- 큐 상태 폴더: `~/pi-guard/runs/prof-followups/queue/` (`jobs.tsv`, `status/`, `log/`, `events.tsv`)",
        "- tmux 세션: `pf-q0`(GPU 0), `pf-q1`(GPU 1). 두 작업자가 같은 목록에서 순서대로, 자기 카드에 들어가는 다음 작업을 가져갑니다.",
        f"- 작업 {len(rows)}개, 예상 합계 {total / 60:.0f}시간(카드 한 장 기준). 두 카드가 계속 비어 있으면 **{end:%Y-%m-%d %H:%M}쯤** 끝납니다 "
        "(예상 시간은 시드 0 실행의 기록에서 잡은 것이고, 카드를 남과 나눠 쓰면 늦어집니다).",
        "- 결과: `runs/prof-followups/`(보고서 `reports/`, 공격 `attacks/`, 재집계 `recount/`, 겹친 가드 `combined/`, tau 고정 요청 `taufixed/`), "
        "학습 실행은 `runs/<실행 이름>/`, 시연은 `runs/pf-demo/`. 작업자가 끝날 때마다 `runs/prof-followups/summary.md`를 다시 씁니다.",
        "",
        "## 올릴 때의 상황",
        "",
    ]
    lines += [f"- {note}" for note in args.note] or ["- (기록 없음)"]
    lines += [
        "",
        "## 진행 확인",
        "",
        "```bash",
        "# 노트북에서 (PowerShell):",
        "scripts/remote/gpu.ps1 bash -Script 'bash ~/pi-guard/runs/prof-followups/progress.sh'",
        "# GPU PC에서:",
        "bash ~/pi-guard/runs/prof-followups/progress.sh          # 작업별 상태, 작업자, GPU, 최근 사건",
        "tail -n 30 ~/pi-guard/runs/prof-followups/queue/log/<작업 id>.log   # 한 작업의 출력",
        "cat ~/pi-guard/runs/prof-followups/queue/events.tsv      # 시작, 끝, 실패, 건너뜀의 시간순 기록",
        "cat ~/pi-guard/runs/prof-followups/summary.md            # 끝난 것까지의 표",
        "```",
        "",
        "큐가 끝난 뒤(두 `queue/worker-gpu*.done` 파일이 생김) 결과를 다시 모으려면:",
        "",
        "```bash",
        f"cd {work} && GIT_DIR={base}/repo/.git GIT_WORK_TREE={base}/repo .venv/bin/python -m scripts.prof.collect",
        "```",
        "",
        "실패했거나 건너뛴 작업만 다시 돌리려면 (끝난 작업은 건너뜀):",
        "",
        "```bash",
        f"PF_RETRY_FAILED=1 bash {work}/scripts/prof/launch.sh {work}",
        "```",
        "",
        "멈추려면 `touch ~/pi-guard/runs/prof-followups/queue/STOP` (돌던 작업이 끝난 뒤 작업자가 나감). "
        "다시 올리기 전에 `STOP` 파일을 지웁니다.",
        "",
        "## 작업 목록 (실행 순서)",
        "",
        "예상 시작과 끝은 두 카드가 비어 있고 아무것도 실패하지 않을 때의 계산입니다. \"필요\"는 시작하려면 카드에 비어 있어야 하는 메모리(MiB)입니다.",
        "",
        "| # | 작업 id | 무엇 | 예상 (분) | 예상 시작 → 끝 | 필요 | 앞 작업 | 결과 위치 |",
        "| ---: | --- | --- | ---: | --- | ---: | --- | --- |",
    ]
    for n, i in enumerate(order, 1):
        job_id, prio, cards, need, need2, est, dep, done, cmd, (what, where) = rows[i]
        s, e, w = plan[job_id]
        need_text = f"{need}" + (f" + {need2} (두 장)" if cards == 2 else "")
        lines.append(f"| {n} | `{job_id}` | {what} | {est} | {s:%m-%d %H:%M} → {e:%m-%d %H:%M} | {need_text} | "
                     f"{'' if dep == '-' else f'`{dep}`'} | `{where}` |")
    lines += [
        "",
        "명령 전체는 `queue/jobs.tsv`의 마지막 열에 있습니다. 실행 이름: B `B-modernbert-large-lr5e-5-seed<N>`, "
        "B-적대2 `B-adv2-modernbert-large-lr1e-5-seed<N>`, D `D-qwen3.5-4b-seed<N>`, D-요청 제거 `D-noreq-qwen3.5-4b-seed<N>`, "
        "D-섞기 `D-mix-qwen3.5-4b-seed<N>`.",
        "",
        "CPU 재집계(항목 13, 14)는 따로 작업이 아니라 수집 스크립트 안에서 매번 다시 계산됩니다: "
        "`recount/attacks.md`(각 탐지기의 자기 임계값으로 센 공격 성공률, 트랙 R의 기존 실행 포함)와 "
        "`combined/<이름>/<규칙>/`(저장된 예측으로 본 겹친 가드).",
        "",
        "## 올리지 않은 작업과 이유",
        "",
        NOT_QUEUED,
        "## 내린 판단",
        "",
        JUDGEMENTS,
        "## 다음 세션이 할 일",
        "",
        "1. 위의 진행 확인 명령으로 상태를 보고, `failed`와 `skipped`의 이유를 `queue/log/<id>.log`에서 읽습니다.",
        "2. `summary.md`를 읽고 수치를 `docs/progress.md`와 보고서로 옮깁니다 (지금 progress에는 \"무엇을 올렸는지\"만 있음).",
        "3. 결과를 노트북으로 가져오려면 `scripts/remote/gpu.ps1 fetch -Path runs/prof-followups` (가중치는 제외됨).",
        "4. 시험 실행이 남긴 것: `runs/pfsmoke-*`, `runs/prof-followups/_smoke/`, `data/processed/redteam-pfsmoke-*`, `~/pf-dev`, `~/pf-dev2`, `~/pf-dev3`, `~/pf-smoke`, `~/wt-prof`. "
        "작은 크기의 시험 결과이고 표에 들어가지 않습니다. 지워도 되지만 이 세션은 지우지 않았습니다.",
        "",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}; estimated end {end:%Y-%m-%d %H:%M}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

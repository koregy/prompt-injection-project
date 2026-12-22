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


DEADLINE = datetime(2026, 12, 22, 13, 0)
BAND = 50  # as PF_BAND in queue.sh


def order_for(worker: int, rows: list[tuple]) -> list[int]:
    """The order queue.sh's worker looks at the jobs in (see candidates() there)."""
    def key(i):
        prio, lane = rows[i][1], rows[i][10]
        own = 0 if lane in (str(worker), "-") else 1
        return (own * 10000 + prio) if prio < BAND else (100000 + prio * 10 + own)
    return sorted(range(len(rows)), key=lambda i: (key(i), i))


def schedule(rows: list[tuple], start: datetime, finished: set[str], workers: int = 2):
    """Start, end and worker of every waiting job when nothing fails and both cards stay free.

    Jobs that wait for a file from outside are left out (nobody knows when it comes).
    """
    gated = {r[0] for r in rows if str(r[6]).startswith("file:")}
    pending = [i for i, r in enumerate(rows) if r[0] not in finished and r[0] not in gated and r[6] not in gated]
    free_at = [start] * workers
    done: dict[str, tuple[datetime, datetime, int]] = {}
    guard = 0
    while pending and guard < 10000:
        guard += 1
        w = min(range(workers), key=lambda k: free_at[k])
        now = free_at[w]
        pick = None
        for i in order_for(w, rows):
            if i not in pending:
                continue
            dep, cards = rows[i][6], rows[i][2]
            if dep != "-" and dep not in finished and (dep not in done or done[dep][1] > now):
                continue
            if cards == 2 and any(t > now for t in free_at):
                pick = "wait"   # holds the line until both cards are free
                break
            pick = i
            break
        if pick is None or pick == "wait":
            later = [t for t in free_at if t > now] + [d[1] for d in done.values() if d[1] > now]
            free_at[w] = min(later) if later else now + timedelta(minutes=1)
            continue
        job_id, est, cards = rows[pick][0], rows[pick][5], rows[pick][2]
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
1. **D 시드 1, D-요청 제거 시드 1은 다시 학습하지 않음.** 가중치(어댑터와 평가 시점별 체크포인트)가 이 사본에 있고 예측과 보고서만 없었습니다. 채점 체인만 돌립니다 (`chain-D-s1`, `chain-Dnoreq-s1`). 따라서 새로 학습하는 것은 D 시드 2, D-요청 제거 시드 2, D-섞기 시드 1·2입니다.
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


REPLAN = """\
사용자 요청으로 12월 21일 저녁에 순서를 다시 짰습니다: 12월 22일 13:00까지 나온 결과로 보고서를 고칩니다. 그때 돌던 두 작업(`chain-D-s1`, `chain-Dnoreq-s1`)은 그대로 끝까지 갔고, 시작하지 않은 작업만 바꿨습니다.

- 맨 먼저 Qwen3-4B → D 공격(`atk-qwen3-D`)을 카드 두 장으로 돌립니다. 이 작업이 기다리는 동안에는 뒤의 작업을 시작하지 않습니다.
- 그 뒤 카드마다 한 줄입니다. **줄 0 (GPU 0)**: 시연 추가 조건 → 대조쌍을 뺀 기존 대조군의 보고서 → 적대적 평가 세트 전이 채점 → B 시드 1·2 → B-적대2 시드 1·2와 공격 → D-요청 제거 시드 2 → D-섞기 시드 1. **줄 1 (GPU 1)**: D 시드 2 학습·채점 → Q-헤드 → A-결정 → D 시드 2 공격 → D 시드 1 공격 → D-섞기 시드 2 → 8라운드 예산 곡선. 줄 0이 자기 일을 먼저 마치면 줄 1에서 기다리는 A-결정을 가져갑니다 (계산에서는 그렇게 됩니다).
- 13:00 전에 끝날 수 있는 작업(순위 50 미만)은 자기 줄의 것을 먼저 하고, 자기 줄에 할 것이 없으면 다른 줄에서 기다리는 것을 당겨 옵니다. 13:00을 넘기는 작업(순위 50 이상)은 순위대로 합니다.
- 작업이 하나 끝날 때마다 `summary.md`를 다시 씁니다. 13:00에는 그 파일 하나만 가져가면 됩니다.
- D-섞기 시드 0 재학습은 뺐습니다 (사용자 지시).
"""

NOT_DONE = """\
- **`lab` 계정 사본에서 복사 (대상만 다른 대조쌍 세트, D-섞기 시드 0의 가중치와 예측): 하지 못했습니다.** 이 세션이 쓰는 키로는 `lab` 계정에 접속되지 않고(`ssh lab`: Permission denied), GPU PC의 `agent` 계정에서 `C:\\Users\\lab`은 권한이 없어 읽히지 않으며, `agent` 계정에는 `lab`으로 가는 키가 없습니다 (`lab` → `agent` 방향만 등록돼 있음). 접근이 막혀 있는 것이므로 돌아가는 길을 찾지 않았습니다. 그래서 다음은 **파일이 오면 시작하는 작업**으로 큐에 걸어 두었습니다.
  - `lab` 계정에서 할 일: `data/processed/contrast-eval/target.jsonl`(있으면 `target.manifest.json`, `target.authoring.csv`도)과 `runs/D-mix-qwen3.5-4b-seed0/`(`adapter/`, `preds/`, `run_info.json`, `train_log.jsonl`)를 같은 상대 경로로 `C:\\Users\\agent\\from-lab\\` 아래에 복사하고, 끝나면 빈 파일 `C:\\Users\\agent\\from-lab\\READY`를 만듭니다. (WSL의 `~/pi-guard`에 같은 경로로 직접 넣어도 됩니다.)
  - 그러면 `import-lab`이 파일을 `~/pi-guard`의 제자리에 놓고(있는 파일은 덮어쓰지 않음), `target-all`이 끝난 체인마다 그 세트만 추가로 채점하고, `chain-Dmix-s0`이 D-섞기 시드 0의 보고서와 tau 고정 요청을 만듭니다. 그 뒤의 수집에서 겹친 가드 "D-섞기 시드 0 또는 B-적대2"가 저장된 예측으로 계산됩니다. 파일이 온 뒤에 시작하는 체인은 대상만 다른 대조쌍 세트를 처음부터 함께 채점합니다.
  - 이 작업들은 돌던 작업이 끝나는 때에 시작하므로, 긴 학습 중에 파일이 오면 그 학습이 끝날 때까지 기다립니다. 다른 작업이 모두 끝날 때까지 파일이 오지 않으면 건너뜀으로 기록됩니다.
- **Llama Prompt Guard 2**: 여전히 받을 수 없습니다 (승인제). 대신 승인이 필요 없는 ProtectAI deberta-v3-base-prompt-injection-v2를 출력 가드로 넣었습니다 (캐시에 있어 PIGuard는 쓰지 않음).
- **D-섞기 시드 0의 가중치로 하는 겹친 가드 공격**: 처음에는 가중치가 없어 올리지 않았습니다. 12월 21일 밤에 가중치가 와서, 12월 22일 09:38에 `atk-comb-Dmix-Badv2`(시드 0)로 넣었습니다 (13:00 전에 끝나는 자리). 여기서 학습하는 D-섞기 시드 1로 하는 것은 `atk-comb-Dmix-s1-Badv2`이고 13:00을 넘깁니다.
- **a100**: 쓰지 않았습니다.
"""

REPLAN_JUDGEMENTS = """\
1. **요청서의 글자 이름.** 이 문서의 작업 id와 달라서 이렇게 읽었습니다: a = CPU 재집계, b = D 재공격, c = 겹친 가드 공격, d = 시연, e = tau-bench 고정 요청, f = 시드 1 가중치의 채점, g = 8라운드 예산 곡선, h = B·B-적대2 시드 1·2와 공격, k = D-섞기 시드 0 재학습, l = Qwen3-4B → D. b, c, e와 d의 처음 다섯 조건은 다시 짤 때 이미 끝나 있었고 f는 돌고 있었습니다. 남은 짧은 작업은 시연 추가 조건, 전이 채점, D 시드 1 공격입니다.
2. **줄 1의 순서: D 시드 2 학습·채점 → Q-헤드 → A-결정 → D 시드 2 공격.** 요청서의 줄 2는 "D 시드 2 학습, 채점, 공격 → Q-헤드 → A-결정"입니다. 처음 다시 짤 때(20:26)는 Q-헤드가 13:00을 넘기는 계산이어서 A-결정을 앞에 두고 Q-헤드를 뒤로 보냈습니다. 그런데 카드 두 장짜리 공격이 예상 95분이 아니라 27분에 끝났고(20:53), 그날 잰 채점 체인 시간(D 49분, D-요청 제거 45분)으로 다시 계산하니 Q-헤드가 13:00 전에 끝날 수 있게 되어, 21:00쯤 아직 시작하지 않은 작업의 순위만 고쳤습니다. 요청서와 다른 점은 D 시드 2의 공격을 Q-헤드와 A-결정 뒤로 보낸 것 하나입니다: 13:00에 가장 가까운 자리를 한 시드의 공격이 맡게 하고, 피드백 한 항목(크기와 형식의 분리)이 통째로 걸린 Q-헤드에 여유(계산상 1시간 반 남짓)를 주려는 것입니다. 이 순서에서 13:00을 넘길 것으로 보이는 13:00 전 띠의 작업은 D 시드 1 공격 하나입니다. 순서를 되돌리려면 `queue/jobs.tsv`의 둘째 열(순위)을 고칩니다.
3. **D 시드 1 공격과 전이 채점의 자리.** D 시드 1 공격은 줄 1의 맨 뒤(먼저 비는 카드가 가져감), 전이 채점(D와 B-적대2로 적대적 평가 세트 채점: 겹친 가드의 쌍둥이 행 오탐률에 필요)은 줄 0의 시연 뒤에 두었습니다. 두 줄의 13:00 전 작업량을 비슷하게 맞추려는 것입니다.
4. **시연 추가 조건의 고정 값 (실행 전에 정했고 시연 결과로 고치지 않음).** agent Qwen3-4B: `configs/demo/agent-qwen3.yaml` (리비전 `1cfa9a72`, 나머지는 기본 agent와 같음). 출력 가드 D와 호출 가드 D는 `configs/demo/guard-D.yaml` 그대로 (시드 0, 임계값 0.3775). ProtectAI: `configs/demo/guard-protectai.yaml` (모델 카드의 사용법대로 앞 512 토큰만, 내용만, 임계값 0.5; 이 프로젝트가 공개 탐지기를 돌리는 방식과 같음). 출력 가드 조건이라 대본 agent로도 돌립니다 (`protectai-scripted`).
5. **비교 기준 두 조건을 더함.** `D`(기본 agent, 출력 가드 D)와 `call-D`(기본 agent, 호출 가드 D)를 같은 폴더에 한 번씩 돌립니다 (7분씩). Qwen3-4B agent의 조건과 나란히 볼 수 있게 하려는 것이고, 요청서에는 없던 것입니다.
6. **대상만 다른 대조쌍 세트의 사람 검토 기록.** 사용자가 전한 내용(검토자 두 명이 함께 검토, 라벨 변경 0, 제외 0, 12월 21일)을 그대로 `docs/progress.md`에 적었습니다. 검토자별 판정 기록이 없어 일치도는 계산하지 않았습니다. 세트 파일과 수치는 바꾸지 않았습니다 (이 사본에는 세트 파일이 없음).
7. **예상 시간.** 12월 21일에 실제로 걸린 시간으로 고쳤습니다: D 공격 3라운드 92분(멈춤 임계값이 낮아 예전 33분보다 김), 겹친 가드 공격 117분, Qwen3-4B → D 공격 27분, 시연 조건 5분쯤, B 계열 체인 9분, D 계열 체인 45분에서 49분. 학습 시간은 시드 0의 기록입니다 (D 6.2시간, D-요청 제거 5.9시간, Q-헤드는 같은 데이터의 D-요청 제거(대조쌍 제외) 5.5시간을 빌림). Q-헤드의 학습 시간은 재 본 적이 없는 값이라 가장 불확실합니다.
"""


def statuses(state: Path) -> dict[str, str]:
    out = {}
    for path in (state / "status").glob("*.*"):
        out[path.stem] = path.suffix[1:]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", required=True, help="the pinned work folder the queue runs in")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--state", default=str(Path.home() / "pi-guard/runs/prof-followups/queue"))
    parser.add_argument("--out", default=str(Path.home() / "pi-guard/runs/prof-followups/STATUS.md"))
    parser.add_argument("--start", help="when the waiting jobs can start, 'YYYY-MM-DD HH:MM' (default: now)")
    parser.add_argument("--running", action="append", default=[], help="a job that is running now (counts as finished at --start)")
    parser.add_argument("--first-commit", default="0ec41c7", help="the commit the jobs before the re-plan ran at")
    parser.add_argument("--note", action="append", default=[], help="a line for the 'at launch' section")
    args = parser.parse_args(argv)
    rows = make_jobs.jobs()
    now = datetime.now().replace(second=0, microsecond=0)
    start = datetime.strptime(args.start, "%Y-%m-%d %H:%M") if args.start else now
    status = statuses(Path(args.state))
    finished = {j for j, st in status.items() if st == "ok"} | set(args.running)
    plan = schedule(rows, start, finished)
    by_id = {r[0]: r for r in rows}
    work = args.dir.rstrip("/")
    base = work.rsplit("/", 1)[0]

    def row_line(job_id: str) -> str:
        r = by_id[job_id]
        what, where = r[9]
        s0, e, w = plan[job_id]
        return (f"| `{job_id}` | {what} | {r[5]} | {s0:%m-%d %H:%M} → **{e:%m-%d %H:%M}** | GPU {w} | "
                f"{'' if r[6] == '-' else f'`{r[6]}`'} | `{where}` |")

    head = ["| 작업 id | 무엇 | 예상 (분) | 예상 시작 → 끝 | 카드 | 앞 작업 | 결과 위치 |", "| --- | --- | ---: | --- | --- | --- | --- |"]
    ordered = sorted(plan, key=lambda j: (plan[j][1], plan[j][0]))
    before = [j for j in ordered if plan[j][1] <= DEADLINE]
    after = [j for j in ordered if plan[j][1] > DEADLINE]
    running_at_deadline = [j for j in after if plan[j][0] < DEADLINE]
    end = max((e for _, e, _ in plan.values()), default=start)
    gated = [r for r in rows if str(r[6]).startswith("file:")]
    done_rows = [r for r in rows if status.get(r[0]) == "ok" or r[0] in args.running]
    lines = [
        "# 교수님 피드백 후속 실험 큐: 상태",
        "",
        f"쓴 때: {now:%Y-%m-%d %H:%M} (GPU PC 시각, KST). 처음 올린 때는 2026-12-21 17:18이고, 같은 날 저녁에 순서를 다시 짰습니다. "
        "이 파일은 다시 짤 때 쓴 것이고, 지금 상태는 아래 \"진행 확인\"의 명령이나 `summary.md`의 \"큐 상태\" 표로 봅니다.",
        "",
        "## 한눈에",
        "",
        f"- **12월 22일 13:00에 가져갈 파일: `~/pi-guard/runs/prof-followups/summary.md` 하나.** 작업이 끝날 때마다 다시 써지고, 표마다 어느 시드와 어느 임계값인지 적혀 있습니다. "
        "노트북에서: `scripts/remote/gpu.ps1 fetch -Path runs/prof-followups/summary.md` (또는 `fetch -Path runs/prof-followups`).",
        f"- 고정한 커밋: `{args.commit}` (브랜치 `prof-followups`, 노트북 저장소에 있고 push하지 않음). 다시 짜기 전의 작업은 `{args.first_commit}`에서 돌았습니다.",
        f"- 큐가 읽는 코드: `{work}` (git 정보는 `{base}/repo`). `~/pi-guard`와 `~/wt-*`는 큐가 읽지 않습니다. **`~/pf-pinned-*` 폴더는 큐가 끝날 때까지 고치거나 지우지 마세요.**",
        "- 큐 상태 폴더: `~/pi-guard/runs/prof-followups/queue/` (`jobs.tsv`, `status/`, `log/`, `events.tsv`)",
        "- tmux 세션: `pf2-q0`(GPU 0), `pf2-q1`(GPU 1). 앞선 세션 `pf-q0`, `pf-q1`은 돌던 작업을 마치고 스스로 끝납니다.",
        f"- 예상: 13:00까지 끝나는 작업 {len(before)}개, 넘기는 작업 {len(after)}개 (그중 13:00에 돌고 있을 것 {len(running_at_deadline)}개). "
        f"두 카드가 계속 비어 있으면 전체는 **{end:%Y-%m-%d %H:%M}쯤** 끝납니다.",
        "",
        "## 12월 21일 저녁의 재편성",
        "",
        REPLAN,
        "## 쓸 때의 상황",
        "",
    ]
    lines += [f"- {note}" for note in args.note] or ["- (기록 없음)"]
    lines += [
        "",
        "## 13:00까지 끝날 것 (예상 종료 시각 순)",
        "",
        "두 카드가 비어 있고 아무것도 실패하지 않을 때의 계산입니다. 끝이 12:00 이후인 작업은 예상이 조금만 어긋나도 13:00을 넘길 수 있습니다.",
        "",
        *head, *[row_line(j) for j in before],
        "",
        "## 13:00을 넘길 것",
        "",
        *head, *[row_line(j) for j in after],
        "",
        "## 파일이 오면 시작하는 작업 (시각을 알 수 없음)",
        "",
        "| 작업 id | 무엇 | 기다리는 파일 | 예상 (분) |", "| --- | --- | --- | ---: |",
        *[f"| `{r[0]}` | {r[9][0]} | `{r[6][5:]}` | {r[5]} |" for r in gated],
        "",
        "## 이미 끝났거나 다시 짤 때 돌고 있던 작업",
        "",
        "| 작업 id | 무엇 | 상태 | 결과 위치 |", "| --- | --- | --- | --- |",
        *[f"| `{r[0]}` | {r[9][0]} | {'돌고 있었음' if r[0] in args.running else '끝남'} | `{r[9][1]}` |" for r in done_rows],
        "",
        "CPU 재집계(각 탐지기의 자기 임계값으로 다시 센 공격 성공률, 저장된 예측으로 본 겹친 가드)는 따로 작업이 아니라 수집 스크립트가 매번 다시 계산합니다 "
        "(`recount/attacks.md`, `combined/<이름>/<규칙>/`).",
        "",
        "## 하지 못한 것과 올리지 않은 것",
        "",
        NOT_DONE,
        "## 진행 확인",
        "",
        "```bash",
        "# 노트북에서 (PowerShell):",
        "scripts/remote/gpu.ps1 bash -Script 'bash ~/pi-guard/runs/prof-followups/progress.sh'",
        "# GPU PC에서:",
        "bash ~/pi-guard/runs/prof-followups/progress.sh          # 작업별 상태, 작업자, GPU, 최근 사건",
        "tail -n 30 ~/pi-guard/runs/prof-followups/queue/log/<작업 id>.log   # 한 작업의 출력",
        "cat ~/pi-guard/runs/prof-followups/summary.md            # 끝난 것까지의 표",
        "```",
        "",
        "결과를 손으로 다시 모으려면:",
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
        "순서를 바꾸려면 `queue/jobs.tsv`의 둘째 열(순위)을 고칩니다. 실행기는 작업을 고를 때마다 목록을 다시 읽습니다. "
        "멈추려면 `touch ~/pi-guard/runs/prof-followups/queue/STOP` (돌던 작업이 끝난 뒤 작업자가 나감).",
        "",
        "## 다시 짤 때 내린 판단",
        "",
        REPLAN_JUDGEMENTS,
        "## 처음 올릴 때 내린 판단 (그대로 유효)",
        "",
        JUDGEMENTS,
        "## 다음 세션이 할 일",
        "",
        "1. 위의 진행 확인 명령으로 상태를 보고, `failed`와 `skipped`의 이유를 `queue/log/<id>.log`에서 읽습니다.",
        "2. `summary.md`의 수치를 `docs/progress.md`와 보고서로 옮깁니다 (progress에는 무엇을 올렸는지만 있음: 작업 기록 69, 70번).",
        "3. `lab` 계정의 파일이 아직 오지 않았으면 위 \"하지 못한 것\"의 방법으로 넣습니다.",
        "4. 시험 실행이 남긴 것: `runs/pfsmoke-*`, `runs/prof-followups/_smoke/`, `data/processed/redteam-pfsmoke-*`, `~/pf-dev*`, `~/pf-smoke`, `~/wt-prof`. "
        "작은 크기의 시험 결과이고 표에 들어가지 않습니다. 지워도 되지만 이 세션은 지우지 않았습니다.",
        "",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}; before the deadline: {len(before)}, after: {len(after)}, estimated end {end:%Y-%m-%d %H:%M}")
    for j in ordered:
        s0, e, w = plan[j]
        print(f"  {'<=13:00' if e <= DEADLINE else '  after'}  gpu{w}  {s0:%m-%d %H:%M} -> {e:%m-%d %H:%M}  {j}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

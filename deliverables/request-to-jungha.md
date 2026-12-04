# 정하형께 보낼 요청서 (2026-12-04)

현황 (12월 4일 저녁): 1절 2번 시연 기록은 정하형이 main에 올려 줘서(059310b) 대시보드 시연 탭에 넣었고, 시연 대본도 실제 장면에 맞췄습니다. 나머지 요청은 그대로입니다.

## 1. 카톡으로 보낼 짧은 메시지

> 형 고생 많았어! 형이 올린 거 다 받아서 이어서 하고 있어.
> 대시보드(결과 요약 + 두 창 시연 재생), README 트랙 R 정리, 발표 PPT 5장이랑 보고서 초안까지 만들었어. 대시보드 코드랑 자료(`deliverables/` 폴더)는 GitHub `SungHyunC/dashboard-and-docs` 브랜치에 올려 놨어. main에는 아직 안 합쳤어.
> 마무리하려면 아래 것들이 필요해. 1~4번만 먼저 주면 돼. 나머지는 시간 날 때 줘.
>
> 1. 팀명은 "문지기"로 넣었고, 제목은 조교님 피드백대로 "LLM 에이전트 환경에서 간접 프롬프트 인젝션 탐지"로 바꿨어 (PPT도 피드백대로 다시 짰어). 괜찮은지 봐 주고, 형 학번이랑 보고서에 쓸 학과 표기, 발표일·제출 마감·발표 시간도 알려 줘.
> 2. 시연 기록 `runs/demo-agent-v1`, `runs/demo-agent-v1-worstcase` 폴더 (JSON이라 작아. 모델 가중치는 필요 없어)
> 3. 최종 표·그림 `runs/final/tables.md`, `runs/final/figures/` (PPT·보고서 수치 맞춰 보려고)
> 4. PPT에 적은 역할 문구 괜찮은지 봐 줘 (아래 2번)
> 5. 발표 날 라이브 시연을 하려면 GPU PC를 형이 원격으로 켜 줄 수 있는지, 아니면 내가 접속할 방법이 있는지
> 6. 시간 되면 `runs/track-r/eval-B/review_attacks.csv`. 평가쪽 공격 50건 사람 확인은 내가 할게
>
> 압축 명령은 같이 보낸 파일에 적어 놨어. 중국에서 무리하지는 마!

## 2. PPT·보고서에 넣은 팀 정보 (확인 부탁)

| 항목 | 지금 넣은 내용 | 확인할 것 |
| --- | --- | --- |
| 팀명 | 문지기 | 괜찮은지 (다른 후보: 창과 방패, 검문소) |
| 프로젝트 제목 | LLM 에이전트 환경에서 간접 프롬프트 인젝션 탐지 (12월 4일 조교 피드백으로 바꿈) | 괜찮은지 |
| 팀장 | 김성현 | 확정 |
| 김성현 역할 | 프로젝트 총괄, 결과 분석·검토, 시연 대시보드, 발표 자료·보고서 | 문구 |
| 김정하 역할 | 문제 정의·실험 설계, 데이터·학습·평가 파이프라인, 공격 모델 실험, 에이전트 시연 구현 | 문구 |
| 김건호 역할 | 【역할】 | 건호에게 직접 받음 |
| 학번 | 【학번】 (세 명) | 형 학번 (건호 학번은 건호에게) |
| 소속 | 고려대학교 【학과】 | 학과 |
| 발표 | 미정 | 발표일, 제출 마감, 발표 시간(분), 채점 방식 공지가 있었는지 |

## 3. 받을 파일과 꺼내는 방법

GPU PC의 WSL에서 아래를 돌리면 하나로 묶입니다. 시연은 `demo-agent` 브랜치에서 돌렸으므로 기록이 `~/pi-guard/runs`가 아니라 worktree 쪽(`~/wt-demo-agent/runs` 등)에 있을 수 있습니다. 먼저 위치를 찾습니다.

```bash
find ~ -maxdepth 4 -type d \( -name 'demo-agent-v1*' -o -name final -o -name eval-B \) -path '*runs*' 2>/dev/null
```

찾은 `runs/`의 부모 폴더에서 묶습니다 (모델 가중치는 빼고).

```bash
cd ~/pi-guard   # 위에서 찾은 위치로
tar czf ~/handoff-1204.tgz \
  --exclude='*.safetensors' --exclude='*.bin' --exclude='*.pt' --exclude='*.pth' \
  runs/demo-agent-v1 runs/demo-agent-v1-worstcase \
  runs/final/tables.md runs/final/figures \
  runs/track-r/eval-B/review_attacks.csv
ls -lh ~/handoff-1204.tgz
```

노트북에서는 `scripts/remote/gpu.ps1 fetch -Path runs/demo-agent-v1`처럼 폴더마다 가져와도 됩니다 (가중치 제외). 받은 뒤 제가 할 일은 다음과 같습니다.

| 받을 것 | 쓰는 곳 | 받은 뒤 할 일 |
| --- | --- | --- |
| `runs/demo-agent-v1`, `runs/demo-agent-v1-worstcase` | 대시보드 시연 탭 (두 창 재생), 발표 시연 | 반영함 (12월 4일): 대시보드 시연 탭, 시연 대본 |
| `runs/final/tables.md`, `runs/final/figures/` | PPT·보고서 수치 대조, 공식 그림 | 수치가 README와 다른 곳이 있으면 형에게 다시 확인 |
| `runs/track-r/eval-B/review_attacks.csv` | 트랙 R에 남은 사람 유효성 확인 (평가쪽 성공 공격 50건) | 확인 결과를 시트에 적어 형에게 보냄 |

## 4. 라이브 시연 (선택)

`demo.live`는 GPU PC에서만 돌아갑니다 (assistant, B, D를 한 카드에 올려 약 19 GB). 발표 날 쓰려면 둘 중 하나가 필요합니다.

- 형이 원격으로 `bash scripts/remote/demo_live_start.sh <gpu>`를 켜 두고, 제가 터널(`scripts/remote/demo_tunnel.ps1`)로 접속
- 제가 GPU PC에 접속할 수 있게 접속 정보를 받음 (지금 제 맥에는 `gpu-pc` 설정이 없습니다)

둘 다 어려우면 녹화 기록을 대시보드로 재생하는 것으로 대신합니다. 시연 기록은 받아서 대시보드에 넣었습니다.

## 5. 있으면 좋은 것 (시간 날 때)

| 요청 | 이유 |
| --- | --- |
| 대조쌍 중 잠정 제외한 9쌍의 파일 위치 | progress의 남은 사람 확인. 제가 봐도 되면 보겠습니다 |
| B와 D-요청 제거의 검증 세트·AgentDojo·tau-bench 예측 파일(`runs/<run_id>/preds/`)과 해당 세트 | "B로 먼저 거르고 애매한 것만 D로" 두 단계 가드의 지연·오탐을 추정해 보려는 것. 임계값은 검증 세트에서만 정하고 평가 세트는 보고에만 씁니다 |
| 테스트 F1 0.9832가 최종 제출 수치가 맞는지 | 보고서 부록에 쓰는 수치라서 한 번 더 확인 (PPT와 보고서 본문에서는 조교 피드백대로 챌린지 점수를 뺌) |
| GPU가 비면 시연 에피소드를 D에 `--policy redact`로 한 번 더 (`uv run python -m demo.run --run-id demo-agent-v1 --condition D-redact --guard configs/demo/guard-D.yaml --policy redact`) | 가드의 대가(공격 에피소드 작업 성공 26 → 5)가 지목한 문장만 빼는 방식에서 얼마나 돌아오는지, 대신 공격 성공이 늘어나는지를 40개 에피소드로 봄. 발표 질문 "정상 작업도 막지 않나"에 답할 수 있음 |

## 6. 지금까지 한 것 (형이 볼 것)

- `demo.dashboard`: 결과 요약(핵심 수치, 그래프), 두 창 시연 재생, 결과 표를 한 HTML 파일로. 수치는 `configs/demo/dashboard.yaml`에 README·progress에서 옮겼고 출처를 적음. 시연 기록이 없으면 장면을 싣지 않음
- README 3절: 트랙 R 최종 결과(83.5% → 11.5% → 2.0%, 재학습 비용 표)로 정리, progress 64번
- 발표 PPT 5장, 보고서 초안(양식 맞춤), 시연 대본. PPT 표지와 보고서 첫 쪽에 팀장 김성현, 팀명, 프로젝트 제목을 넣음
- 대시보드 시연 탭을 시연 기록으로 채우고, 시연 대본을 실제 장면에 맞춤 (12월 4일 저녁)
- 조교 피드백 반영 (12월 4일): 제목 변경, 챌린지 점수 삭제, 2장에 직접·간접 인젝션 그림, 3장에 구조도·백본·학습 방법, 결과는 표·그래프와 세 줄 요약(효과와 대가)
- 테스트: 노트북에서 1048 통과, 26 건너뜀
- GitHub `SungHyunC/dashboard-and-docs` 브랜치에 올림 (main에는 아직 안 합침). 자료는 `deliverables/`, 설명은 `deliverables/README.md`

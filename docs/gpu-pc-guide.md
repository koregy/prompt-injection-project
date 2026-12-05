# GPU PC에서 작업하기

프로젝트의 모든 파일(코드, 데이터, 실행 결과, 학습된 가중치)은 GPU PC의 WSL(Ubuntu) 안 `~/pi-guard` 한 폴더에 있습니다 (2026년 12월 4\~5일에 모음. 학교 공유 서버 a100에 있던 결과도 포함). 노트북과 GitHub에는 코드와 문서만 있고 가중치와 데이터는 없습니다.

작업을 시작하기 전에 저장소 맨 위의 `CLAUDE.md`를 읽어 주세요. 특히 "반드시 지킬 데이터 규칙"(S-Labs test의 라벨과 예측을 보지 않는다, 평가 전용 데이터를 학습이나 임계값에 쓰지 않는다)은 이 프로젝트의 결과가 유효하기 위한 조건입니다.

## 접속

GPU PC의 Windows 계정 `agent`로 SSH 접속한 뒤 WSL로 들어갑니다. 이 Ubuntu는 `agent` 계정에만 등록돼 있어서 다른 계정(`lab`)에서는 이 폴더가 보이지 않습니다. `lab` 계정에는 따로 Ubuntu와 프로젝트 사본이 있고, 12월 5일 이후의 결과(리뷰 후속, `docs/progress.md` 68번)는 그쪽에 있습니다. `lab` 계정에서는 등록된 키로 이 계정에 SSH 접속해 필요한 경로를 가져갑니다.

```
ssh agent@<GPU PC의 Tailscale 주소>     # Tailscale 주소. 같은 Tailscale 네트워크에 들어와 있어야 함
wsl                         # Ubuntu로 들어감 (사용자는 root, 홈은 /root)
cd ~/pi-guard
```

접속하려면 두 가지가 필요합니다: GPU PC가 있는 Tailscale 네트워크의 접근 권한, 그리고 본인 공개 키가 `C:\Users\agent\.ssh\authorized_keys`에 등록돼 있을 것. 둘 다 장비 관리자에게 요청합니다.

## 폴더

| 위치 | 내용 |
| --- | --- |
| `~/pi-guard/` | 저장소. 구조는 `CLAUDE.md`의 "저장소 구조"와 `README.md`에 있음 |
| `~/pi-guard/data/raw/` | 내려받은 원본 데이터 |
| `~/pi-guard/data/processed/` | 공통 형식으로 바꾼 데이터. 세트마다 폴더 하나 |
| `~/pi-guard/runs/<run_id>/` | 실행 하나의 설정, 기록, 예측, 가중치 |
| `~/pi-guard/runs/_conflicts/<출처>/` | 모을 때 같은 경로에 내용이 달랐던 파일의 다른 쪽 사본 |
| `~/pi-guard/logs/` | 실행 로그. a100에서 돌린 실행의 로그는 `logs/a100/` |
| `~/.cache/huggingface/` | 내려받은 바탕 모델 (Qwen3.5-4B, ModernBERT-large 등) |

`data/`, `runs/`(시연 기록 두 개 제외), `logs/`는 git에 없습니다. 이 폴더들은 이 장비에만 있으므로 지우면 되돌릴 수 없습니다.

`~/wt-*` 폴더는 예전 작업 폴더입니다. 내용은 모두 `~/pi-guard`에 있으므로 새 작업에는 쓰지 않습니다. `~/flyguard`, `~/flyguard-tt`는 이 프로젝트의 것이 아닙니다.

## 학습된 가중치

모두 `~/pi-guard/runs/` 아래에 있습니다. 인코더는 `model/`, Qwen3.5-4B의 LoRA는 `adapter/` 폴더입니다. 가드 설정 파일(`configs/guard/*.yaml`, `configs/demo/guard-*.yaml`)이 이 경로를 가리킵니다.

| 모델 | 폴더 |
| --- | --- |
| A (ModernBERT-large, S-Labs만) | `A-modernbert-large-lr2e-5-seed0`, `-seed1`, `-seed2` |
| DeBERTa-v3-large (제출 모델 구성원) | `S3-deberta-v3-large-lr2e-5-seed0`, `-seed1` |
| D-기본 (제출 모델 구성원) | `D-basic-qwen3.5-4b-seed0` |
| B (확장 데이터) | `B-modernbert-large-lr5e-5-seed0` |
| D-요청 제거 | `D-noreq-qwen3.5-4b-seed0`, `-seed1` |
| D (요청을 읽음) | `D-qwen3.5-4b-seed0`, `-seed1` |
| B-적대 (트랙 R 1차) | `B-adv-modernbert-large-lr1e-5-seed0` |
| B-적대2 (트랙 R 2차, 최종) | `B-adv2-modernbert-large-lr1e-5-seed0` |

형식·백본 비교(`Q-head-*`, `A-decision-*`), 대조쌍을 뺀 대조군(`*-nocontrast-*`), 적은 데이터 실험(`LD-*`)의 가중치도 같은 곳에 있습니다.

## 적대 학습 데이터 (트랙 R)

| 폴더 | 내용 |
| --- | --- |
| `data/processed/redteam-B/` | B를 공격해 만든 1차 세트. `train.jsonl`(공격 800 + 어려운 정상 812), `validation.jsonl`, `eval.jsonl` |
| `data/processed/redteam-B-robust/` | B-적대를 공격해 만든 2차 세트. `train.jsonl`, `eval.jsonl` |
| `data/processed/redteam-B-robust2/` | B-적대2를 공격한 평가 세트. `eval.jsonl`만 있음 |

각 폴더의 `eval*.jsonl`은 평가 전용입니다.

## 실행

```bash
cd ~/pi-guard
uv sync --extra gpu          # 환경 맞추기 (torch 2.7.1 cu118 고정, 버전을 올리지 않음)
uv run pytest -q             # 전체 테스트
nvidia-smi; tmux ls          # 다른 작업이 도는지 먼저 확인
```

- GPU는 RTX 4500 Ada 24GB 두 장입니다. 작업 하나에 한 장만 씁니다: `CUDA_VISIBLE_DEVICES=0 uv run python -m ...`
- 긴 작업은 tmux로 띄우고 로그를 `logs/`에 남깁니다.
- 다른 사람의 작업이 들어올 수 있는 공유 장비입니다. 남의 tmux 세션과 프로세스는 건드리지 않습니다.
- 단계별 명령은 `README.md`의 명령 표에, 지금까지 한 일과 수치는 `docs/progress.md`에 있습니다.

## git

`~/pi-guard`의 `origin`은 노트북에서 보낸 번들 파일입니다. GitHub 저장소는 `github`이라는 이름으로 등록돼 있습니다.

```bash
git fetch github
git switch -c <작업 브랜치>
git push github <작업 브랜치>     # 본인 GitHub 계정의 인증이 필요함
```

주의: 노트북에서 `scripts/remote/gpu.ps1 sync`를 실행하면 `~/pi-guard`에서 그때 열려 있는 브랜치가 노트북의 main으로 강제로 맞춰집니다 (`git reset --hard`). 커밋하지 않은 변경은 사라지고, 열려 있던 브랜치도 main을 가리키게 됩니다. 누군가 이 폴더에서 직접 작업하는 동안에는 노트북에서 그 명령을 쓰지 않습니다. 코드는 GitHub을 거쳐 주고받습니다.

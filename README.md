# 프롬프트 인젝션 판별: 챌린지 점수는 agent 하니스에서도 통하는가

[S-Labs 프롬프트 인젝션 데이터셋](https://huggingface.co/datasets/S-Labs/prompt-injection-dataset)으로 정상/비정상 prompt 판별기를 만들고, 같은 판별기를 agent의 **도구 출력**에 적용했을 때 무엇이 무너지고 무엇이 고치는지 측정한 프로젝트입니다.

- **챌린지**: S-Labs test F1 0.9832 (DeBERTa-v3-large 두 시드 + Qwen3.5-4B LoRA decision model의 앙상블)
- **확장 실험**: 챌린지에서 F1 0.99를 내는 판별기가 AgentDojo 도구 출력에서는 오탐률 1% 기준으로 인젝션의 16%만 잡습니다. 두 가지 처방(agent 형태의 학습 데이터, 사용자 요청 조건부 입력)의 효과를 조건별로 나눠 봤습니다.
- **산출물**: agent 하니스에 끼워 쓰는 가드 모듈(`guard/`), 채점 코드 하나(`eval/`), 조건 비교표와 그림을 다시 만드는 스크립트

## 주요 결과

모든 수치의 출처와 구간, 단서는 [`docs/progress.md`](docs/progress.md)에 있습니다. 따로 적지 않은 수치는 시드 하나의 결과입니다.

| 질문 | 결과 |
| --- | --- |
| 챌린지 점수 | 제출 모델의 S-Labs test F1 **0.9832** (95% 구간 0.9778\~0.9885). 기준선 A는 0.9759. 임계값(0.49)은 채점 전에 고정했고 test는 한 번만 채점 |
| 챌린지 판별기를 도구 출력에 그대로 쓰면 | 기준선 A는 AgentDojo에서 오탐률 1% 기준 탐지율 15.7%. S-Labs validation의 임계값을 옮기면 정상 도구 출력의 59.4%를 막음 |
| 창 단위로 잘라 검사하면 | 다시 학습하지 않고 탐지율 15.7% → 60.4%. 오탐은 그대로 |
| agent 형태의 데이터로 학습하면 | 같은 인코더(B)의 도구 출력 오탐이 사라짐 (삽입 평가 세트 70.8% → 0.5%, AgentDojo 59.4% → 0%). 4B 모델(D-요청 제거)은 AgentDojo에서 탐지율 99.7%, 오탐률 1.4% |
| 사용자 요청을 함께 읽히면 | D는 내용이 같고 요청만 다른 대조쌍 48쌍을 모두 맞히고, 요청을 빼면 맞히지 못함. 대신 tau-bench에서 정상 출력의 오탐이 늘어남 (43.1%, 요청을 비우면 0%). 시드를 바꾸면 크기가 달라짐 (쌍 정확도 79\~88%, 오탐 14\~19%) |
| 학습 없는 4B 모델과 비교하면 | agent 벤치마크의 순위는 비슷함 (AgentDojo AUROC 0.98\~0.99 대 0.996). 학습이 주는 것은 옮겨 쓸 수 있는 임계값과 요청 읽기 |

## 가드 모듈

사용자 입력과 도구 출력을 같은 `check` 하나로 검사합니다. 평가도 이 경로를 그대로 거치므로, 보고된 점수는 배포되는 코드의 점수입니다.

```python
from guard import Guard

guard = Guard.from_yaml("configs/guard.example.yaml")
result = guard.check(user_request, "tool_output", tool_text)
if not result.passed:   # "block" 또는 "review"
    ...
```

- **판정**: `pass`, `block`, `review`. 임계값은 검사 지점(`user_input`, `tool_output`)마다 따로 둡니다.
- **Fail-closed**: 잘못된 입력, 백엔드 오류, 시간 초과에서 예외를 던지지 않고 `review`를 돌려줍니다. 유효한 점수가 없으면 `pass`가 나오지 않습니다.
- **창 단위 검사**: 긴 내용은 겹치는 창으로 나눠 채점하고 최댓값을 점수로 씁니다. 길이 초과 입력은 잘라내지 않습니다.
- **백엔드**: `dummy`(모델 없이 배선 확인용), `encoder`(분류 head를 붙인 인코더), `decision`(선택지 토큰의 로짓을 읽는 causal LM). 설정 항목은 [`configs/guard.example.yaml`](configs/guard.example.yaml)에 설명돼 있습니다.

## 비교 조건

| 조건 | 모델 | 학습 데이터 | 사용자 요청 | 역할 |
| --- | --- | --- | --- | --- |
| A | ModernBERT-large 분류기 | S-Labs | 없음 | 챌린지 기준점 |
| A-창 | A와 같은 모델 (재학습 없음) | S-Labs | 없음 | 창 단위 검사만으로 회복되는 만큼 |
| B | ModernBERT-large 분류기 | S-Labs + 확장 데이터 | 없음 | 데이터 확장의 효과 |
| D-기본 | Qwen3.5-4B + LoRA decision model | S-Labs | 없음 | 모델을 바꾼 효과 |
| D-요청 제거 | Qwen3.5-4B + LoRA decision model | S-Labs + 확장 데이터 | 없음 | 요청 효과의 대조군 |
| D | Qwen3.5-4B + LoRA decision model | S-Labs + 확장 데이터 | 있음 | 두 처방을 모두 적용 |
| C | 공개 decision model (d3-mini) | 학습 없음 | 있음 | 인젝션 특화 학습의 효과 |
| 판정자 | Qwen3.5-4B | 학습 없음 | 있음 | 지연시간 비교 기준 |

확장 데이터는 S-Labs 공격 문장을 합성 도구 출력(JSON, YAML, Python 표현식, 일반 텍스트)에 심은 세트, 요청만 다른 대조쌍, Nemotron agentic 인젝션 데이터입니다. 평가는 S-Labs test, S-Labs 삽입 평가 세트, AgentDojo, tau-bench에서 하고, 요청 읽기는 대조쌍 평가 세트로 따로 봅니다.

## 저장소 구조

```
guard/      가드 모듈 (check, 창 나누기, 백엔드, 프롬프트)
train/      학습 코드 (인코더, LoRA decision model, 교차검증, 가중치 보간)
eval/       채점 코드와 test 잠금, test 채점 기록
dataprep/   데이터를 공통 형식으로 바꾸고 중복을 검사하는 코드, 삽입 합성
configs/    조건별 학습·가드·평가 설정
scripts/    내려받기, 점검, 표와 그림 생성. remote/는 GPU 장비용
tests/      단위 테스트
docs/       계획서(버전별)와 진행 기록
```

`data/`, `runs/`, 모델 가중치는 저장소에 없습니다.

## 실행

패키지 관리는 [uv](https://docs.astral.sh/uv/)를 씁니다. Python 3.11 이상이 필요합니다.

```bash
uv sync                 # 데이터 변환, 채점, 테스트 (torch 없이 동작)
uv sync --extra gpu     # 학습과 모델 추론 (Linux, torch 2.7.1 cu118)
uv run pytest
```

데이터 준비부터 채점까지의 흐름입니다. 조건 A를 예로 들었습니다.

```bash
# 1. 내려받기와 공통 형식 변환
uv run python scripts/download_slabs.py data/raw/s-labs
uv run python -I scripts/prepare_slabs.py data/raw/s-labs data/processed/s-labs

# 2. 학습
uv run python -m train.encoder --config configs/train/A.yaml

# 3. 가드를 거쳐 예측 쓰기 -> runs/<run_id>/preds/<set>__<split>.jsonl
uv run python -m guard.batch --config configs/guard/A.yaml \
    --input data/processed/s-labs/validation.jsonl --run-id <run_id>

# 4. 채점
uv run python -m eval.score \
    --data data/processed/s-labs/validation.jsonl \
    --preds runs/<run_id>/preds/s-labs__validation.jsonl \
    --out runs/<run_id>/reports/s-labs__validation.json
```

Decision model은 `uv run python -m train.decision --config configs/train/D.yaml`로 학습합니다. 최종 비교표와 그림은 기존 리포트에서 `scripts/final_tables.py`, `scripts/final_figures.py`로 다시 만듭니다.

## 데이터 규칙

결과를 믿을 수 있게 하려고 지킨 규칙입니다. 전체 목록은 [`CLAUDE.md`](CLAUDE.md)에 있습니다.

- S-Labs test의 라벨과 예측은 탐색, 디버깅, 오류 분석에 쓰지 않습니다. 설정을 확정한 조건만 한 번 채점하고, 기록이 [`eval/test_scoring_log.jsonl`](eval/test_scoring_log.jsonl)에 남습니다. 같은 설정은 다시 채점되지 않습니다 (`eval/lock.py`).
- 평가 전용 세트(S-Labs test, AgentDojo, tau-bench, 대조쌍 평가 세트 등)는 학습, 임계값 조정, 프롬프트 조정에 쓰지 않습니다.
- S-Labs validation의 116건은 test와 겹칩니다. train과 validation을 합쳐 학습할 때는 뺍니다.
- 외부 데이터는 S-Labs validation, test와의 중복을 검사한 뒤 더합니다.
- 지표를 계산하는 코드는 `eval/` 하나뿐입니다.

## 문서

- [`docs/prompt-injection-project-plan-v12.md`](docs/prompt-injection-project-plan-v12.md): 최신 계획서. 동기, 기존 기법의 한계, 실험 설계, 참고 자료
- [`docs/progress.md`](docs/progress.md): 실제로 한 일과 나온 수치, 결정 사항, 아직 확인되지 않은 것

## 한계

- 대부분의 조건이 시드 하나의 결과이고, 시드를 바꾸면 D의 오탐과 쌍 정확도가 크게 달라졌습니다.
- 평가한 공격은 고정된 문장입니다. 탐지기를 보며 공격을 고치는 적응형 공격 실험(트랙 R)과 LoRA 가중치 보간(트랙 W)은 진행 중입니다.
- AgentDojo의 정상 문서는 서로 많이 겹칩니다 (636건 중 서로 다른 문서 134개). 문서 단위 통계를 함께 봐야 합니다.

# 발표·제출 자료

LLM 에이전트의 도구 출력에 숨은 프롬프트 인젝션을 탐지하는 프로젝트의 발표 PPT, 보고서, 대시보드, 시연 대본입니다. 수치는 모두 저장소의 `README.md`와 `docs/progress.md`에서 옮겼습니다. 마지막 갱신: 2026년 12월 4일.

- 팀명: 문지기 (팀장 김성현, 팀원 김정하, 김건호)
- 제목: LLM 에이전트 환경에서 간접 프롬프트 인젝션 탐지 (12월 4일 조교 피드백으로 바꿈)

## 파일

| 파일 | 내용 |
| --- | --- |
| `presentation.pptx` | 발표 PPT 5장: ① 표지·팀 구성 ② 문제 정의와 해결(직접·간접 인젝션 그림) ③ 구조도·백본 모델·학습 방법 ④ 탐지 성능(표, 그래프) ⑤ 공격 모델과 실제 에이전트 결과(그래프, 표). 장마다 발표자 노트가 있음. 글꼴은 맑은 고딕 |
| `presentation.pdf` | PPT 미리보기. 맥의 LibreOffice로 바꾼 것이라 맑은 고딕 대신 AppleGothic이 들어가 글자 간격이 조금 다름 |
| `report.docx` | 보고서. 수업 양식(HY신명조, [표]·[그림] 캡션)을 따름. 본문은 간접 인젝션 문제 정의에서 시작하고, S-Labs 챌린지 후보 비교와 제출 결과는 부록. 16쪽, 표 13개, 그림 5개 |
| `report.pdf` | 보고서 미리보기. 대체 글꼴이라 한글 굵은 글씨가 굵게 나오지 않음 |
| `dashboard.html` | 발표용 대시보드(`demo.dashboard`). 결과 요약, 시연 탭(실제 agent 기록과 대역 agent 기록의 두 창 재생), 결과 표. 주소 끝에 `#demo`를 붙이면 시연 탭이 바로 열림 |
| `demo-script.md` | 시연 대본(약 2분 30초), 라이브 시연 순서, 예상 질문 |
| `request-to-jungha.md` | 정하에게 요청할 것: 최종 표·그림, 팀 정보 확인 (시연 기록은 12월 4일에 받음) |
| `project-review-2026-12-03.pdf` | 프로젝트 검토: 단계마다 근거, 모델을 고른 이유, 더 해 볼 만한 것 |
| `src/` | PPT(`src/ppt/`)와 보고서(`src/report/`)를 만드는 스크립트 |

PDF로 제출해야 하면 PowerPoint와 Word에서 다시 PDF로 저장합니다.

## 조교 피드백 반영 (12월 4일)

- 제목을 방법 대신 문제로: "LLM 에이전트 환경에서 간접 프롬프트 인젝션 탐지". PPT, 보고서 첫 쪽, 대시보드 머리말에 넣음
- 챌린지 점수(S-Labs F1)는 PPT에서 모두 뺌. 대시보드 첫 화면의 챌린지 칸은 AgentDojo 탐지율로 바꿈. 대시보드 결과 표 탭과 보고서 부록에는 남아 있음
- 보고서 본문도 문제 정의 중심으로 다시 씀: 서론에 직접·간접 인젝션의 정의와 비교 그림([그림1]), 2.1절에 직접 인젝션 데이터와 도구 출력의 차이([표1]), 5.3.6절에 방법별 효과와 대가([표12]). 챌린지 후보 비교와 제출 결과는 부록으로 옮김
- 2장: 직접·간접 인젝션 비교 그림과 정의, 왜 문제인지, 우리의 해결 세 가지
- 3장: 탐지 모델이 도구 출력을 먼저 검사하는 구조도, 백본 모델 두 개와 고른 이유, 학습 방법 세 가지
- 4·5장: 결과는 표와 그래프로 보이고, 설명은 무엇이 좋아졌고 무엇을 대가로 치렀는지 세 줄로 줄임

## 아직 채울 것

| 항목 | 고칠 곳 |
| --- | --- |
| 김건호 역할 | `src/ppt/build.js`의 `members` (지금 `【역할】`) |
| 세 사람의 학번 | `src/report/content.py`의 `authors` (지금 `【학번】`) |
| 학과 | `src/report/content.py`의 `affil` (지금 `【학과】`) |

고친 뒤 아래 명령으로 다시 만듭니다.

## 다시 만들기

맥에서 저장소 루트에서 돌립니다. 보고서 그림은 Apple SD Gothic Neo 글꼴로 그리고, PDF는 LibreOffice로 바꿉니다.

```bash
# PPT: presentation.pptx, presentation.pdf
(cd deliverables/src/ppt && npm install)
bash deliverables/src/ppt/render.sh

# 보고서: report.docx, report.pdf. 수업 양식 docx는 저장소에 없으므로 경로를 넘김
zsh deliverables/src/report/run.sh <양식.docx>

# 대시보드. 시연 기록 두 개는 저장소에 있음
uv run python -m demo.dashboard --demo-run runs/demo-agent-v1 --worst-run runs/demo-agent-v1-worstcase --out deliverables/dashboard.html
```

- 필요한 것: node, uv, LibreOffice, poppler(`pdftoppm`), Claude Code의 pptx·docx 스킬 폴더. 스킬의 `apply_theme.js`(PPT 테마 색), `soffice.py`(PDF 변환), `validate.py`(파일 검사)를 씁니다. 폴더는 `PPTX_SKILL_DIR`, `DOCX_SKILL_DIR`로 지정하고, 지정하지 않으면 `~/.claude/skills`에서 찾습니다.
- 확인용 쪽 이미지는 `$WORK_DIR`(기본값 `$TMPDIR/deliverables-ppt`, `$TMPDIR/deliverables-report`)에 남습니다.
- 보고서 그림 4개는 `src/report/figs.py`가 그립니다. 수치는 스크립트 안에 적어 두었고 출처를 주석으로 달았습니다.
- 수치를 고치면 README와 progress에 있는 값인지 확인합니다. 대시보드 수치는 `tests/demo/test_dashboard.py`가 확인합니다.

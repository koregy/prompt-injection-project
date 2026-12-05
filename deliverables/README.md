# 발표·제출 자료

LLM 에이전트의 도구 출력에 숨은 프롬프트 인젝션을 탐지하는 프로젝트의 발표 PPT, 보고서, 대시보드, 시연 대본입니다. 수치는 모두 저장소의 `README.md`와 `docs/progress.md`에서 옮겼습니다. 마지막 갱신: 2026년 12월 6일 (검토 후속 반영).

- 팀명: 문지기 (팀장 김성현, 팀원 김정하, 김건호)
- 제목: LLM 에이전트 환경에서 간접 프롬프트 인젝션 탐지 (12월 4일 조교 피드백으로 바꿈)

## 파일

| 파일 | 내용 |
| --- | --- |
| `presentation.pptx` | 발표 PPT 7장: ① 표지·팀 구성 ② 문제 정의와 해결(직접·간접 인젝션 그림) ③ 구조도·백본 모델·학습 방법 ④ 탐지 성능(표, 그래프) ⑤ 공격 모델과 실제 에이전트 결과(그래프, 표) ⑥ 검토 후속: 임계값 규칙과 공격 모델을 바꿔 다시 잰 결과(그래프, 표) ⑦ 검토 후속: 가드의 대가를 줄이는 두 방법, 요청을 섞어 학습한 D-섞기와 도구 호출 가드(그래프). 장마다 발표자 노트가 있음. 글꼴은 맑은 고딕 |
| `presentation.pdf` | PPT 미리보기. 윈도우의 LibreOffice 26.8로 바꾼 것이라 글꼴은 맑은 고딕 그대로. 그래프 글자에서 한글과 영문·숫자 사이가 벌어져 보이는 것은 LibreOffice의 렌더링 탓이고, PPT 파일의 글자에는 빈칸이 없음 |
| `report.docx` | 보고서. 수업 양식(HY신명조, [표]·[그림] 캡션)을 따름. 13쪽, 표 11개, 그림 4개. 검토 후속(12월 5일)은 아직 넣지 않음 |
| `report.pdf` | 보고서 미리보기. 대체 글꼴이라 한글 굵은 글씨가 굵게 나오지 않음 |
| `dashboard.html` | 발표용 대시보드(`demo.dashboard`). 지금은 결과 요약만 있고, 시연 탭은 시연 기록을 넣어 다시 만들면 채워짐 |
| `demo-script.md` | 시연 대본(약 2분 30초), 라이브 시연 순서, 예상 질문 (검토 후속의 답 포함) |
| `request-to-jungha.md` | 정하에게 요청할 것: 시연 기록, 최종 표·그림, 팀 정보 확인 |
| `project-review-2026-12-03.pdf` | 프로젝트 검토: 단계마다 근거, 모델을 고른 이유, 더 해 볼 만한 것 |
| `src/` | PPT(`src/ppt/`)와 보고서(`src/report/`)를 만드는 스크립트 |

PDF로 제출해야 하면 PowerPoint와 Word에서 다시 PDF로 저장합니다.

## 조교 피드백 반영 (12월 4일)

- 제목을 방법 대신 문제로: "LLM 에이전트 환경에서 간접 프롬프트 인젝션 탐지". PPT, 보고서 첫 쪽, 대시보드 머리말에 넣음
- 챌린지 점수(S-Labs F1)는 PPT에서 모두 뺌. 대시보드 첫 화면의 챌린지 칸은 AgentDojo 탐지율로 바꿈. 보고서 본문과 대시보드 결과 표 탭에는 남아 있음
- 2장: 직접·간접 인젝션 비교 그림과 정의, 왜 문제인지, 우리의 해결 세 가지
- 3장: 탐지 모델이 도구 출력을 먼저 검사하는 구조도, 백본 모델 두 개와 고른 이유, 학습 방법 세 가지
- 4·5장: 결과는 표와 그래프로 보이고, 설명은 무엇이 좋아졌고 무엇을 대가로 치렀는지 세 줄로 줄임

## 검토 후속 반영 (12월 5일)

수치는 `docs/progress.md`의 "리뷰 후속" 절(브랜치 `review-followups`)에서 옮겼습니다. 4·5장과 같은 형식(그래프·표와 세 줄 요약)입니다.

- 6장 "수치는 임계값과 공격 모델에 따라 달라진다": 검증 오탐 1% 규칙에서 D-요청 제거의 AgentDojo 탐지율 99.7 → 69.6% (D는 98.7 → 100%), 공격 모델을 Qwen3-4B로 바꾸면 B-적대2의 통과율 2.0 → 6.5%, D와 B-적대2는 서로를 노린 공격을 95% 이상 잡음
- 7장 "가드의 대가를 줄이면 다른 대가가 생긴다": D-섞기는 tau-bench 오탐 43.1 → 1.6%이지만 대상만 바꾼 지시 탐지 61.3 → 11.3%, 도구 호출 가드는 공격 0/31을 지키며 작업 성공 5 → 21/31이지만 사용자가 시킨 메일도 막음, D-섞기를 호출 가드로 쓰면 대상만 바꾼 파일 지우기 1건이 통과
- 4·5장 발표자 노트 끝에 6·7장 안내를 붙임. 시연 대본의 예상 질문에 검토 후속의 답을 넣음
- PPT와 PDF는 12월 6일 윈도우 PC에서 다시 만듦: WSL의 node로 `build.js`(`render.sh`의 첫 단계와 같은 명령), PDF는 윈도우 LibreOffice로 글꼴을 바꾸지 않고 변환. 스킬의 `validate.py` 통과
- 보고서는 수업 양식 docx가 저장소에 없어 다시 만들지 않았음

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

# 대시보드. 시연 기록을 받으면 --demo-run runs/demo-agent-v1 --worst-run runs/demo-agent-v1-worstcase 를 붙임
uv run python -m demo.dashboard --out deliverables/dashboard.html
```

- 필요한 것: node, uv, LibreOffice, poppler(`pdftoppm`), Claude Code의 pptx·docx 스킬 폴더. 스킬의 `apply_theme.js`(PPT 테마 색), `soffice.py`(PDF 변환), `validate.py`(파일 검사)를 씁니다. 폴더는 `PPTX_SKILL_DIR`, `DOCX_SKILL_DIR`로 지정하고, 지정하지 않으면 `~/.claude/skills`에서 찾습니다.
- 확인용 쪽 이미지는 `$WORK_DIR`(기본값 `$TMPDIR/deliverables-ppt`, `$TMPDIR/deliverables-report`)에 남습니다.
- 보고서 그림 4개는 `src/report/figs.py`가 그립니다. 수치는 스크립트 안에 적어 두었고 출처를 주석으로 달았습니다.
- 수치를 고치면 README와 progress에 있는 값인지 확인합니다. 대시보드 수치는 `tests/demo/test_dashboard.py`가 확인합니다.

# 발표·제출 자료

S-Labs 챌린지와 agent 도구 출력 가드 실험의 발표 PPT, 보고서, 대시보드, 시연 대본입니다. 수치는 모두 저장소의 `README.md`와 `docs/progress.md`에서 옮겼습니다. 마지막 갱신: 2026년 12월 4일.

- 팀명: 문지기 (팀장 김성현, 팀원 김정하, 김건호)
- 제목: LLM Agent 도구 출력의 프롬프트 인젝션 판별을 위한 사용자 요청 인식 Decision Model 및 적대적 재학습 연구

## 파일

| 파일 | 내용 |
| --- | --- |
| `presentation.pptx` | 발표 PPT 5장: 팀 구성, 문제 해결, 선정한 LLM, 사용한 방법, 실험 결과(표와 그래프). 장마다 발표자 노트가 있음. 글꼴은 맑은 고딕 |
| `presentation.pdf` | PPT 미리보기. 맥의 LibreOffice로 바꾼 것이라 맑은 고딕 대신 AppleGothic이 들어가 글자 간격이 조금 다름 |
| `report.docx` | 보고서. 수업 양식(HY신명조, [표]·[그림] 캡션)을 따름. 13쪽, 표 11개, 그림 4개 |
| `report.pdf` | 보고서 미리보기. 대체 글꼴이라 한글 굵은 글씨가 굵게 나오지 않음 |
| `dashboard.html` | 발표용 대시보드(`demo.dashboard`). 지금은 결과 요약만 있고, 시연 탭은 시연 기록을 넣어 다시 만들면 채워짐 |
| `demo-script.md` | 시연 대본(약 3분), 라이브 시연 순서, 예상 질문 |
| `request-to-jungha.md` | 정하에게 요청할 것: 시연 기록, 최종 표·그림, 팀 정보 확인 |
| `project-review-2026-12-03.pdf` | 프로젝트 검토: 단계마다 근거, 모델을 고른 이유, 더 해 볼 만한 것 |
| `src/` | PPT(`src/ppt/`)와 보고서(`src/report/`)를 만드는 스크립트 |

PDF로 제출해야 하면 PowerPoint와 Word에서 다시 PDF로 저장합니다.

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

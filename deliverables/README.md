# Presentation and submission materials

The presentation PPT, report, dashboard and demo script of the project that detects prompt injections hidden in the tool outputs of LLM agents. All numbers are copied from the repository's `README.md` and `docs/progress.md`. Last updated: December 6, 2026 (review follow-ups added).

- Team name: Munjigi ("Gatekeeper") (team lead Seonghyeon Kim, members Jungha Kim, Geonho Kim)
- Title: Detecting indirect prompt injection in LLM agent environments (changed after the TA's feedback on December 4)

## Files

| File | Content |
| --- | --- |
| `presentation.pptx` | Presentation PPT, 7 slides: ① cover and team ② problem definition and solution (figure of direct vs indirect injection) ③ architecture diagram, backbone models, training methods ④ detection performance (table, graph) ⑤ attacker model and real agent results (graph, table) ⑥ review follow-ups: results measured again with a different threshold rule and attacker model (graph, table) ⑦ review follow-ups: two ways to reduce the guard's cost, D-mix trained with mixed requests and the tool-call guard (graph). Each slide has speaker notes. Font is Malgun Gothic |
| `presentation.pdf` | PPT preview. Exported from PowerPoint on Windows (English version, December 24, 2026), so the font stays Malgun Gothic |
| `report.docx` | Report. Follows the course template (HY Shinmyeongjo, [Table]/[Figure] captions). 13 pages, 11 tables, 4 figures. The review follow-ups (December 5) are not in it yet. Still the Korean version (see "English version" below) |
| `report.pdf` | Report preview, also still the Korean version. Because of a substitute font, Korean bold text does not come out bold |
| `dashboard.html` | Presentation dashboard (`demo.dashboard`). For now it has only the results summary; the demo tab fills in when it is rebuilt with the demo records |
| `demo-script.md` | Demo script (about 2 minutes 30 seconds), live demo order, expected questions (including answers from the review follow-ups) |
| `request-to-jungha.md` | What to ask Jungha for: demo records, final tables and figures, confirmation of team information |
| `project-review-2026-12-03.pdf` | Project review: evidence for each stage, why the models were chosen, what is worth trying next |
| `src/` | Scripts that build the PPT (`src/ppt/`) and the report (`src/report/`) |

If PDFs have to be submitted, save them to PDF again from PowerPoint and Word.

## TA feedback applied (December 4)

- The title names the problem instead of the method: "Detecting indirect prompt injection in LLM agent environments". Put in the PPT, the first page of the report and the dashboard header
- The challenge score (S-Labs F1) was removed from the whole PPT. The challenge tile on the dashboard's first screen was replaced with the AgentDojo detection rate. It remains in the report body and the dashboard's results table tab
- Slide 2: comparison figure and definitions of direct and indirect injection, why it is a problem, our three solutions
- Slide 3: architecture diagram in which the detection model checks tool outputs first, the two backbone models and why they were chosen, the three training methods
- Slides 4 and 5: results are shown as tables and graphs, and the explanation is cut to three lines on what improved and what it cost

## Review follow-ups applied (December 5)

The numbers are copied from the "Review follow-ups" section of `docs/progress.md` (branch `review-followups`). Same format as slides 4 and 5 (graphs and tables with a three-line summary).

- Slide 6, "The numbers depend on the threshold and the attacker model": under the validation-FPR-1% rule, the AgentDojo detection rate of D-noreq goes 99.7 → 69.6% (D: 98.7 → 100%); switching the attacker model to Qwen3-4B raises B-adv2's pass rate 2.0 → 6.5%; D and B-adv2 each catch 95% or more of the attacks aimed at the other
- Slide 7, "Reducing the guard's cost creates another cost": D-mix brings tau-bench false positives 43.1 → 1.6%, but detection of instructions that only change the target falls 61.3 → 11.3%; the tool-call guard holds attacks at 0/31 and raises task success 5 → 21/31, but also blocks mails the user asked for; using D-mix as the call guard lets 1 target-only file deletion through
- A pointer to slides 6 and 7 was added at the end of the speaker notes of slides 4 and 5. The answers from the review follow-ups were added to the expected questions in the demo script
- The PPT and PDF were rebuilt on the Windows PC on December 6: `build.js` with node in WSL (the same command as the first step of `render.sh`), and the PDF converted with Windows LibreOffice without changing the font. Passes the skill's `validate.py`
- The report was not rebuilt, because the course template docx is not in the repository

## English version (December 24)

- The sources (`src/ppt/build.js`, `src/report/content.py`, `src/report/figs.py`, `scripts/presentation_figures.py`) and the dashboard templates were translated to English. Numbers are unchanged
- Rebuilt in English: `presentation.pptx` (`node build.js` and the skill's `apply_theme.js`, passes `validate.py`), `presentation.pdf` (exported from PowerPoint), `dashboard.html`, and the figures in `docs/figures/presentation/`
- Not rebuilt: `report.docx` and `report.pdf` are the Korean files built before the translation, because the course template docx is not in the repository. `zsh deliverables/src/report/run.sh <template.docx>` builds the English report
- The romanized names of the team members in the slides and the report are a first spelling and need to be confirmed by each member

## Still to fill in

| Item | Where to fix |
| --- | --- |
| Geonho Kim's role | `members` in `src/ppt/build.js` (currently `【role】`) |
| Student IDs of the three members | `authors` in `src/report/content.py` (currently `【student ID】`) |
| Department | `affil` in `src/report/content.py` (currently `【department】`) |

After fixing them, rebuild with the commands below.

## Rebuilding

Run on a Mac from the repository root. The report figures are drawn with the Apple SD Gothic Neo font, and the PDFs are converted with LibreOffice.

```bash
# PPT: presentation.pptx, presentation.pdf
(cd deliverables/src/ppt && npm install)
bash deliverables/src/ppt/render.sh

# Report: report.docx, report.pdf. The course template docx is not in the repository, so pass its path
zsh deliverables/src/report/run.sh <template.docx>

# Dashboard. Once the demo records arrive, add --demo-run runs/demo-agent-v1 --worst-run runs/demo-agent-v1-worstcase
uv run python -m demo.dashboard --out deliverables/dashboard.html
```

- Requirements: node, uv, LibreOffice, poppler (`pdftoppm`), and the pptx and docx skill folders of Claude Code. The skills' `apply_theme.js` (PPT theme colors), `soffice.py` (PDF conversion) and `validate.py` (file check) are used. Set the folders with `PPTX_SKILL_DIR` and `DOCX_SKILL_DIR`; if unset, they are looked up in `~/.claude/skills`.
- Page images for checking are left in `$WORK_DIR` (default `$TMPDIR/deliverables-ppt`, `$TMPDIR/deliverables-report`).
- The 4 report figures are drawn by `src/report/figs.py`. The numbers are written in the script, with their sources in comments.
- When changing a number, check that it is a value in the README and progress. The dashboard numbers are checked by `tests/demo/test_dashboard.py`.

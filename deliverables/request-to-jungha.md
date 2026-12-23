# Request to send to Jungha (2026-12-04)

## 1. Short message to send on KakaoTalk

> Great work! I got everything you uploaded and I'm carrying on from there.
> I've made the dashboard (results summary + two-window demo replay), the Track R write-up in the README, the 5-slide presentation PPT and a draft of the report. The dashboard code and the materials (the `deliverables/` folder) are on the GitHub branch `SungHyunC/dashboard-and-docs`. Not merged into main yet.
> To finish up I need the things below. Just send 1~4 first. The rest whenever you have time.
>
> 1. I put in "Munjigi" as the team name, and changed the title to "Detecting indirect prompt injection in LLM agent environments" following the TA's feedback (I also reworked the PPT following the feedback). Please check whether that's OK, and tell me your student ID, how to write the department in the report, and the presentation date, submission deadline and presentation length.
> 2. The demo record folders `runs/demo-agent-v1`, `runs/demo-agent-v1-worstcase` (they're JSON, so small. No model weights needed)
> 3. The final tables and figures `runs/final/tables.md`, `runs/final/figures/` (to cross-check the numbers in the PPT and report)
> 4. Please check whether the role descriptions in the PPT are OK (item 2 below)
> 5. Whether you can turn on the GPU PC remotely for a live demo on presentation day, or whether there's a way for me to connect
> 6. If you have time, `runs/track-r/eval-B/review_attacks.csv`. I'll do the human check of the 50 eval-side attacks
>
> The archive command is in the file I sent with this. Don't overdo it in China!

## 2. Team information put in the PPT and report (please check)

| Item | What is in now | What to check |
| --- | --- | --- |
| Team name | Munjigi ("Gatekeeper") | Whether it's OK (other candidates: "Spear and Shield", "Checkpoint") |
| Project title | Detecting indirect prompt injection in LLM agent environments (changed after the TA's feedback on December 4) | Whether it's OK |
| Team lead | Seonghyeon Kim | Fixed |
| Seonghyeon Kim's role | Project lead, result analysis and review, demo dashboard, presentation materials and report | Wording |
| Jungha Kim's role | Problem definition and experiment design, data/training/evaluation pipeline, attacker-model experiments, agent demo implementation | Wording |
| Geonho Kim's role | 【role】 | Get it directly from Geonho |
| Student IDs | 【student ID】 (three people) | Your student ID (Geonho's from Geonho) |
| Affiliation | Korea University 【department】 | Department |
| Presentation | Not decided | Presentation date, submission deadline, presentation length (minutes), whether the grading scheme was announced |

## 3. Files to receive and how to pack them

Running the commands below in WSL on the GPU PC bundles everything into one file. The demo was run on the `demo-agent` branch, so the records may be on the worktree side (`~/wt-demo-agent/runs` etc.) rather than in `~/pi-guard/runs`. Find the location first.

```bash
find ~ -maxdepth 4 -type d \( -name 'demo-agent-v1*' -o -name final -o -name eval-B \) -path '*runs*' 2>/dev/null
```

Bundle from the parent folder of the `runs/` you found (without model weights).

```bash
cd ~/pi-guard   # or the location found above
tar czf ~/handoff-1204.tgz \
  --exclude='*.safetensors' --exclude='*.bin' --exclude='*.pt' --exclude='*.pth' \
  runs/demo-agent-v1 runs/demo-agent-v1-worstcase \
  runs/final/tables.md runs/final/figures \
  runs/track-r/eval-B/review_attacks.csv
ls -lh ~/handoff-1204.tgz
```

From the laptop, the folders can also be fetched one by one, as in `scripts/remote/gpu.ps1 fetch -Path runs/demo-agent-v1` (weights excluded). What I will do after receiving them:

| What to receive | Where it is used | What to do after receiving it |
| --- | --- | --- |
| `runs/demo-agent-v1`, `runs/demo-agent-v1-worstcase` | Dashboard demo tab (two-window replay), presentation demo | `uv run python -m demo.dashboard --demo-run runs/demo-agent-v1 --worst-run runs/demo-agent-v1-worstcase` |
| `runs/final/tables.md`, `runs/final/figures/` | Cross-checking numbers in the PPT and report, official figures | If any number differs from the README, check again with Jungha |
| `runs/track-r/eval-B/review_attacks.csv` | The human validity check left in Track R (50 successful eval-side attacks) | Write the check results in a sheet and send it to Jungha |

## 4. Live demo (optional)

`demo.live` runs only on the GPU PC (assistant, B and D on one card, about 19 GB). To use it on presentation day, one of these two is needed.

- Jungha starts `bash scripts/remote/demo_live_start.sh <gpu>` remotely and I connect through the tunnel (`scripts/remote/demo_tunnel.ps1`)
- I get access details so I can connect to the GPU PC (my Mac currently has no `gpu-pc` config)

If neither works, replaying the recorded runs on the dashboard replaces it. That is why item 2 (demo records) is the most urgent.

## 5. Nice to have (when there is time)

| Request | Reason |
| --- | --- |
| Location of the files for the 9 contrast pairs that were provisionally excluded | The human check left in progress. I'll look at them if that's OK |
| Prediction files (`runs/<run_id>/preds/`) of B and D-noreq on the validation set, AgentDojo and tau-bench, and those sets | To estimate the latency and false positives of a two-stage guard, "filter with B first, send only the uncertain ones to D". Thresholds are set only on the validation set, and the eval sets are used only for reporting |
| Whether test F1 0.9832 is the final submission number | It is the number used in the summary and conclusion of the report, so one more check (the PPT leaves out the challenge score, following the TA's feedback) |
| When a GPU is free, one more run of the demo episodes on D with `--policy redact` (`uv run python -m demo.run --run-id demo-agent-v1 --condition D-redact --guard configs/demo/guard-D.yaml --policy redact`) | To see on the 40 episodes how much of the guard's cost (task success in attacked episodes 26 → 5) comes back when only the pointed sentence is removed, and whether attack success goes up instead. It would answer the presentation question "doesn't it also block benign tasks" |

## 6. What has been done so far (for Jungha to look at)

- `demo.dashboard`: results summary (key numbers, graphs), two-window demo replay and the results table in one HTML file. The numbers are copied into `configs/demo/dashboard.yaml` from the README and progress, with sources noted. Without demo records, no scenes are included
- README Section 3: rewritten around the final Track R results (83.5% → 11.5% → 2.0%, retraining cost table), progress entry 64
- 5-slide presentation PPT, report draft (matching the template), demo script. Team lead Seonghyeon Kim, the team name and the project title are on the PPT cover and the first page of the report
- TA feedback applied (December 4): title change, challenge score removed, direct vs indirect injection figure on slide 2, architecture diagram, backbones and training methods on slide 3, results as tables and graphs with a three-line summary (effect and cost)
- Tests: 1048 passed, 26 skipped on the laptop
- Pushed to the GitHub branch `SungHyunC/dashboard-and-docs` (not merged into main yet). Materials in `deliverables/`, description in `deliverables/README.md`

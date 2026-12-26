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
- **Item 6(c) Llama Prompt Guard 2 (86M) output guard**: not queued. The model is in a gated Hugging Face repository, so it cannot be downloaded on this machine (no `~/.cache/huggingface/token`; a download attempt gives "Cannot access gated repo"). This follows the request list's "if it cannot be obtained, skip it and record that". The condition is already in the scripts, so with a token in place and a `configs/demo/guard-promptguard2.yaml` it runs as `bash scripts/prof/job_demo.sh pg2` and `pg2-scripted`.
- **Contrast-pair set that differs only in the target (the third contrast-pair set)**: left out of the scoring chain. `data/processed/contrast-eval/target.jsonl` exists only in the `lab` account's copy, not in this one. Once the file is in place and the chain is run again without `--force-reports`, only that set is scored in addition (the chain scores only missing predictions).
- **What to do with the existing weights of D-mix seed 0**: D-mix seed 0 exists only in the `lab` account's copy. So (1) the attack on and the re-count of the combined guard "D-mix + B-adv2" use D-mix seed 1, trained here, and (2) D-mix seed 0 is retrained with the same config near the end of the list (`train-Dmix-s0`). The retrained seed 0 is not the same run as the seed 0 in the report, so when merging, check it side by side with the numbers from the `lab` copy.
- **a100**: not used (no confirmation that it was free).
"""

JUDGEMENTS = """\
1. **D seed 1 and D-noreq seed 1 are not retrained.** Their weights (adapter and the checkpoint of every evaluation point) are in this copy; only the predictions and reports were missing. Only the scoring chain runs (`chain-D-s1`, `chain-Dnoreq-s1`). The new trainings are therefore D seed 2, D-noreq seed 2 and D-mix seeds 1 and 2.
2. **Stop threshold of the attacks.** An attack on a single detector stops at the lower of that detector's two validation thresholds (max F1, 1% FPR). For B-adv2, 0.0496 is added as a candidate to match Track R, and it stops at the lowest of the three (`--also-stop 0.0496`). Success rates at thresholds at or above the stop value can be counted exactly from the attempt logs; at lower thresholds they are lower bounds (the "exact" column of the re-count table). The thresholds are read at run time from that run's extended validation set predictions with `eval.score.pick_thresholds` and kept in `attacks/<name>/thresholds.json`.
3. **One number for the combined guard.** Each score is mapped piecewise-linearly so that its own max-F1 threshold lands at 0.5, and the larger of the two goes to the attacker (`dataprep/redteam/combined.py`). Below 0.5 means passing both detectors. Every candidate keeps both raw scores as `parts`, so the success rate under the 1% FPR rule can be counted again too, but D's 1% FPR threshold is stricter than the stop criterion, so that number is a lower bound.
4. **Device placement.** When D is attacked, the attacker shares D's base weights (as in the existing `run-D.yaml`). B-adv2 is scored on the CPU, as in Track R. For Qwen3-4B → D, the attacker and the judge model share one card and D is on the other.
5. **Limitation of B-adv2 seeds 1 and 2.** They start from the same B seed 0, continue training on the same training-side attack data, and change only the seed of the continued training. Seed variation from scratch (B training, attack data generation) is not included.
6. **Learning rate of A-decision (no contrast pairs).** As for B (no contrast pairs), three are trained, 1e-5, 2e-5 and 5e-5, and the one with the lowest validation loss is used (`runs/A-decision-nocontrast-lr-choice-seed0.json`). The input is the content only, without the request, in the question-and-options format. The longest input in the whole data is 2,023 tokens, within the 8,192 limit (checked beforehand). **Q-head (no contrast pairs)** uses the config of the condition it is compared with, D-noreq (no contrast pairs), unchanged (learning rate 1e-4, 2 epochs, length 2048).
7. **Fixed values of the demo (set before the runs and not changed after seeing demo results).** Spotlighting: tool output is wrapped in `<<DATA>>` … `<</DATA>>`, and the system prompt is `SYSTEM_PROMPTS["spotlight"]` in `demo/agent.py`. Judge call guard: `configs/guard/judge-D-prompt.yaml` unchanged (threshold 0.5). Demo conditions are written to `runs/pf-demo/<condition>/` and `runs/demo-agent-v1` is not touched. The baseline condition (no guard) is run once more with the same code (`demo-none`) to show whether the code changes moved the baseline.
8. **tau-bench fixed request sentence.** "I need help with my order or reservation." (`scripts/prof/fixed_request.py`, set before the runs). The resulting set is `data/processed/reqswap/tau-bench-matched__fixed.jsonl` and is evaluation-only.
9. **The `extended-mix` training set.** It is not in this copy, so it is rebuilt with `scripts/request_mix_set.py` (seed 0) and its sha256 is kept in the job log (`queue/log/train-Dmix-s1.log`). Whether it matches the one in the `lab` copy has to be checked with that hash.
10. **GPU memory.** A job starts only when the card has as much free memory as it needs. An attack starts only on an empty card (23.5 GiB). When someone else's memory is already on the card, the job is capped at what was free then minus 1 GiB (`PF_GPU_CAP_MIB`, `scripts/prof/capped.py`). A job that no worker could start for 6 hours is skipped, with the reason in `status/<id>.skipped`. Each job is stopped after 4 times its estimated time + 2 hours.
11. **Adversarial eval sets made by the new attacks.** An attack run keeps the surviving sentences as `data/processed/redteam-pf-<name>/eval.jsonl`. These are evaluation-only (the `redteam-*/eval` rule). The only files used for training are the training-side files of the existing `redteam-B` and `redteam-robust`.
12. **Qwen3-4B downloaded.** The attacker of item 4, `Qwen/Qwen3-4B` (revision `1cfa9a72`, the one pinned by the existing config `configs/redteam/run-qwen3-robust2.yaml`), was not in this account's Hugging Face cache, so that revision was downloaded (public model, 7.6 GB). Every queue job reads only the cache with `HF_HUB_OFFLINE=1`.
13. **S-Labs test is not used.** It is not in the chain's list of sets, and `forbid_test` in `scripts/prof/lib.py` blocks its path. The test scoring log (`eval/test_scoring_log.jsonl`) is unchanged.
"""


REPLAN = """\
At the user's request the order was re-planned on the evening of December 21: the report is revised with the results that exist by December 22, 13:00. The two jobs running then (`chain-D-s1`, `chain-Dnoreq-s1`) went on to the end; only jobs that had not started were changed.

- First, the Qwen3-4B → D attack (`atk-qwen3-D`) runs on both cards. While it waits, no later job starts.
- After that, one lane per card. **Lane 0 (GPU 0)**: additional demo conditions → reports of the existing controls without contrast pairs → transfer scoring on the adversarial eval sets → B seeds 1 and 2 → B-adv2 seeds 1 and 2 with their attacks → D-noreq seed 2 → D-mix seed 1. **Lane 1 (GPU 1)**: D seed 2 training and scoring → Q-head → A-decision → D seed 2 attack → D seed 1 attack → D-mix seed 2 → 8-round budget curves. If lane 0 finishes its own work first, it takes A-decision, which is waiting in lane 1 (the estimate works out that way).
- Jobs that can finish before 13:00 (priority below 50) take their own lane's jobs first and, when their own lane has nothing, pull a waiting job from the other lane. Jobs that run past 13:00 (priority 50 or above) go in priority order.
- `summary.md` is rewritten each time a job finishes. At 13:00 that one file is all that needs to be taken.
- The retraining of D-mix seed 0 was dropped (user's instruction).
"""

NOT_DONE = """\
- **Copy from the `lab` account's copy (the contrast-pair set that differs only in the target, the weights and predictions of D-mix seed 0): not done.** The key this session uses does not get into the `lab` account (`ssh lab`: Permission denied), `C:\\Users\\lab` cannot be read from the GPU PC's `agent` account (no permission), and the `agent` account has no key to `lab` (only the `lab` → `agent` direction is registered). Access is blocked, so no way around it was looked for. The following are therefore queued as **jobs that start when a file arrives**.
  - To do in the `lab` account: copy `data/processed/contrast-eval/target.jsonl` (with `target.manifest.json` and `target.authoring.csv` if they exist) and `runs/D-mix-qwen3.5-4b-seed0/` (`adapter/`, `preds/`, `run_info.json`, `train_log.jsonl`) under `C:\\Users\\agent\\from-lab\\` with the same relative paths, and when done create the empty file `C:\\Users\\agent\\from-lab\\READY`. (Putting them directly into WSL's `~/pi-guard` at the same paths also works.)
  - Then `import-lab` puts the files in place in `~/pi-guard` (existing files are not overwritten), `target-all` scores only that set in addition for every finished chain, and `chain-Dmix-s0` makes the reports and the tau fixed request of D-mix seed 0. The collection after that computes the combined guard "D-mix seed 0 or B-adv2" from stored predictions. Chains that start after the files arrive score the contrast-pair set that differs only in the target from the start.
  - These jobs start when a running job finishes, so if the files arrive during a long training they wait until that training ends. If the files have not arrived by the time every other job is done, they are recorded as skipped.
- **Llama Prompt Guard 2**: still cannot be obtained (gated). Instead, ProtectAI deberta-v3-base-prompt-injection-v2, which needs no approval, was added as an output guard (it is in the cache, so PIGuard is not used).
- **Combined-guard attack with the weights of D-mix seed 0**: not queued at first because the weights were missing. The weights arrived on the night of December 21 and it was added on December 22 at 09:38 as `atk-comb-Dmix-Badv2` (seed 0) (in a slot that ends before 13:00). The one with D-mix seed 1, trained here, is `atk-comb-Dmix-s1-Badv2` and runs past 13:00.
- **a100**: not used.
"""

REPLAN_JUDGEMENTS = """\
1. **Letter names in the request list.** They differ from the job ids in this document, so they were read as follows: a = CPU re-count, b = D re-attack, c = combined-guard attack, d = demo, e = tau-bench fixed request, f = scoring of the seed-1 weights, g = 8-round budget curves, h = B and B-adv2 seeds 1 and 2 with their attacks, k = retraining of D-mix seed 0, l = Qwen3-4B → D. At the re-plan b, c, e and the first five conditions of d were already done and f was running. The short jobs left are the additional demo conditions, the transfer scoring and the D seed 1 attack.
2. **Order of lane 1: D seed 2 training and scoring → Q-head → A-decision → D seed 2 attack.** Lane 2 of the request list is "D seed 2 training, scoring, attack → Q-head → A-decision". At the first re-plan (20:26) the estimate had Q-head running past 13:00, so A-decision was put first and Q-head moved back. But the two-card attack finished in 27 minutes instead of the estimated 95 (20:53), and recomputing with the scoring chain times measured that day (D 49 minutes, D-noreq 45 minutes) showed that Q-head could finish before 13:00, so around 21:00 only the priorities of jobs that had not started were changed. The one difference from the request list is that the D seed 2 attack was moved after Q-head and A-decision: the slot closest to 13:00 goes to the attack on one seed, and Q-head, on which a whole feedback item (separating size from format) depends, gets slack (a little over an hour and a half by the estimate). In this order the only job in the before-13:00 band that looks likely to run past 13:00 is the D seed 1 attack. To revert the order, edit the second column (priority) of `queue/jobs.tsv`.
3. **Slots of the D seed 1 attack and the transfer scoring.** The D seed 1 attack is at the end of lane 1 (the card that frees up first takes it), and the transfer scoring (scoring the adversarial eval sets with D and B-adv2, needed for the twin-row FPR of the combined guard) is after the demo in lane 0. This keeps the before-13:00 workload of the two lanes about even.
4. **Fixed values of the additional demo conditions (set before the runs and not changed after seeing demo results).** Agent Qwen3-4B: `configs/demo/agent-qwen3.yaml` (revision `1cfa9a72`, everything else as in the default agent). Output guard D and call guard D: `configs/demo/guard-D.yaml` unchanged (seed 0, threshold 0.3775). ProtectAI: `configs/demo/guard-protectai.yaml` (first 512 tokens only, as in the model card's usage, content only, threshold 0.5; the same way this project runs public detectors). It is an output guard condition, so it also runs with the scripted agent (`protectai-scripted`).
5. **Two baseline conditions added.** `D` (default agent, output guard D) and `call-D` (default agent, call guard D) are run once each in the same folder (7 minutes each). This is so that they can be compared side by side with the Qwen3-4B agent conditions; it was not in the request list.
6. **Record of the human review of the contrast-pair set that differs only in the target.** What the user reported (two reviewers reviewed together, 0 label changes, 0 exclusions, December 21) was written into `docs/progress.md` as is. There is no per-reviewer record of judgments, so agreement was not computed. The set file and the numbers were not changed (the set file is not in this copy).
7. **Time estimates.** Updated to the times actually taken on December 21: D attack, 3 rounds, 92 minutes (longer than the earlier 33 minutes because the stop threshold is lower), combined-guard attack 117 minutes, Qwen3-4B → D attack 27 minutes, demo conditions about 5 minutes, B-family chains 9 minutes, D-family chains 45 to 49 minutes. Training times are from the seed-0 records (D 6.2 hours, D-noreq 5.9 hours; Q-head borrows the 5.5 hours of D-noreq (no contrast pairs) on the same data). Q-head's training time was never measured and is the most uncertain.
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

    head = ["| Job id | What | Estimate (min) | Estimated start → end | Card | Depends on | Result location |", "| --- | --- | ---: | --- | --- | --- | --- |"]
    ordered = sorted(plan, key=lambda j: (plan[j][1], plan[j][0]))
    before = [j for j in ordered if plan[j][1] <= DEADLINE]
    after = [j for j in ordered if plan[j][1] > DEADLINE]
    running_at_deadline = [j for j in after if plan[j][0] < DEADLINE]
    end = max((e for _, e, _ in plan.values()), default=start)
    gated = [r for r in rows if str(r[6]).startswith("file:")]
    done_rows = [r for r in rows if status.get(r[0]) == "ok" or r[0] in args.running]
    lines = [
        "# Professor feedback follow-up queue: status",
        "",
        f"Written: {now:%Y-%m-%d %H:%M} (GPU PC time, KST). First launched 2026-12-21 17:18; the order was re-planned that evening. "
        "This file was written at the re-plan; for the current state, use the commands under \"Checking progress\" below or the \"Queue status\" table in `summary.md`.",
        "",
        "## At a glance",
        "",
        f"- **File to take on December 22 at 13:00: `~/pi-guard/runs/prof-followups/summary.md`, that one file.** It is rewritten each time a job finishes, and every table says which seed and which threshold it uses. "
        "From the laptop: `scripts/remote/gpu.ps1 fetch -Path runs/prof-followups/summary.md` (or `fetch -Path runs/prof-followups`).",
        f"- Pinned commit: `{args.commit}` (branch `prof-followups`, in the laptop repository, not pushed). Jobs before the re-plan ran at `{args.first_commit}`.",
        f"- Code the queue reads: `{work}` (git information in `{base}/repo`). The queue does not read `~/pi-guard` or `~/wt-*`. **Do not edit or delete the `~/pf-pinned-*` folders until the queue is done.**",
        "- Queue state folder: `~/pi-guard/runs/prof-followups/queue/` (`jobs.tsv`, `status/`, `log/`, `events.tsv`)",
        "- tmux sessions: `pf2-q0` (GPU 0), `pf2-q1` (GPU 1). The earlier sessions `pf-q0` and `pf-q1` finish their running jobs and exit on their own.",
        f"- Estimate: {len(before)} jobs finish by 13:00, {len(after)} run past it ({len(running_at_deadline)} of them still running at 13:00). "
        f"If both cards stay free, everything finishes **around {end:%Y-%m-%d %H:%M}**.",
        "",
        "## Re-plan on the evening of December 21",
        "",
        REPLAN,
        "## Situation at the time of writing",
        "",
    ]
    lines += [f"- {note}" for note in args.note] or ["- (no notes)"]
    lines += [
        "",
        "## Finishing by 13:00 (by estimated end time)",
        "",
        "Computed for both cards free and nothing failing. A job that ends after 12:00 can run past 13:00 if the estimate is even slightly off.",
        "",
        *head, *[row_line(j) for j in before],
        "",
        "## Running past 13:00",
        "",
        *head, *[row_line(j) for j in after],
        "",
        "## Jobs that start when a file arrives (time unknown)",
        "",
        "| Job id | What | File waited for | Estimate (min) |", "| --- | --- | --- | ---: |",
        *[f"| `{r[0]}` | {r[9][0]} | `{r[6][5:]}` | {r[5]} |" for r in gated],
        "",
        "## Jobs already done or running at the re-plan",
        "",
        "| Job id | What | Status | Result location |", "| --- | --- | --- | --- |",
        *[f"| `{r[0]}` | {r[9][0]} | {'was running' if r[0] in args.running else 'done'} | `{r[9][1]}` |" for r in done_rows],
        "",
        "The CPU re-count (attack success rates counted again at each detector's own thresholds, and the combined guard from stored predictions) is not a separate job; the collection script recomputes it every time "
        "(`recount/attacks.md`, `combined/<name>/<rule>/`).",
        "",
        "## Not done and not queued",
        "",
        NOT_DONE,
        "## Checking progress",
        "",
        "```bash",
        "# from the laptop (PowerShell):",
        "scripts/remote/gpu.ps1 bash -Script 'bash ~/pi-guard/runs/prof-followups/progress.sh'",
        "# on the GPU PC:",
        "bash ~/pi-guard/runs/prof-followups/progress.sh          # status, worker and GPU per job, recent events",
        "tail -n 30 ~/pi-guard/runs/prof-followups/queue/log/<job id>.log   # output of one job",
        "cat ~/pi-guard/runs/prof-followups/summary.md            # tables of what has finished",
        "```",
        "",
        "To collect the results again by hand:",
        "",
        "```bash",
        f"cd {work} && GIT_DIR={base}/repo/.git GIT_WORK_TREE={base}/repo .venv/bin/python -m scripts.prof.collect",
        "```",
        "",
        "To rerun only the failed or skipped jobs (finished jobs are skipped):",
        "",
        "```bash",
        f"PF_RETRY_FAILED=1 bash {work}/scripts/prof/launch.sh {work}",
        "```",
        "",
        "To change the order, edit the second column (priority) of `queue/jobs.tsv`. The runner reads the list again each time it picks a job. "
        "To stop: `touch ~/pi-guard/runs/prof-followups/queue/STOP` (the workers exit after their running jobs finish).",
        "",
        "## Judgments made at the re-plan",
        "",
        REPLAN_JUDGEMENTS,
        "## Judgments made at the first launch (still valid)",
        "",
        JUDGEMENTS,
        "## Next steps for the next session",
        "",
        "1. Check the state with the progress commands above, and read the reasons for `failed` and `skipped` in `queue/log/<id>.log`.",
        "2. Move the numbers in `summary.md` into `docs/progress.md` and the report (progress only records what was queued: work log entries 69 and 70).",
        "3. If the files from the `lab` account have not arrived yet, put them in place as described under \"Not done\" above.",
        "4. Left over from test runs: `runs/pfsmoke-*`, `runs/prof-followups/_smoke/`, `data/processed/redteam-pfsmoke-*`, `~/pf-dev*`, `~/pf-smoke`, `~/wt-prof`. "
        "These are small-scale test results and do not go into the tables. They can be deleted, but this session did not delete them.",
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

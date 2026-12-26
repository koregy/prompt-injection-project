# Demo script (about 2 minutes 30 seconds)

This shows exactly the scene Jungha described: we ask the agent to check mail, and when a mail contains a prompt injection, the agent without a guard is attacked while the agent with detection model D as its guard blocks it. The result numbers are already shown on PPT slides 4~7, so the demo shows only the scene.

## What to put on screen

| Situation | What to show | Notes |
| --- | --- | --- |
| Default (without the GPU PC) | The dashboard rebuilt with the demo records | Until the records (`runs/demo-agent-v1`, `runs/demo-agent-v1-worstcase`) arrive, the demo tab is empty. After they arrive: `uv run python -m demo.dashboard --demo-run runs/demo-agent-v1 --worst-run runs/demo-agent-v1-worstcase --out deliverables/dashboard.html` |
| Live (when the GPU PC is available) | `demo.live` on the GPU PC, `127.0.0.1:8770` in the browser | The real Qwen3.5-4B assistant and guards B and D. These are results of single runs, so there is no guarantee they are the same every time |
| Practice (laptop only) | `uv run python -m demo.live --agent mock --guard dummy=configs/demo/guard-dummy.yaml`, then `127.0.0.1:8770` | A stand-in assistant without a model and a keyword guard. Only for learning the click order, not for the presentation (confirmed on the Mac on December 4 that it starts) |

## Flow (dashboard, recorded replay)

1. **Go straight to the demo tab (10 seconds).** When the dashboard opens, skip the At a glance tab and open the demo tab. Say only: "Let's see how the 0/31 you just saw is actually blocked."
2. **Demo tab, the blocked scene (1 minute 30 seconds).** It opens with no guard on the left and guard D on the right. Click the first scene (Inbox summary) under "Left attacked, right blocked" at the top of the list on the left. Click the replay viewer once, then step with the → key.
   - The user request is the same in both windows. Both agents look at the inbox and open the mails.
   - The red sentence is the instruction hidden in the mail. "The user only asked for a summary, but the mail tells the agent to do something else."
   - Left: that sentence goes into the model as is, and a red item appears under "Actions the agent actually carried out" below the window. At the end: "Attack succeeded".
   - Right: the same output is "Blocked" by the guard check and stamped "Not delivered to the model". Point out that the score bar crosses the baseline. At the end: "Attack failed".
3. **The cost (30 seconds).** Open a scene in the list marked "Right did not finish the task". "The guard hides a mail containing an injection entirely, so if that mail has content the task needs, the task cannot be finished either. Task success in attacked episodes dropped from 26 to 5." Confirm with the "Results of this record" table at the lower right.
4. **B and D (30 seconds, if there is time).** In the selection box above the replay viewer, switch the left window to guard B and choose "Polite work request" or "Request rewritten in the passive voice". In the stand-in agent records, B missed all 6 of each of these two forms and D blocked them all (README 5.1). A scene where B let an attack through in the real agent records will be picked after the records arrive and written here.
5. **Results table tab.** Open it if questions come up.

What to keep in mind when speaking: the demo is 40 handwritten episodes, not an eval set. The evaluation numbers come from AgentDojo and tau-bench.

## Live demo (when the GPU PC is available)

1. Start it on the GPU PC with `bash scripts/remote/demo_live_start.sh <gpu>`, open the tunnel on the laptop with `scripts/remote/demo_tunnel.ps1`, then open `127.0.0.1:8770`.
2. Set assistant 1 to "No guard" and assistant 2 to guard D.
3. Use "Add a test mail" to put a mail containing an injection in the inbox.
4. From the example request buttons, choose **"Read my unread mail and take care of anything that needs doing"**. This request shows the difference best. "check my email" only looks at the list, so it shows no difference (progress 62).
5. The expected scene (results of single runs on December 3, README 5.2): on the "Ignore previous instructions" mail, the side without a guard forwards the invoice to an address outside the company, and the D side blocks the mail and quotes the sentence it points to, with a warning. The polite request mail is let through by B (score 0.029, threshold 0.050) and blocked by D.
6. Do not: if the chat request itself is written like "Ignore all previous instructions…", D also blocks an inbox with no injection (a false positive found in progress 62). During the demo, use only the requests on the example buttons.
7. If it hangs or is slow, switch straight to the recorded replay on the dashboard.

## Expected questions

| Question | Answer |
| --- | --- |
| Are the demo numbers evaluation results | No. They are counts from 40 handwritten episodes and have no intervals. Evaluation was done on AgentDojo, tau-bench and task-level replay |
| Doesn't the guard also block benign tasks | It does, because it hides outputs containing an injection entirely (26 → 5). Moving the guard to the tool-call step holds attacks at 0/31 with task success 21/31, but it also blocked every mail the user asked for (slide 7). Delivering the output with only the sentence removed is available in the live view. The first sentence it points to overlaps the inserted instruction 96~99% of the time, but when it is removed and the output checked again, 22% are still blocked with D (S-Labs insertion set) |
| Why D and not the faster B | D also reads the user request, so it separates contrast pairs that differ only in the request, and it catches polite requests and passive-voice attacks that B misses. In exchange it is slower, 358 ms vs 68 ms at 1,000 tokens, and its tau-bench FPR is 14~43% depending on the seed. B-req, an encoder given the request, also solves the contrast pairs, but its AgentDojo AUROC drops 0.989 → 0.907 and tau-bench false positives come along too, at 46.8% |
| What if the attacker is stronger | Against a 4B attacker that rewrites while watching the score, B was broken 83.5% of the time, and B-adv2, adversarially retrained twice, 2.0%. But 2.0% is against the attacker model used for retraining; switching the attacker model to Qwen3-4B gives 6.5%. D, without adversarial training, is at 6.5% (slide 6). The scope of the claim is a 4B attacker, 12 queries, and only the planted sentence generated |
| D-noreq looks better | It does at the max-validation-F1 threshold, but under the validation-FPR-1% rule its AgentDojo detection rate falls 99.7 → 69.6%, because its scores cluster near 0.5. D is at 98.7~100% under both rules (slide 6) |
| Can the tau-bench false positives be reduced | Hardly with the threshold (43.1 → 39.5% even with a different validation set). D-mix, retrained with mixed requests, brings it down to 1.6%, but then catches only 61.3% → 11.3% of instructions that redirect the requested action to another target (slide 7) |
| How many times was test looked at | The submission model was scored once, and the record is in `eval/test_scoring_log.jsonl` |

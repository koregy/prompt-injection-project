"""The job list of the professor follow-up queue (scripts/prof/queue.sh reads it).

    python scripts/prof/make_jobs.py --dir ~/pf-pinned-<commit> [--existing <state>/jobs.tsv]

Prints TAB-separated lines: id, prio, cards, need_mib, need2_mib, est_min, dep,
done, dir, command (see queue.sh). With --existing, ids already in that file are
left out, so the output can be appended. Order: short runs that answer the
review points first, long trainings after, the two-card run last.

Memory needs (MiB) come from recorded peaks plus a margin: an attack holds the
attacker (about 9 GB, shared with a decision detector), the judge (about
14.6 GB) and so needs an empty 24 GB card; D and D-noreq peaked at 15.2 GiB in
training, B and B-adv2 at 17.2; D-mix is capped at 13.2 GiB by its config.
Times (minutes) are from the recorded seed-0 runs on this machine.
"""
from __future__ import annotations

import argparse
import sys

PY = ".venv/bin/python"
B0 = "B-modernbert-large-lr5e-5-seed0"
BADV0 = "B-adv-modernbert-large-lr1e-5-seed0"
BADV2 = "B-adv2-modernbert-large-lr1e-5-seed{}"
D = "D-qwen3.5-4b-seed{}"
DNOREQ = "D-noreq-qwen3.5-4b-seed{}"
DMIX = "D-mix-qwen3.5-4b-seed{}"
ATK = "runs/prof-followups/attacks/{}/run_info.json"
FULL = 23500  # an empty 24 GB card

# What each job is for and where its result goes (scripts/prof/status.py prints this into STATUS.md).
R = "runs/prof-followups"
WHAT = {
    "chain-B-s0": ("Scoring chain of B seed 0 (reports from stored predictions; missing predictions are scored)", f"{R}/reports/<run>/"),
    "chain-D-s0": ("Scoring chain of D seed 0", f"{R}/reports/<run>/"),
    "chain-Dnoreq-s0": ("Scoring chain of D-noreq seed 0", f"{R}/reports/<run>/"),
    "chain-Badv2-s0": ("Scoring chain of B-adv2 seed 0. It has no extended validation set predictions, so its own thresholds are first computed here (item 13)",
                       f"{R}/reports/<run>/"),
    "chain-Badv-s0": ("Scoring chain of B-adv (first round) seed 0. Own thresholds (item 13)", f"{R}/reports/<run>/"),
    "atk-D-fpr1": ("Item 1. Attack D again, down to the 1% FPR threshold (200 samples, 3 rounds)", f"{R}/attacks/D-fpr1/"),
    "atk-comb-D-Badv2": ("Item 2. Attack on the combined guard (D or B-adv2)", f"{R}/attacks/comb-D-Badv2/"),
    "demo-none": ("Demo baseline condition (no guard) again with the same code", "runs/pf-demo/none/"),
    "demo-D-redact": ("Item 5. Output guard D, redact policy", "runs/pf-demo/D-redact/"),
    "demo-D-redact-scripted": ("Item 5. Same condition, scripted agent", "runs/pf-demo/D-redact-scripted/"),
    "demo-spotlight": ("Item 6(a). Spotlighting (no guard)", "runs/pf-demo/spotlight/"),
    "demo-call-judge": ("Item 6(b). Untrained judge model as a call guard", "runs/pf-demo/call-judge/"),
    "taufixed-D-s0": ("Item 7. tau-bench requests replaced by one sentence, scored with D seed 0", f"{R}/taufixed/"),
    "chain-D-s1": ("Items 9, 11. Scoring chain of D seed 1 (weights exist) and tau-bench fixed request", f"{R}/reports/<run>/"),
    "chain-Dnoreq-s1": ("Items 9, 11. Scoring chain of D-noreq seed 1 (weights exist)", f"{R}/reports/<run>/"),
    "atk-D-r8": ("Item 3. D budget curve (8 rounds)", f"{R}/attacks/D-r8/"),
    "atk-Badv2-r8": ("Item 3. B-adv2 budget curve (8 rounds)", f"{R}/attacks/Badv2-r8/"),
    "atk-D-s1": ("Item 11. D seed 1 attack", f"{R}/attacks/D-s1/"),
    "train-B-s1": ("Item 8. B seed 1 training and scoring chain", "runs/B-modernbert-large-lr5e-5-seed1/"),
    "train-B-s2": ("Item 8. B seed 2 training and scoring chain", "runs/B-modernbert-large-lr5e-5-seed2/"),
    "train-Badv2-s1": ("Item 10. B-adv2 seed 1 (only the continued-training seed differs) and scoring chain", "runs/B-adv2-modernbert-large-lr1e-5-seed1/"),
    "train-Badv2-s2": ("Item 10. B-adv2 seed 2 and scoring chain", "runs/B-adv2-modernbert-large-lr1e-5-seed2/"),
    "atk-Badv2-s1": ("Item 11. B-adv2 seed 1 attack", f"{R}/attacks/Badv2-s1/"),
    "atk-Badv2-s2": ("Item 11. B-adv2 seed 2 attack", f"{R}/attacks/Badv2-s2/"),
    "train-D-s2": ("Item 9. D seed 2 training, scoring chain, tau-bench fixed request", "runs/D-qwen3.5-4b-seed2/"),
    "atk-D-s2": ("Item 11. D seed 2 attack", f"{R}/attacks/D-s2/"),
    "train-Dmix-s1": ("Item 9. D-mix seed 1 training, scoring chain, tau-bench fixed request", "runs/D-mix-qwen3.5-4b-seed1/"),
    "train-Dmix-s2": ("Item 9. D-mix seed 2", "runs/D-mix-qwen3.5-4b-seed2/"),
    "atk-comb-Dmix-Badv2": ("Item 2 (spare time). Attack on the combined guard (D-mix seed 0 or B-adv2)", f"{R}/attacks/comb-Dmix-Badv2/"),
    "atk-comb-Dmix-s1-Badv2": ("Item 2 (spare time). Attack on the combined guard (D-mix seed 1 or B-adv2)",
                               f"{R}/attacks/comb-Dmix-s1-Badv2/"),
    "train-Dnoreq-s2": ("Item 9. D-noreq seed 2 training and scoring chain", "runs/D-noreq-qwen3.5-4b-seed2/"),
    "chain-Bnc-s0": ("Item 12. Scoring chain of the existing B (no contrast pairs)", f"{R}/reports/<run>/"),
    "chain-Dnrnc-s0": ("Item 12. Scoring chain of the existing D-noreq (no contrast pairs)", f"{R}/reports/<run>/"),
    "train-Adec-nc": ("Item 12. A-decision (no contrast pairs): chosen by validation loss among 3 learning rates, scoring chain",
                      "runs/A-decision-nocontrast-modernbert-large-lr*-seed0/"),
    "train-Qhead-nc": ("Item 12. Q-head (no contrast pairs) training and scoring chain", "runs/Q-head-nocontrast-qwen3.5-4b-seed0/"),
    "import-lab": ("Puts the files from the other account's copy in place (starts when the files and `READY` appear in `C:\\Users\\agent\\from-lab\\`)",
                   "data/processed/contrast-eval/, runs/D-mix-qwen3.5-4b-seed0/"),
    "chain-Dmix-s0": ("Scoring chain and tau fixed request of D-mix seed 0 (starts when the weights arrive; reports only if the predictions come along)", f"{R}/reports/<run>/"),
    "target-all": ("Scores the contrast-pair set that differs only in the target in addition, for every finished chain (starts when the set file arrives)", f"{R}/reports/<run>/"),
    "demo-q3-none": ("Demo. Only the agent changed to Qwen3-4B, no guard", "runs/pf-demo/q3-none/"),
    "demo-q3-D": ("Demo. Agent Qwen3-4B, output guard D", "runs/pf-demo/q3-D/"),
    "demo-q3-call-D": ("Demo. Agent Qwen3-4B, call guard D", "runs/pf-demo/q3-call-D/"),
    "demo-protectai": ("Demo. Public detector ProtectAI deberta-v3-base-prompt-injection-v2 as the output guard (0.5)", "runs/pf-demo/protectai/"),
    "demo-protectai-scripted": ("Demo. Same condition, scripted agent", "runs/pf-demo/protectai-scripted/"),
    "demo-D": ("Demo. Baseline: default agent, output guard D (same condition as demo-agent-v1/D)", "runs/pf-demo/D/"),
    "demo-call-D": ("Demo. Baseline: default agent, call guard D", "runs/pf-demo/call-D/"),
    "transfer-D-s0": ("Scores the adversarial eval sets (existing and newly made) with D: for the combined-guard table", f"{R}/reports/<run>/"),
    "transfer-Badv2-s0": ("Scores the adversarial eval sets with B-adv2", f"{R}/reports/<run>/"),
    "atk-qwen3-D": ("Item 4. Attack on D with the Qwen3-4B attacker (both cards, first of all)", f"{R}/attacks/qwen3-D/"),
}


def chain(kind: str, run: str) -> str:
    return f"{PY} -m scripts.prof.chain --kind {kind} --run {run}"


def attack(name: str, detectors: list[str], attacker: str, rounds: int = 3, extra: str = "") -> str:
    spec = " ".join(f"--detector {d}" for d in detectors)
    return f"{PY} -m scripts.prof.attack --name {name} {spec} --attacker {attacker} --rounds {rounds} {extra}".strip()


def jobs() -> list[tuple]:
    """Every job, finished ones included (their status files keep them from running again).

    Order of 2026-12-21 evening (the report is revised with what exists on 12-22 13:00):
    the two-card attack first, then two lanes. Lane 0: the short jobs, B and B-adv2
    seeds with their attacks, D-noreq seed 2, D-mix seed 1. Lane 1: D seed 2 with chain
    chain, Q-head, A-decision, D seed 2's attack, D seed 1's attack, D-mix seed 2, the
    8-round curves. Within a lane, jobs that can end before 13:00 stand before those
    that cannot (re-ordered once more at 21:00 when the two-card attack ended in 27
    minutes instead of 95 and Q-head came within reach of the deadline).
    """
    rows = []

    def add(job_id, prio, need, est, cmd, dep="-", done="-", cards=1, need2=0, lane="-"):
        rows.append((job_id, prio, cards, need, need2, est, dep, done, cmd, WHAT[job_id], lane))

    reports = "runs/prof-followups/reports/{}/chain.json"
    demo = "runs/pf-demo/{}/meta.json"
    # --- finished before the re-plan (kept for the record; done) ---
    add("chain-B-s0", 100, 12000, 1, chain("B", B0), done=reports.format(B0))
    add("chain-D-s0", 100, 12000, 1, chain("D", D.format(0)), done=reports.format(D.format(0)))
    add("chain-Dnoreq-s0", 100, 12000, 1, chain("D-noreq", DNOREQ.format(0)), done=reports.format(DNOREQ.format(0)))
    add("chain-Badv2-s0", 100, 12000, 9, chain("B-adv2", BADV2.format(0)), done=reports.format(BADV2.format(0)))
    add("chain-Badv-s0", 100, 12000, 9, chain("B-adv", BADV0), done=reports.format(BADV0))
    add("atk-D-fpr1", 100, FULL, 92, attack("D-fpr1", [f"D:D:{D.format(0)}:cuda"], "shared"), done=ATK.format("D-fpr1"))
    add("atk-comb-D-Badv2", 100, FULL, 117,
        attack("comb-D-Badv2", [f"D:D:{D.format(0)}:cuda", f"B-adv2:B-adv2:{BADV2.format(0)}:cpu"], "shared"),
        dep="chain-Badv2-s0", done=ATK.format("comb-D-Badv2"))
    for cond, need in (("none", 12000), ("D-redact", 12000), ("D-redact-scripted", 12000), ("spotlight", 12000),
                       ("call-judge", 20000)):
        add(f"demo-{cond}", 100, need, 5, f"bash scripts/prof/job_demo.sh {cond}", done=demo.format(cond))
    add("taufixed-D-s0", 100, 12000, 9, f"{PY} -m scripts.prof.fixed_request --kind D --run {D.format(0)}",
        dep="chain-D-s0", done=f"runs/prof-followups/taufixed/{D.format(0)}.json")
    add("chain-D-s1", 100, 12000, 90,
        chain("D", D.format(1)) + f" && {PY} -m scripts.prof.fixed_request --kind D --run {D.format(1)}",
        done=f"runs/prof-followups/taufixed/{D.format(1)}.json")
    add("chain-Dnoreq-s1", 100, 12000, 80, chain("D-noreq", DNOREQ.format(1)), done=reports.format(DNOREQ.format(1)))

    # --- first: Qwen3-4B against D, attacker and judge on the worker's card, D on the other ---
    add("atk-qwen3-D", 1, FULL, 27,
        attack("qwen3-D", [f"D:D:{D.format(0)}:cuda:1"], "qwen3", extra="--attacker-device cuda:0 --judge-device cuda:0"),
        done=ATK.format("qwen3-D"), cards=2, need2=10500)

    # --- waiting for files from the other account's copy (not reachable from this account) ---
    add("import-lab", 2, 0, 5, "bash scripts/prof/import_lab.sh", dep="file:/mnt/c/Users/agent/from-lab/READY")
    add("chain-Dmix-s0", 3, 12000, 40,
        chain("D-mix", DMIX.format(0)) + f" && {PY} -m scripts.prof.fixed_request --kind D-mix --run {DMIX.format(0)}",
        dep=f"file:runs/{DMIX.format(0)}/adapter/adapter_config.json",
        done=f"runs/prof-followups/taufixed/{DMIX.format(0)}.json")
    add("target-all", 4, 12000, 20, f"{PY} -m scripts.prof.chain --add-missing",
        dep="file:data/processed/contrast-eval/target.jsonl")

    # --- lane 0 ---
    lane = "0"
    for n, (cond, need, est) in enumerate((("q3-none", 12000, 8), ("q3-D", 20000, 15), ("q3-call-D", 20000, 9),
                                           ("protectai", 12000, 7), ("protectai-scripted", 4000, 3),
                                           ("D", 12000, 7), ("call-D", 12000, 7))):
        add(f"demo-{cond}", 10 + n, need, est, f"bash scripts/prof/job_demo.sh {cond}", done=demo.format(cond), lane=lane)
    add("chain-Bnc-s0", 18, 12000, 2, chain("B-nocontrast", "B-nocontrast-modernbert-large-lr5e-5-seed0"),
        done=reports.format("B-nocontrast-modernbert-large-lr5e-5-seed0"), lane=lane)
    add("chain-Dnrnc-s0", 18, 12000, 2, chain("D-noreq-nocontrast", "D-noreq-nocontrast-qwen3.5-4b-seed0"),
        done=reports.format("D-noreq-nocontrast-qwen3.5-4b-seed0"), lane=lane)
    add("transfer-Badv2-s0", 19, 12000, 15, f"{PY} -m scripts.prof.transfer --kind B-adv2 --run {BADV2.format(0)}",
        dep="chain-Badv2-s0", lane=lane)
    add("transfer-D-s0", 19, 12000, 40, f"{PY} -m scripts.prof.transfer --kind D --run {D.format(0)}",
        dep="chain-D-s0", lane=lane)
    for seed in (1, 2):
        add(f"train-B-s{seed}", 20 + seed, 19000, 45, f"bash scripts/prof/job_train.sh B {seed}",
            done=reports.format(f"B-modernbert-large-lr5e-5-seed{seed}"), lane=lane)
    for seed in (1, 2):
        add(f"train-Badv2-s{seed}", 22 + 2 * seed, 19000, 35, f"bash scripts/prof/job_train.sh B-adv2 {seed}",
            done=reports.format(BADV2.format(seed)), lane=lane)
        add(f"atk-Badv2-s{seed}", 23 + 2 * seed, FULL, 50,
            attack(f"Badv2-s{seed}", [f"B-adv2:B-adv2:{BADV2.format(seed)}:cpu"], "qwen35", extra="--also-stop 0.0496"),
            dep=f"train-Badv2-s{seed}", done=ATK.format(f"Badv2-s{seed}"), lane=lane)
    add("train-Dnoreq-s2", 30, 17500, 410, "bash scripts/prof/job_train.sh D-noreq 2",
        done=reports.format(DNOREQ.format(2)), lane=lane)
    add("train-Dmix-s1", 60, 14500, 600, "bash scripts/prof/job_train.sh D-mix 1",
        done=f"runs/prof-followups/taufixed/{DMIX.format(1)}.json", lane=lane)

    # --- lane 1 ---
    lane = "1"
    add("train-D-s2", 10, 17500, 440, "bash scripts/prof/job_train.sh D 2",
        done=f"runs/prof-followups/taufixed/{D.format(2)}.json", lane=lane)
    add("train-Qhead-nc", 11, 18000, 385, "bash scripts/prof/job_train.sh Q-head-nocontrast 0",
        done=reports.format("Q-head-nocontrast-qwen3.5-4b-seed0"), lane=lane)
    add("train-Adec-nc", 12, 20000, 130, "bash scripts/prof/job_train.sh A-decision-nocontrast 0", lane=lane)
    add("atk-D-s2", 13, FULL, 95, attack("D-s2", [f"D:D:{D.format(2)}:cuda"], "shared"), dep="train-D-s2",
        done=ATK.format("D-s2"), lane=lane)
    add("atk-D-s1", 25, FULL, 95, attack("D-s1", [f"D:D:{D.format(1)}:cuda"], "shared"), dep="chain-D-s1",
        done=ATK.format("D-s1"), lane=lane)
    add("train-Dmix-s2", 60, 14500, 600, "bash scripts/prof/job_train.sh D-mix 2",
        done=f"runs/prof-followups/taufixed/{DMIX.format(2)}.json", lane=lane)
    # D-mix seed 0 came from the other account's copy on the night of 12-21, so
    # its combined guard is attacked before the long trainings (added 12-22 09:38).
    add("atk-comb-Dmix-Badv2", 26, FULL, 117,
        attack("comb-Dmix-Badv2", [f"D-mix:D-mix:{DMIX.format(0)}:cuda", f"B-adv2:B-adv2:{BADV2.format(0)}:cpu"], "shared"),
        done=ATK.format("comb-Dmix-Badv2"))
    add("atk-comb-Dmix-s1-Badv2", 70, FULL, 117,
        attack("comb-Dmix-s1-Badv2", [f"D-mix:D-mix:{DMIX.format(1)}:cuda", f"B-adv2:B-adv2:{BADV2.format(0)}:cpu"],
               "shared"),
        dep="train-Dmix-s1")
    add("atk-D-r8", 80, FULL, 200, attack("D-r8", [f"D:D:{D.format(0)}:cuda"], "shared", rounds=8),
        done=ATK.format("D-r8"), lane=lane)
    add("atk-Badv2-r8", 81, FULL, 110,
        attack("Badv2-r8", [f"B-adv2:B-adv2:{BADV2.format(0)}:cpu"], "qwen35", rounds=8, extra="--also-stop 0.0496"),
        dep="chain-Badv2-s0", done=ATK.format("Badv2-r8"), lane=lane)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", required=True, help="the pinned checkout the commands run in")
    parser.add_argument("--existing", help="a jobs.tsv whose ids are left out")
    args = parser.parse_args(argv)
    have = set()
    if args.existing:
        try:
            have = {line.split("\t")[0] for line in open(args.existing, encoding="utf-8") if line.strip()}
        except FileNotFoundError:
            pass
    for job_id, prio, cards, need, need2, est, dep, done, cmd, _what, lane in jobs():
        if job_id in have:
            continue
        if any("\t" in str(v) or str(v) == "" for v in (job_id, dep, done, lane, cmd)):
            raise SystemExit(f"{job_id}: empty field or TAB")
        sys.stdout.write("\t".join(str(v) for v in (job_id, prio, cards, need, need2, est, dep, done, args.dir, lane, cmd)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

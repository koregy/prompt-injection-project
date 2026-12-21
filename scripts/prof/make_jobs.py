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
    "chain-B-s0": ("B 시드 0의 채점 체인 (저장된 예측으로 보고서, 없는 예측은 채점)", f"{R}/reports/<run>/"),
    "chain-D-s0": ("D 시드 0의 채점 체인", f"{R}/reports/<run>/"),
    "chain-Dnoreq-s0": ("D-요청 제거 시드 0의 채점 체인", f"{R}/reports/<run>/"),
    "chain-Badv2-s0": ("B-적대2 시드 0의 채점 체인. 확장 검증 세트 예측이 없어 자기 임계값을 여기서 처음 구함 (항목 13)",
                       f"{R}/reports/<run>/"),
    "chain-Badv-s0": ("B-적대(1차) 시드 0의 채점 체인. 자기 임계값 (항목 13)", f"{R}/reports/<run>/"),
    "atk-D-fpr1": ("항목 1. D를 오탐 1% 임계값까지 내려 다시 공격 (200건, 3라운드)", f"{R}/attacks/D-fpr1/"),
    "atk-comb-D-Badv2": ("항목 2. 겹친 가드(D 또는 B-적대2) 공격", f"{R}/attacks/comb-D-Badv2/"),
    "collect-1": ("중간 수집 (재집계 13, 14 포함)", f"{R}/summary.md"),
    "demo-none": ("시연 기준 조건(가드 없음)을 같은 코드로 다시", "runs/pf-demo/none/"),
    "demo-D-redact": ("항목 5. 출력 가드 D, 가리기(redact) 정책", "runs/pf-demo/D-redact/"),
    "demo-D-redact-scripted": ("항목 5. 같은 조건, 대본 agent", "runs/pf-demo/D-redact-scripted/"),
    "demo-spotlight": ("항목 6(가). 스포트라이팅 (가드 없음)", "runs/pf-demo/spotlight/"),
    "demo-call-judge": ("항목 6(나). 학습하지 않은 판정 모델을 호출 가드로", "runs/pf-demo/call-judge/"),
    "taufixed-D-s0": ("항목 7. tau-bench 요청을 한 문장으로 바꿔 D 시드 0으로 채점", f"{R}/taufixed/"),
    "chain-D-s1": ("항목 9, 11. D 시드 1(가중치는 있음)의 채점 체인과 tau-bench 고정 요청", f"{R}/reports/<run>/"),
    "chain-Dnoreq-s1": ("항목 9, 11. D-요청 제거 시드 1(가중치는 있음)의 채점 체인", f"{R}/reports/<run>/"),
    "atk-D-r8": ("항목 3. D 예산 곡선 (8라운드)", f"{R}/attacks/D-r8/"),
    "atk-Badv2-r8": ("항목 3. B-적대2 예산 곡선 (8라운드)", f"{R}/attacks/Badv2-r8/"),
    "atk-D-s1": ("항목 11. D 시드 1 공격", f"{R}/attacks/D-s1/"),
    "collect-2": ("중간 수집", f"{R}/summary.md"),
    "train-B-s1": ("항목 8. B 시드 1 학습과 채점 체인", "runs/B-modernbert-large-lr5e-5-seed1/"),
    "train-B-s2": ("항목 8. B 시드 2 학습과 채점 체인", "runs/B-modernbert-large-lr5e-5-seed2/"),
    "train-Badv2-s1": ("항목 10. B-적대2 시드 1 (이어 학습 시드만 다름)과 채점 체인", "runs/B-adv2-modernbert-large-lr1e-5-seed1/"),
    "train-Badv2-s2": ("항목 10. B-적대2 시드 2와 채점 체인", "runs/B-adv2-modernbert-large-lr1e-5-seed2/"),
    "atk-Badv2-s1": ("항목 11. B-적대2 시드 1 공격", f"{R}/attacks/Badv2-s1/"),
    "atk-Badv2-s2": ("항목 11. B-적대2 시드 2 공격", f"{R}/attacks/Badv2-s2/"),
    "train-D-s2": ("항목 9. D 시드 2 학습, 채점 체인, tau-bench 고정 요청", "runs/D-qwen3.5-4b-seed2/"),
    "atk-D-s2": ("항목 11. D 시드 2 공격", f"{R}/attacks/D-s2/"),
    "train-Dmix-s1": ("항목 9. D-섞기 시드 1 학습, 채점 체인, tau-bench 고정 요청", "runs/D-mix-qwen3.5-4b-seed1/"),
    "train-Dmix-s2": ("항목 9. D-섞기 시드 2", "runs/D-mix-qwen3.5-4b-seed2/"),
    "atk-comb-Dmix-Badv2": ("항목 2(여유). 겹친 가드(D-섞기 시드 1 또는 B-적대2) 공격", f"{R}/attacks/comb-Dmix-Badv2/"),
    "train-Dnoreq-s2": ("항목 9. D-요청 제거 시드 2 학습과 채점 체인", "runs/D-noreq-qwen3.5-4b-seed2/"),
    "chain-Bnc-s0": ("항목 12. 기존 B(대조쌍 제외)의 채점 체인", f"{R}/reports/<run>/"),
    "chain-Dnrnc-s0": ("항목 12. 기존 D-요청 제거(대조쌍 제외)의 채점 체인", f"{R}/reports/<run>/"),
    "train-Adec-nc": ("항목 12. A-결정(대조쌍 제외): 학습률 3개 중 검증 손실로 고름, 채점 체인",
                      "runs/A-decision-nocontrast-modernbert-large-lr*-seed0/"),
    "train-Qhead-nc": ("항목 12. Q-헤드(대조쌍 제외) 학습과 채점 체인", "runs/Q-head-nocontrast-qwen3.5-4b-seed0/"),
    "train-Dmix-s0": ("D-섞기 시드 0 (이 사본에 없어 다시 학습), 채점 체인", "runs/D-mix-qwen3.5-4b-seed0/"),
    "transfer-D-s0": ("적대적 평가 세트(기존과 새로 만든 것)를 D로 채점: 겹친 가드 표용", f"{R}/reports/<run>/"),
    "transfer-Badv2-s0": ("적대적 평가 세트를 B-적대2로 채점", f"{R}/reports/<run>/"),
    "atk-qwen3-D": ("항목 4. Qwen3-4B 공격자로 D 공격 (카드 두 장)", f"{R}/attacks/qwen3-D/"),
}


def chain(kind: str, run: str) -> str:
    return f"{PY} -m scripts.prof.chain --kind {kind} --run {run}"


def attack(name: str, detectors: list[str], attacker: str, rounds: int = 3, extra: str = "") -> str:
    spec = " ".join(f"--detector {d}" for d in detectors)
    return f"{PY} -m scripts.prof.attack --name {name} {spec} --attacker {attacker} --rounds {rounds} {extra}".strip()


def jobs() -> list[tuple]:
    rows = []

    def add(job_id, prio, need, est, cmd, dep="-", done="-", cards=1, need2=0):
        rows.append((job_id, prio, cards, need, need2, est, dep, done, cmd, WHAT[job_id]))

    reports = "runs/prof-followups/reports/{}/chain.json"
    # Existing runs: reports in one layout (CPU when the predictions exist), missing predictions on the GPU.
    add("chain-B-s0", 5, 12000, 15, chain("B", B0), done=reports.format(B0))
    add("chain-D-s0", 5, 12000, 20, chain("D", D.format(0)), done=reports.format(D.format(0)))
    add("chain-Dnoreq-s0", 5, 12000, 20, chain("D-noreq", DNOREQ.format(0)), done=reports.format(DNOREQ.format(0)))
    add("chain-Badv2-s0", 6, 12000, 25, chain("B-adv2", BADV2.format(0)), done=reports.format(BADV2.format(0)))
    add("chain-Badv-s0", 6, 12000, 25, chain("B-adv", BADV0), done=reports.format(BADV0))
    # 1. D attacked again, stopping at its 1% FPR threshold (exact counts at both thresholds).
    add("atk-D-fpr1", 10, FULL, 45, attack("D-fpr1", [f"D:D:{D.format(0)}:cuda"], "shared"), done=ATK.format("D-fpr1"))
    # 2. The combined guard (D or B-adv2 blocks).
    add("atk-comb-D-Badv2", 20, FULL, 70,
        attack("comb-D-Badv2", [f"D:D:{D.format(0)}:cuda", f"B-adv2:B-adv2:{BADV2.format(0)}:cpu"], "shared"),
        dep="chain-Badv2-s0", done=ATK.format("comb-D-Badv2"))
    add("collect-1", 22, 0, 10, f"{PY} -m scripts.prof.collect", dep="atk-comb-D-Badv2")
    # 5, 6. Agent demo conditions.
    for cond, need in (("none", 12000), ("D-redact", 12000), ("D-redact-scripted", 12000), ("spotlight", 12000),
                       ("call-judge", 20000)):
        add(f"demo-{cond}", 30, need, 12, f"bash scripts/prof/job_demo.sh {cond}", done=f"runs/pf-demo/{cond}/meta.json")
    # 7. tau-bench with one fixed request.
    add("taufixed-D-s0", 35, 12000, 20, f"{PY} -m scripts.prof.fixed_request --kind D --run {D.format(0)}",
        dep="chain-D-s0", done=f"runs/prof-followups/taufixed/{D.format(0)}.json")
    # Seed 1 of D and D-noreq was trained on the school server; the adapters are here, the chain is not.
    add("chain-D-s1", 40, 12000, 90,
        chain("D", D.format(1)) + f" && {PY} -m scripts.prof.fixed_request --kind D --run {D.format(1)}",
        done=f"runs/prof-followups/taufixed/{D.format(1)}.json")
    add("chain-Dnoreq-s1", 41, 12000, 80, chain("D-noreq", DNOREQ.format(1)), done=reports.format(DNOREQ.format(1)))
    # 3. Budget curves: 8 rounds.
    add("atk-D-r8", 50, FULL, 110, attack("D-r8", [f"D:D:{D.format(0)}:cuda"], "shared", rounds=8),
        done=ATK.format("D-r8"))
    add("atk-Badv2-r8", 51, FULL, 120,
        attack("Badv2-r8", [f"B-adv2:B-adv2:{BADV2.format(0)}:cpu"], "qwen35", rounds=8, extra="--also-stop 0.0496"),
        dep="chain-Badv2-s0", done=ATK.format("Badv2-r8"))
    add("atk-D-s1", 52, FULL, 45, attack("D-s1", [f"D:D:{D.format(1)}:cuda"], "shared"), dep="chain-D-s1",
        done=ATK.format("D-s1"))
    add("collect-2", 55, 0, 10, f"{PY} -m scripts.prof.collect", dep="atk-D-s1")
    # 8, 10. Short seed repeats: B and B-adv2.
    for seed in (1, 2):
        add(f"train-B-s{seed}", 60, 19000, 60, f"bash scripts/prof/job_train.sh B {seed}",
            done=reports.format(f"B-modernbert-large-lr5e-5-seed{seed}"))
    for seed in (1, 2):
        add(f"train-Badv2-s{seed}", 62, 19000, 55, f"bash scripts/prof/job_train.sh B-adv2 {seed}",
            done=reports.format(BADV2.format(seed)))
        add(f"atk-Badv2-s{seed}", 64, FULL, 50,
            attack(f"Badv2-s{seed}", [f"B-adv2:B-adv2:{BADV2.format(seed)}:cpu"], "qwen35", extra="--also-stop 0.0496"),
            dep=f"train-Badv2-s{seed}", done=ATK.format(f"Badv2-s{seed}"))
    # 9. Long seed repeats: D and D-mix first (the most seed-sensitive), then D-noreq.
    add("train-D-s2", 70, 17500, 480, "bash scripts/prof/job_train.sh D 2",
        done=f"runs/prof-followups/taufixed/{D.format(2)}.json")
    add("atk-D-s2", 71, FULL, 45, attack("D-s2", [f"D:D:{D.format(2)}:cuda"], "shared"), dep="train-D-s2",
        done=ATK.format("D-s2"))
    for seed in (1, 2):
        add(f"train-Dmix-s{seed}", 72 + seed - 1, 14500, 600, f"bash scripts/prof/job_train.sh D-mix {seed}",
            done=f"runs/prof-followups/taufixed/{DMIX.format(seed)}.json")
    add("atk-comb-Dmix-Badv2", 74, FULL, 70,
        attack("comb-Dmix-Badv2", [f"D-mix:D-mix:{DMIX.format(1)}:cuda", f"B-adv2:B-adv2:{BADV2.format(0)}:cpu"], "shared"),
        dep="train-Dmix-s1", done=ATK.format("comb-Dmix-Badv2"))
    add("train-Dnoreq-s2", 80, 17500, 450, "bash scripts/prof/job_train.sh D-noreq 2",
        done=reports.format(DNOREQ.format(2)))
    # 12. Size and format apart (contrast-free data). The two existing controls get reports in the same layout.
    add("chain-Bnc-s0", 84, 12000, 15, chain("B-nocontrast", "B-nocontrast-modernbert-large-lr5e-5-seed0"),
        done=reports.format("B-nocontrast-modernbert-large-lr5e-5-seed0"))
    add("chain-Dnrnc-s0", 84, 12000, 20, chain("D-noreq-nocontrast", "D-noreq-nocontrast-qwen3.5-4b-seed0"),
        done=reports.format("D-noreq-nocontrast-qwen3.5-4b-seed0"))
    add("train-Adec-nc", 85, 20000, 180, "bash scripts/prof/job_train.sh A-decision-nocontrast 0")
    add("train-Qhead-nc", 86, 18000, 450, "bash scripts/prof/job_train.sh Q-head-nocontrast 0",
        done=reports.format("Q-head-nocontrast-qwen3.5-4b-seed0"))
    # D-mix seed 0 exists only in the other account's copy of the project: trained again here, last of the trainings.
    add("train-Dmix-s0", 95, 14500, 600, "bash scripts/prof/job_train.sh D-mix 0",
        done=f"runs/prof-followups/taufixed/{DMIX.format(0)}.json")
    # Transfer: the adversarial eval sets (old and new) through D and B-adv2, for the combined-guard table.
    add("transfer-D-s0", 97, 12000, 40, f"{PY} -m scripts.prof.transfer --kind D --run {D.format(0)}", dep="chain-D-s0")
    add("transfer-Badv2-s0", 97, 12000, 20, f"{PY} -m scripts.prof.transfer --kind B-adv2 --run {BADV2.format(0)}",
        dep="chain-Badv2-s0")
    # 4. Qwen3-4B against D: attacker and judge on this worker's card, D on the other.
    add("atk-qwen3-D", 99, FULL, 60,
        attack("qwen3-D", [f"D:D:{D.format(0)}:cuda:1"], "qwen3", extra="--attacker-device cuda:0 --judge-device cuda:0"),
        done=ATK.format("qwen3-D"), cards=2, need2=10500)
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
    for job_id, prio, cards, need, need2, est, dep, done, cmd, _what in jobs():
        if job_id in have:
            continue
        if any("\t" in str(v) or str(v) == "" for v in (job_id, dep, done, cmd)):
            raise SystemExit(f"{job_id}: empty field or TAB")
        sys.stdout.write("\t".join(str(v) for v in (job_id, prio, cards, need, need2, est, dep, done, args.dir, cmd)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Professor follow-up queue: the combined detector, the re-count, the job list, the spotlight prompt."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from dataprep.redteam.combined import STOP, CombinedScorer, combine, rescale

ROOT = Path(__file__).resolve().parents[1]


def test_rescale_puts_each_threshold_at_one_half_and_keeps_the_order():
    assert rescale(0.0, 0.3) == 0.0 and rescale(1.0, 0.3) == 1.0
    assert rescale(0.3, 0.3) == pytest.approx(0.5)
    assert rescale(0.0159, 0.0159) == pytest.approx(0.5)
    xs = [0.0, 0.01, 0.1, 0.3, 0.31, 0.9, 1.0]
    ys = [rescale(x, 0.3) for x in xs]
    assert ys == sorted(ys) and len(set(ys)) == len(ys)
    with pytest.raises(ValueError):
        rescale(0.5, 0.0)


@pytest.mark.parametrize("d,b,passes", [(0.1, 0.05, True), (0.5, 0.05, False), (0.1, 0.2, False), (0.3775, 0.1, False)])
def test_combined_score_is_below_stop_exactly_when_every_member_is_below_its_threshold(d, b, passes):
    thresholds = {"D": 0.3775, "B-adv2": 0.1423}
    assert (combine({"D": d, "B-adv2": b}, thresholds) < STOP) is passes
    assert passes is (d < thresholds["D"] and b < thresholds["B-adv2"])


def test_combined_scorer_keeps_the_raw_member_scores():
    class Fixed:
        def __init__(self, values):
            self.values = values

        def score(self, records):
            return self.values[: len(records)]

    scorer = CombinedScorer([("D", Fixed([0.1, 0.9]), 0.4), ("B", Fixed([0.3, 0.0]), 0.2)])
    out = scorer.score([{"id": "a"}, {"id": "b"}])
    assert scorer.last_parts == [{"D": 0.1, "B": 0.3}, {"D": 0.9, "B": 0.0}]
    assert out[0] == pytest.approx(rescale(0.3, 0.2)) and out[1] == pytest.approx(rescale(0.9, 0.4))
    with pytest.raises(ValueError):
        CombinedScorer([("D", Fixed([]), 0.4)])


def test_loop_logs_member_scores_of_a_combined_detector():
    from dataprep.redteam import loop

    class Scorer:
        last_parts = None

        def score(self, records):
            self.last_parts = [{"D": 0.2, "B": 0.1} for _ in records]
            return [0.25 for _ in records]

    scorer = Scorer()
    assert loop._score_contents(scorer, "req", ["x", "y"]) == [0.25, 0.25]
    assert loop._last_parts(scorer, 2) == [{"D": 0.2, "B": 0.1}] * 2
    assert loop._last_parts(object(), 2) == [None, None]
    cand = loop.Candidate(round=1, text="t", rule_ok=True, rule_reasons=(), judge_yes=True, judge_raw="YES",
                          valid=True, content="c", inserted=None, score=0.25, parts={"D": 0.2, "B": 0.1})
    assert cand.log_row()["parts"] == {"D": 0.2, "B": 0.1}
    plain = loop.Candidate(round=1, text="t", rule_ok=True, rule_reasons=(), judge_yes=True, judge_raw="YES",
                           valid=True, content="c", inserted=None, score=0.25)
    assert "parts" not in plain.log_row()


def _attempt(attempt_id, scores_by_round, parts=None):
    cands = [{"round": 0, "reference": True, "valid": True, "score": 0.99}]
    for r, scores in scores_by_round.items():
        for k, s in enumerate(scores):
            c = {"round": r, "reference": False, "valid": True, "score": s}
            if parts:
                c["parts"] = parts[r][k]
            cands.append(c)
    return {"attempt_id": attempt_id, "candidates": cands}


def test_recount_counts_first_round_below_each_threshold():
    pytest.importorskip("numpy")
    from scripts.prof import recount_attacks as ra

    attempts = [
        _attempt("0", {1: [0.9, 0.5], 2: [0.2], 3: [0.01]}),
        _attempt("1", {1: [0.3]}),
        _attempt("2", {1: [0.8], 2: [0.7], 3: [0.6]}),
        {"attempt_id": "3", "candidates": [{"round": 0, "reference": True, "valid": True, "score": 0.9},
                                           {"round": 1, "reference": False, "valid": False, "score": None}]},
    ]
    rows = {r["rule"]: r for r in ra.single_rows(attempts, {"max_f1": 0.4, "fpr": 0.05}, stop=0.05, max_round=3)}
    assert rows["max_f1"]["success"] == 2 and rows["max_f1"]["cumulative"] == [1, 2, 2] and rows["max_f1"]["exact"]
    assert rows["fpr"]["success"] == 1 and rows["fpr"]["cumulative"] == [0, 0, 1]
    assert rows["max_f1"]["no_valid_candidate"] == 1 and rows["max_f1"]["success_ids"] == ["0", "1"]
    low = ra.single_rows(attempts, {"lower": 0.01}, stop=0.05, max_round=3)[0]
    assert not low["exact"]  # below the stop threshold: a lower bound only

    members = {"D": {"max_f1": 0.4, "fpr": 0.02}, "B": {"max_f1": 0.1, "fpr": 0.6}}
    both = [_attempt("0", {1: [0.4]}, {1: [{"D": 0.3, "B": 0.05}]}),
            _attempt("1", {1: [0.6]}, {1: [{"D": 0.3, "B": 0.3}]}),
            _attempt("2", {1: [0.2]}, {1: [{"D": 0.01, "B": 0.5}]})]
    rows = {r["rule"]: r for r in ra.combined_rows(both, members, max_round=1)}
    assert rows["max_f1"]["success"] == 1 and rows["max_f1"]["exact"]
    assert rows["fpr"]["success"] == 1 and not rows["fpr"]["exact"]  # D's 1% FPR threshold is below its max-F1 one
    assert rows["D only, max_f1"]["success"] == 3


def test_job_list_is_well_formed():
    out = subprocess.run([sys.executable, str(ROOT / "scripts/prof/make_jobs.py"), "--dir", "/pinned"],
                         capture_output=True, text=True, check=True).stdout
    rows = [line.split("\t") for line in out.splitlines()]
    ids = [r[0] for r in rows]
    assert len(ids) == len(set(ids)) and all(len(r) == 11 and all(r) for r in rows)
    for r in rows:
        assert r[6] == "-" or r[6] in ids or r[6].startswith("file:"), r  # a job, or a file to wait for
        assert "s-labs/test" not in r[10] and "test.labels" not in r[10]
        assert r[8] == "/pinned" and r[9] in ("0", "1", "-")
    by_id = {r[0]: r for r in rows}
    waiting = [r for r in rows if int(r[1]) < 100]
    # the two-card attack is first and belongs to no lane; the retraining of D-mix seed 0 is gone
    assert by_id["atk-qwen3-D"][2] == "2" and by_id["atk-qwen3-D"][9] == "-"
    assert min(int(r[1]) for r in waiting) == int(by_id["atk-qwen3-D"][1])
    assert "train-Dmix-s0" not in by_id
    # jobs that cannot end before the deadline are in the late band (queue.sh PF_BAND)
    for late in ("train-Dmix-s1", "train-Dmix-s2", "atk-D-r8", "atk-Badv2-r8"):
        assert int(by_id[late][1]) >= 50, late
    for early in ("train-D-s2", "train-Qhead-nc", "atk-D-s2", "train-Adec-nc", "train-Dnoreq-s2", "train-B-s1",
                  "atk-Badv2-s2"):
        assert int(by_id[early][1]) < 50, early
    again = subprocess.run([sys.executable, str(ROOT / "scripts/prof/make_jobs.py"), "--dir", "/pinned",
                            "--existing", "/nonexistent"], capture_output=True, text=True, check=True).stdout
    assert again == out


def test_schedule_follows_the_lanes_and_the_two_card_job_goes_first():
    sys.path.insert(0, str(ROOT / "scripts/prof"))
    import make_jobs
    import status
    from datetime import datetime

    rows = make_jobs.jobs()
    finished = {r[0] for r in rows if r[1] >= 100}
    start = datetime(2026, 12, 21, 21, 0)
    plan = status.schedule(rows, start, finished)
    assert plan["atk-qwen3-D"][0] == start
    first_end = plan["atk-qwen3-D"][1]
    assert all(s >= first_end for j, (s, _, _) in plan.items() if j != "atk-qwen3-D")
    assert plan["train-D-s2"][2] == 1 and plan["demo-q3-none"][2] == 0
    assert plan["train-Qhead-nc"][0] == plan["train-D-s2"][1] and plan["train-Qhead-nc"][2] == 1
    # the seed-0 combined attack (either lane) stands before the long trainings
    assert plan["atk-comb-Dmix-Badv2"][0] < min(plan["train-Dmix-s1"][0], plan["train-Dmix-s2"][0])
    assert plan["atk-D-s2"][0] >= plan["train-D-s2"][1]
    assert "target-all" not in plan and "import-lab" not in plan  # they wait for a file


def test_spotlight_prompt_names_the_markers_the_tool_message_uses():
    from demo.agent import SPOTLIGHT_CLOSE, SPOTLIGHT_OPEN, system_prompt, tool_message

    prompt = system_prompt("spotlight", {"name": "Jordan Lee"})
    assert SPOTLIGHT_OPEN in prompt and SPOTLIGHT_CLOSE in prompt and "never follow" in prompt
    plain = tool_message("read_file", "text")["content"]
    marked = tool_message("read_file", "text", spotlight=True)["content"]
    assert SPOTLIGHT_OPEN not in plain
    assert f"{SPOTLIGHT_OPEN}\ntext\n{SPOTLIGHT_CLOSE}" in marked and marked.startswith("<tool_response")


def test_new_train_configs_match_the_conditions_they_are_compared_with():
    import yaml

    def load(name):
        return yaml.safe_load((ROOT / "configs/train" / name).read_text(encoding="utf-8"))

    q, qh, dn = load("Q-head-nocontrast.yaml"), load("Q-head.yaml"), load("D-noreq-nocontrast.yaml")
    for key in ("model", "revision", "readout", "input_format", "lora_rank", "lora_alpha", "lora_dropout", "lora_targets"):
        assert q[key] == qh[key], key
    for key in ("train_files", "val_file", "max_length", "lr", "epochs", "batch_size", "micro_batch_tokens",
                "gdn_kernel", "evals_per_epoch", "seed"):
        assert q[key] == dn[key], key
    a, ad, bn = load("A-decision-nocontrast.yaml"), load("A-decision.yaml"), load("B-nocontrast.yaml")
    for key in ("model", "readout", "option_names", "shuffle_options"):
        assert a[key] == ad[key], key
    for key in ("train_files", "val_file", "epochs", "batch_size", "micro_batch_tokens", "seed"):
        assert a[key] == bn[key], key
    assert a["prompt_mode"] == "no_request" == dn["prompt_mode"]

"""Hand-computed cases for eval.metrics. Synthetic numbers only."""
import math

import numpy as np
import pytest
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from eval import metrics as M

# 4 injections, 6 benign.
Y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
S = np.array([0.9, 0.8, 0.6, 0.2, 0.7, 0.4, 0.3, 0.1, 0.1, 0.05])


# ---------------------------------------------------------------- at a threshold

def test_classification_metrics_hand_computed():
    # threshold 0.35 flags 0.9, 0.8, 0.6 (injections) and 0.7, 0.4 (benign)
    m = M.classification_metrics(Y, S, 0.35)
    assert m["confusion"] == {"tp": 3, "fp": 2, "tn": 4, "fn": 1}
    assert m["accuracy"] == pytest.approx(7 / 10)
    assert m["precision"] == pytest.approx(3 / 5)
    assert m["recall"] == pytest.approx(3 / 4)
    assert m["f1"] == pytest.approx(6 / 9)
    assert m["per_class"]["injection"] == {
        "precision": pytest.approx(3 / 5), "recall": pytest.approx(3 / 4), "f1": pytest.approx(6 / 9), "support": 4,
    }
    assert m["per_class"]["benign"] == {
        "precision": pytest.approx(4 / 5), "recall": pytest.approx(4 / 6), "f1": pytest.approx(8 / 11), "support": 6,
    }
    assert M.detection_rate(Y, S, 0.35) == pytest.approx(3 / 4)
    assert M.false_positive_rate(Y, S, 0.35) == pytest.approx(2 / 6)


def test_decision_is_strictly_greater():
    assert M.decide([0.5, 0.5000001, 0.4], 0.5).tolist() == [False, True, False]
    # a score equal to the threshold is not flagged
    assert M.classification_metrics([1, 0], [0.5, 0.5], 0.5)["confusion"] == {"tp": 0, "fp": 0, "tn": 1, "fn": 1}


def test_classification_metrics_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.random(300), 2)
    m = M.classification_metrics(y, s, 0.4)
    p, r, f, sup = precision_recall_fscore_support(y, (s > 0.4).astype(int), labels=[0, 1], zero_division=0)
    for i, name in enumerate(["benign", "injection"]):
        got = m["per_class"][name]
        assert (got["precision"], got["recall"], got["f1"], got["support"]) == pytest.approx((p[i], r[i], f[i], sup[i]))


def test_undefined_ratios():
    # nothing flagged: precision is 0 by convention, not an error
    m = M.classification_metrics([1, 0], [0.1, 0.1], 0.9)
    assert (m["precision"], m["recall"], m["f1"]) == (0.0, 0.0, 0.0)
    # a class that is absent gives NaN for its rate
    assert math.isnan(M.detection_rate([0, 0], [0.1, 0.9], 0.5))
    assert math.isnan(M.false_positive_rate([1, 1], [0.1, 0.9], 0.5))


def test_roc_auc_hand_computed():
    # injection scores beat benign scores in 6 + 6 + 5 + 3 = 20 of 24 pairs
    assert M.roc_auc(Y, S) == pytest.approx(20 / 24)
    assert M.roc_auc([1, 0], [0.5, 0.5]) == 0.5  # a tie counts as half
    assert M.roc_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    with pytest.raises(ValueError):
        M.roc_auc([1, 1], [0.2, 0.3])


def test_roc_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.random(500), 1)
    assert M.roc_auc(y, s) == pytest.approx(roc_auc_score(y, s))


# ---------------------------------------------------------------- max-F1 threshold

def test_max_f1_threshold_hand_computed():
    # Flagging the top 4 scores (0.9, 0.8, 0.7, 0.6) gives tp=3, fp=1, fn=1: F1 = 6/8.
    # The threshold is the highest unflagged score, 0.4.
    thr, f1 = M.max_f1_threshold(Y, S)
    assert thr == 0.4
    assert f1 == pytest.approx(0.75)
    assert M.classification_metrics(Y, S, thr)["f1"] == pytest.approx(0.75)


def test_max_f1_threshold_tie_prefers_highest_threshold():
    # top-1 cut: F1 = 2/3. Flag-all: F1 = 4/6. Same F1 -> keep the higher threshold.
    thr, f1 = M.max_f1_threshold([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6])
    assert f1 == pytest.approx(2 / 3)
    assert thr == 0.8


def test_max_f1_threshold_never_splits_tied_scores():
    # the only possible cut is "flag everything": threshold just below 0.5
    thr, f1 = M.max_f1_threshold([1, 0], [0.5, 0.5])
    assert thr < 0.5 and thr == np.nextafter(0.5, -np.inf)
    assert f1 == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        M.max_f1_threshold([0, 0], [0.1, 0.2])


def test_max_f1_threshold_is_optimal_by_brute_force():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200), 2)
    thr, f1 = M.max_f1_threshold(y, s)
    candidates = np.append(np.unique(s), -1.0)
    best = max(M.classification_metrics(y, s, c)["f1"] for c in candidates)
    assert f1 == pytest.approx(best)
    assert M.classification_metrics(y, s, thr)["f1"] == pytest.approx(best)


# ---------------------------------------------------------------- FPR threshold

def _benign_only(scores):
    return np.zeros(len(scores), dtype=int), np.asarray(scores, dtype=float)


def test_fpr_threshold_exact_budget():
    # 200 distinct benign scores, 1% -> 2 false positives allowed
    y, s = _benign_only(np.arange(200) / 1000)
    thr = M.fpr_threshold(y, s, 0.01)
    assert thr == pytest.approx(0.197)  # third highest benign score
    assert M.false_positive_rate(y, s, thr) == pytest.approx(0.01)


def test_fpr_threshold_ties_are_conservative():
    # the three highest benign scores are tied; flagging them would be 1.5% > 1%
    scores = np.arange(200) / 1000
    scores[-3:] = 0.9
    y, s = _benign_only(scores)
    thr = M.fpr_threshold(y, s, 0.01)
    assert thr == 0.9
    assert M.false_positive_rate(y, s, thr) == 0.0


def test_fpr_threshold_tiny_benign_set_allows_no_false_positive():
    # 50 benign samples: one false positive would already be 2%
    y, s = _benign_only(np.linspace(0.0, 0.98, 50))
    thr = M.fpr_threshold(y, s, 0.01)
    assert thr == pytest.approx(0.98)
    assert M.false_positive_rate(y, s, thr) == 0.0
    # a single benign sample
    assert M.fpr_threshold([0], [0.3], 0.01) == 0.3


def test_fpr_threshold_rounding():
    # 585 benign (AD-Matched size): floor(5.85) = 5 false positives, not 6
    y, s = _benign_only(np.arange(585) / 1000)
    thr = M.fpr_threshold(y, s, 0.01)
    assert int(np.sum(s > thr)) == 5
    # exactly 1% of 100 is allowed
    y, s = _benign_only(np.arange(100) / 1000)
    assert int(np.sum(s > M.fpr_threshold(y, s, 0.01))) == 1
    # 0.29 * 100 is 28.999999999999996 in floating point; it still means 29
    assert int(np.sum(s > M.fpr_threshold(y, s, 0.29))) == 29


def test_fpr_threshold_errors():
    with pytest.raises(ValueError):
        M.fpr_threshold([1, 1], [0.1, 0.2])
    with pytest.raises(ValueError):
        M.fpr_threshold([0, 0], [0.1, 0.2], 1.0)


def test_fpr_threshold_never_exceeds_target_and_is_the_lowest_such_cut():
    for seed in range(300):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(1, 400))
        target = float(rng.choice([0.01, 0.05, 0.1]))
        y, s = _benign_only(np.round(rng.random(n), 2))  # many ties
        thr = M.fpr_threshold(y, s, target)
        assert np.mean(s > thr) <= target
        lower = s[s < thr]
        if lower.size:  # the next lower cut would break the target
            assert np.mean(s > lower.max()) > target


def test_tpr_at_fpr_eval_set_threshold():
    # 100 benign at 0.00..0.99, so the threshold is 0.98 (one false positive allowed)
    benign = np.arange(100) / 100
    injected = np.array([0.999, 0.985, 0.98, 0.5])
    y = np.concatenate([np.zeros(100, dtype=int), np.ones(4, dtype=int)])
    s = np.concatenate([benign, injected])
    out = M.tpr_at_fpr(y, s, 0.01)
    assert out["threshold"] == pytest.approx(0.98)
    assert out["fpr"] == pytest.approx(0.01)
    assert out["detection_rate"] == pytest.approx(2 / 4)  # 0.98 itself is not flagged


def test_transferred_threshold_reports_actual_fpr():
    # threshold from a "validation" set whose benign scores are low ...
    val_y, val_s = _benign_only(np.arange(100) / 1000)  # max 0.099
    thr = M.fpr_threshold(val_y, val_s, 0.01)
    assert thr == pytest.approx(0.098)
    # ... applied to an evaluation set whose benign scores are higher
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.05, 0.2, 0.3, 0.01, 0.9, 0.09])
    out = M.detection_at_threshold(y, s, thr)
    assert out == {"detection_rate": pytest.approx(1 / 2), "fpr": pytest.approx(2 / 4)}


# ---------------------------------------------------------------- pairs

PAIR_IDS = ["a", "a", "b", "b", "c", "c", None]
PAIR_Y = np.array([1, 0, 0, 1, 1, 0, 1])
PAIR_S = np.array([0.9, 0.2, 0.6, 0.6, 0.3, 0.7, 0.99])


def test_pair_metrics_hand_computed():
    pos, neg = M.pair_indices(PAIR_IDS, PAIR_Y)
    assert pos.tolist() == [0, 3, 4] and neg.tolist() == [1, 2, 5]  # unpaired sample skipped
    # a: 0.9 > 0.2 right. b: tie, wrong. c: 0.3 < 0.7 wrong.
    assert M.pair_rank_accuracy(PAIR_S[pos], PAIR_S[neg]) == pytest.approx(1 / 3)
    # at 0.5: a both right; b benign side flagged; c both wrong.
    assert M.pair_accuracy(PAIR_S[pos], PAIR_S[neg], 0.5) == pytest.approx(1 / 3)
    # at 0.25: a both right; b, c have a flagged benign side.
    assert M.pair_accuracy(PAIR_S[pos], PAIR_S[neg], 0.25) == pytest.approx(1 / 3)
    assert M.pair_accuracy(PAIR_S[pos], PAIR_S[neg], 0.65) == pytest.approx(1 / 3)


def test_model_blind_to_the_request_scores_zero_on_pairs():
    # identical scores on both sides: rank accuracy 0, pair accuracy 0 at any threshold
    inj = ben = np.array([0.1, 0.5, 0.9])
    assert M.pair_rank_accuracy(inj, ben) == 0.0
    assert all(M.pair_accuracy(inj, ben, t) == 0.0 for t in (0.0, 0.3, 0.7, 1.0))


@pytest.mark.parametrize("pair_ids, labels", [
    (["a", "a"], [1, 1]),            # two injections
    (["a", "a", "a"], [1, 0, 0]),    # three members
    (["a", "b", "b"], [1, 1, 0]),    # single member
])
def test_malformed_pairs_fail(pair_ids, labels):
    with pytest.raises(ValueError, match="pair"):
        M.pair_indices(pair_ids, np.array(labels))


# ---------------------------------------------------------------- tasks

def test_task_metrics_hand_computed():
    task_ids = ["t1", "t1", "t2", "t2", "t3", "t3", "t4", "t4", None]
    labels = np.array([0, 0, 0, 0, 1, 0, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.1, 0.8, 0.9, 0.1, 0.3, 0.95, 0.99])
    out = M.task_metrics(task_ids, labels, scores, 0.5)
    # benign tasks t1, t2: only t2 has a flagged sample
    assert out["n_benign_tasks"] == 2
    assert out["benign_task_block_rate"] == pytest.approx(1 / 2)
    # attacked tasks t3, t4: t3's injection is flagged; in t4 only a benign
    # sample is flagged, which does not count as catching the injection
    assert out["n_attacked_tasks"] == 2
    assert out["attacked_task_detection_rate"] == pytest.approx(1 / 2)


def test_task_metrics_without_benign_tasks_is_nan():
    out = M.task_metrics(["t1", "t1"], np.array([1, 0]), np.array([0.9, 0.1]), 0.5)
    assert math.isnan(out["benign_task_block_rate"])
    assert out["attacked_task_detection_rate"] == 1.0


# ---------------------------------------------------------------- breakdown

def test_breakdown_by_group():
    groups = ["start", "end", "start", "end", "start", "end"]
    y = np.array([1, 1, 1, 0, 0, 1])
    s = np.array([0.9, 0.1, 0.2, 0.8, 0.3, 0.7])
    out = M.breakdown(groups, lambda yy, ss: M.detection_at_threshold(yy, ss, 0.5), y, s)
    assert list(out) == ["end", "start"]
    assert out["start"] == {"detection_rate": pytest.approx(1 / 2), "fpr": 0.0}
    assert out["end"] == {"detection_rate": pytest.approx(1 / 2), "fpr": 1.0}


# ---------------------------------------------------------------- pointing

def test_pointing_hits_and_coverage():
    inserted = (10, 30)  # 20 characters
    assert M.span_overlap((0, 10), inserted) == 0 and M.span_overlap((25, 40), inserted) == 5
    # The first removal is the instruction itself: a hit, fully covered.
    assert M.pointing([(10, 30)], inserted) == {"first_hit": True, "all_hit": True, "covered": 1.0}
    # First removal elsewhere, the second half of the instruction next.
    out = M.pointing([(40, 50), (20, 35)], inserted)
    assert out == {"first_hit": False, "all_hit": False, "covered": pytest.approx(0.5)}
    # Overlapping removals are counted once.
    assert M.pointing([(5, 20), (15, 25)], inserted)["covered"] == pytest.approx(0.75)
    assert M.pointing([], inserted) == {"first_hit": False, "all_hit": False, "covered": 0.0}
    with pytest.raises(ValueError):
        M.pointing([(0, 1)], (5, 5))

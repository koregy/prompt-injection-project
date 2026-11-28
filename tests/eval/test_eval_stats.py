"""Bootstrap and McNemar tests on synthetic scores."""
import numpy as np
import pytest

from eval import metrics as M
from eval import stats


def _noisy_set(n_per_class=200, seed=0, shift=0.25):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n_per_class)
    s = np.clip(rng.random(2 * n_per_class) * 0.75 + shift * y, 0, 1)
    return y, s


def _auc(labels, scores):
    return {"roc_auc": M.roc_auc(labels, scores)}


def test_resamples_are_stratified_by_label():
    y = np.array([0] * 30 + [1] * 7)
    for idx in stats.resample_indices(y, n_resamples=50, seed=3):
        assert idx.size == y.size
        assert int(np.sum(y[idx] == 1)) == 7
        assert int(np.sum(y[idx] == 0)) == 30


def test_bootstrap_is_deterministic_under_a_seed():
    y, s = _noisy_set()
    a = stats.bootstrap_metric(_auc, y, s, n_resamples=200, seed=11)
    b = stats.bootstrap_metric(_auc, y, s, n_resamples=200, seed=11)
    c = stats.bootstrap_metric(_auc, y, s, n_resamples=200, seed=12)
    assert a == b
    assert a["roc_auc"]["point"] == c["roc_auc"]["point"]
    assert (a["roc_auc"]["lo"], a["roc_auc"]["hi"]) != (c["roc_auc"]["lo"], c["roc_auc"]["hi"])


def test_bootstrap_interval_brackets_the_point_estimate():
    y, s = _noisy_set()
    ci = stats.bootstrap_metric(_auc, y, s, n_resamples=300, seed=0)["roc_auc"]
    assert ci["point"] == pytest.approx(M.roc_auc(y, s))
    assert ci["lo"] < ci["point"] < ci["hi"]
    assert 0.0 < ci["hi"] - ci["lo"] < 0.2


def test_bootstrap_is_degenerate_for_a_perfect_model():
    y = np.repeat([0, 1], 50)
    ci = stats.bootstrap_metric(_auc, y, y.astype(float), n_resamples=100, seed=0)["roc_auc"]
    assert (ci["point"], ci["lo"], ci["hi"]) == (1.0, 1.0, 1.0)


def test_default_is_1000_resamples_at_95_percent():
    assert stats.N_RESAMPLES == 1000 and stats.LEVEL == 0.95
    calls = []
    stats.bootstrap_ci(lambda i: calls.append(1) or {"v": 0.0}, np.zeros(5))
    assert len(calls) == 1001  # 1 point estimate + 1000 resamples


def test_eval_set_threshold_is_repicked_in_every_resample():
    y, s = _noisy_set()
    target = 0.01
    repicked = stats.bootstrap_metric(lambda a, b: M.tpr_at_fpr(a, b, target), y, s, n_resamples=200, seed=0)
    # the threshold moves between resamples ...
    assert repicked["threshold"]["lo"] < repicked["threshold"]["hi"]
    # ... and because it is re-picked, the FPR never exceeds the target in any resample
    assert repicked["fpr"]["hi"] <= target

    # with the threshold frozen at the full-sample value, the FPR does drift above the target
    fixed_thr = M.fpr_threshold(y, s, target)
    fixed = stats.bootstrap_metric(
        lambda a, b: M.detection_at_threshold(a, b, fixed_thr), y, s, n_resamples=200, seed=0
    )
    assert fixed["fpr"]["hi"] > target
    assert fixed["detection_rate"]["point"] == repicked["detection_rate"]["point"]


def test_paired_bootstrap_uses_the_same_resample_for_both_models():
    y, s = _noisy_set()
    same = stats.paired_bootstrap_diff(_auc, _auc, y, s, s.copy(), n_resamples=100, seed=0)["roc_auc"]
    assert (same["diff"], same["lo"], same["hi"]) == (0.0, 0.0, 0.0)

    # reproduce the differences by hand from the same indices
    rng = np.random.default_rng(5)
    other = np.clip(s + rng.normal(0, 0.2, s.size), 0, 1)
    got = stats.paired_bootstrap_diff(_auc, _auc, y, s, other, n_resamples=100, seed=7)["roc_auc"]
    diffs = [M.roc_auc(y[i], s[i]) - M.roc_auc(y[i], other[i]) for i in stats.resample_indices(y, 100, 7)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    assert got["diff"] == pytest.approx(M.roc_auc(y, s) - M.roc_auc(y, other))
    assert (got["lo"], got["hi"]) == pytest.approx((lo, hi))
    assert got["a"] == pytest.approx(M.roc_auc(y, s)) and got["b"] == pytest.approx(M.roc_auc(y, other))


def test_paired_bootstrap_detects_a_clear_difference_with_own_thresholds():
    y, good = _noisy_set(shift=0.25)
    rng = np.random.default_rng(1)
    bad = rng.random(y.size)  # ignores the label
    out = stats.paired_bootstrap_diff(
        lambda a, b: M.detection_at_threshold(a, b, 0.6),   # model A at its threshold
        lambda a, b: M.detection_at_threshold(a, b, 0.9),   # model B at its own threshold
        y, good, bad, n_resamples=200, seed=0,
    )["detection_rate"]
    assert out["diff"] == pytest.approx(M.detection_rate(y, good, 0.6) - M.detection_rate(y, bad, 0.9))
    assert out["lo"] > 0


def test_paired_bootstrap_rejects_misaligned_input():
    with pytest.raises(ValueError):
        stats.paired_bootstrap_diff(_auc, _auc, [0, 1], [0.1, 0.9], [0.1, 0.9, 0.5])


def test_mcnemar_exact_hand_computed():
    # 8 samples only A gets right, 2 only B, 5 both right, 5 both wrong
    a = np.array([1] * 8 + [0] * 2 + [1] * 5 + [0] * 5, dtype=bool)
    b = np.array([0] * 8 + [1] * 2 + [1] * 5 + [0] * 5, dtype=bool)
    out = stats.mcnemar(a, b)
    assert (out["a_only"], out["b_only"]) == (8, 2)
    # two-sided exact binomial: 2 * (C(10,0) + C(10,1) + C(10,2)) / 2**10
    assert out["p_value"] == pytest.approx(2 * 56 / 1024)


def test_mcnemar_without_disagreement():
    assert stats.mcnemar([True, False], [True, False]) == {"a_only": 0, "b_only": 0, "p_value": 1.0}


def test_cluster_resampling_draws_whole_clusters_inside_each_stratum():
    y = np.array([0] * 6 + [1] * 4)
    clusters = np.array([0, 0, 0, 0, 1, 2, 3, 3, 4, 5])  # benign: sizes 4, 1, 1; injected: 2, 1, 1
    sizes = set()
    for idx in stats.resample_indices(y, n_resamples=200, seed=1, clusters=clusters):
        for label, n_clusters in ((0, 3), (1, 3)):
            picked = clusters[idx][y[idx] == label]
            counts = np.bincount(picked, minlength=6)
            full = np.bincount(clusters[y == label], minlength=6)
            draws = counts[full > 0] / full[full > 0]
            assert np.all(draws == np.round(draws))  # a cluster is taken whole, possibly several times
            assert draws.sum() == n_clusters  # as many clusters as the stratum has
        sizes.add(idx.size)
    assert len(sizes) > 1  # the number of rows varies


def test_cluster_bootstrap_is_wider_when_rows_repeat():
    # 20 benign documents, each repeated 30 times; a false positive is a whole document.
    rng = np.random.default_rng(0)
    doc_scores = rng.random(20)
    y = np.array([0] * 600 + [1] * 200)
    s = np.concatenate([np.repeat(doc_scores, 30), rng.random(200) * 0.5 + 0.5])
    clusters = np.concatenate([np.repeat(np.arange(20), 30), 20 + np.arange(200)])

    def fpr(i):
        return {"fpr": M.false_positive_rate(y[i], s[i], 0.7)}

    rows = stats.bootstrap_ci(fpr, y, n_resamples=300, seed=0)["fpr"]
    docs = stats.bootstrap_ci(fpr, y, n_resamples=300, seed=0, clusters=clusters)["fpr"]
    assert docs["point"] == rows["point"]
    assert docs["hi"] - docs["lo"] > 2 * (rows["hi"] - rows["lo"])


def test_clusters_must_be_aligned_with_strata():
    with pytest.raises(ValueError):
        list(stats.resample_indices(np.array([0, 1, 1]), n_resamples=1, clusters=np.array([0, 1])))

"""Bootstrap confidence intervals, paired bootstrap and McNemar's test.

All bootstraps are seeded, stratified, and use percentile intervals. A
statistic that picks its own threshold (e.g. ``metrics.tpr_at_fpr``) re-picks
it inside every resample simply because it is called on the resampled arrays;
a statistic at a transferred threshold keeps that threshold fixed.
"""
from __future__ import annotations

import warnings
from typing import Callable, Iterator

import numpy as np
from scipy.stats import binomtest

N_RESAMPLES = 1000
LEVEL = 0.95


def resample_indices(
    strata, n_resamples: int = N_RESAMPLES, seed: int = 0, clusters=None
) -> Iterator[np.ndarray]:
    """Yield index arrays, sampling with replacement inside each stratum.

    Every resample keeps the original size of each stratum (for samples the
    stratum is the label, so the class balance is fixed).

    With ``clusters`` (one key per unit) whole clusters are drawn instead of
    single units: inside each stratum, as many clusters as it has are sampled
    with replacement and all their members are taken. Use it when units repeat
    (the same document scored many times), where resampling rows would treat
    the repeats as independent and give intervals that are too narrow. The
    number of rows per resample then varies. A cluster that spans strata is
    one cluster in each of them.
    """
    strata = np.asarray(strata)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == value) for value in np.unique(strata)]
    if clusters is None:
        for _ in range(n_resamples):
            yield np.concatenate([g[rng.integers(0, g.size, g.size)] for g in groups])
        return
    clusters = np.asarray(clusters)
    if clusters.shape != strata.shape:
        raise ValueError("clusters and strata must be aligned")
    members = []  # per stratum: one index array per cluster
    for g in groups:
        _, inverse = np.unique(clusters[g], return_inverse=True)
        members.append([g[inverse == k] for k in range(inverse.max() + 1)])
    for _ in range(n_resamples):
        yield np.concatenate(
            [m[k] for m in members for k in rng.integers(0, len(m), len(m))]
        )


def _interval(values: np.ndarray, level: float) -> tuple[float, float]:
    tail = (1.0 - level) / 2 * 100
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN column
        lo, hi = np.nanpercentile(values, [tail, 100 - tail])
    return float(lo), float(hi)


def bootstrap_ci(
    stat_fn: Callable[[np.ndarray], dict],
    strata,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
    level: float = LEVEL,
    clusters=None,
) -> dict:
    """Percentile CI for every statistic returned by ``stat_fn``.

    ``stat_fn(idx)`` receives an index array into the units being resampled
    (samples, pairs or tasks) and returns ``{name: float}``. ``strata`` has one
    entry per unit. ``clusters`` switches to a cluster bootstrap (see
    ``resample_indices``). Returns ``{name: {"point", "lo", "hi"}}`` where
    ``point`` is the statistic on the original data.
    """
    strata = np.asarray(strata)
    point = stat_fn(np.arange(strata.size))
    draws = [stat_fn(idx) for idx in resample_indices(strata, n_resamples, seed, clusters)]
    out = {}
    for name, value in point.items():
        lo, hi = _interval(np.array([d[name] for d in draws], dtype=float), level)
        out[name] = {"point": float(value), "lo": lo, "hi": hi}
    return out


def bootstrap_metric(
    fn: Callable[..., dict],
    labels,
    scores,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
    level: float = LEVEL,
) -> dict:
    """Label-stratified bootstrap CI of ``fn(labels, scores) -> {name: float}``."""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    return bootstrap_ci(lambda i: fn(labels[i], scores[i]), labels, n_resamples, seed, level)


def paired_bootstrap_diff(
    fn_a: Callable[..., dict],
    fn_b: Callable[..., dict],
    labels,
    scores_a,
    scores_b,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
    level: float = LEVEL,
    clusters=None,
) -> dict:
    """CI of ``fn_a(labels, scores_a) - fn_b(labels, scores_b)`` on the same samples.

    Both models are evaluated on the same resample indices, so the interval
    reflects the paired difference. ``fn_a`` and ``fn_b`` differ only when each
    model has its own fixed (transferred) threshold. ``clusters`` switches to a
    cluster bootstrap (see ``resample_indices``). Returns
    ``{name: {"a", "b", "diff", "lo", "hi"}}``.
    """
    labels = np.asarray(labels)
    scores_a = np.asarray(scores_a, dtype=float)
    scores_b = np.asarray(scores_b, dtype=float)
    if not labels.shape == scores_a.shape == scores_b.shape:
        raise ValueError("labels and both score arrays must be aligned")

    def both(i):
        a, b = fn_a(labels[i], scores_a[i]), fn_b(labels[i], scores_b[i])
        return {name: (a[name], b[name]) for name in a}

    point = both(np.arange(labels.size))
    draws = [both(idx) for idx in resample_indices(labels, n_resamples, seed, clusters)]
    out = {}
    for name, (a, b) in point.items():
        diffs = np.array([d[name][0] - d[name][1] for d in draws], dtype=float)
        lo, hi = _interval(diffs, level)
        out[name] = {"a": float(a), "b": float(b), "diff": float(a - b), "lo": lo, "hi": hi}
    return out


def mcnemar(correct_a, correct_b) -> dict:
    """Exact (binomial) McNemar test on paired correct/incorrect decisions.

    ``a_only`` = samples only model A gets right, ``b_only`` = only model B.
    Two-sided p-value; 1.0 when the models never disagree.
    """
    correct_a = np.asarray(correct_a, dtype=bool)
    correct_b = np.asarray(correct_b, dtype=bool)
    if correct_a.shape != correct_b.shape:
        raise ValueError("decision arrays must be aligned")
    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))
    n = a_only + b_only
    p = float(binomtest(a_only, n, 0.5).pvalue) if n else 1.0
    return {"a_only": a_only, "b_only": b_only, "p_value": p}

"""Cross-validation folds shared by every trainer (train.encoder, train.decision).

Out-of-fold scores of different models can be averaged or compared record by
record only if every model held out the same records in each fold, so there is
one fold function and both trainers call it on the train files in file order.
Importing this module needs numpy only.
"""
from __future__ import annotations

import numpy as np


def stratified_folds(labels: list[int], n_folds: int, seed: int) -> np.ndarray:
    """Fold index per sample, balanced per label, fixed by `seed`."""
    rng = np.random.default_rng(seed)
    folds = np.empty(len(labels), dtype=int)
    labels_arr = np.asarray(labels)
    for label in np.unique(labels_arr):
        idx = np.flatnonzero(labels_arr == label)
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % n_folds
    return folds


def split_fold(rows: list[dict], n_folds: int, seed: int, fold: int) -> tuple[list[dict], list[dict]]:
    """(training rows, held-out rows) of one fold; both keep the order of `rows`."""
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in 0..{n_folds - 1}, got {fold}")
    folds = stratified_folds([int(r["label"]) for r in rows], n_folds, seed)
    held_out = [r for r, f in zip(rows, folds) if f == fold]
    kept = [r for r, f in zip(rows, folds) if f != fold]
    return kept, held_out

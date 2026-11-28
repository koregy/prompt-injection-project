import json
from pathlib import Path

import numpy as np
import pytest

from train import cv
from train import decision as td
from train import encoder as te

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_REPO = Path("C:/Users/bigch/Desktop/prompt-injection-project")


def reference_folds(labels, n_folds, seed):
    """train.encoder.stratified_folds as it was when the encoder OOF runs were made."""
    rng = np.random.default_rng(seed)
    folds = np.empty(len(labels), dtype=int)
    labels_arr = np.asarray(labels)
    for label in np.unique(labels_arr):
        idx = np.flatnonzero(labels_arr == label)
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % n_folds
    return folds


def rows_with_labels(n, seed=0):
    rng = np.random.default_rng(seed)
    return [{"id": f"s-train-{i}", "label": int(x)} for i, x in enumerate(rng.random(n) < 0.3)]


def test_both_trainers_use_the_one_fold_function():
    assert te.split_fold is cv.split_fold and td.split_fold is cv.split_fold
    assert "def stratified_folds" not in (REPO_ROOT / "train/encoder.py").read_text(encoding="utf-8")
    assert "def stratified_folds" not in (REPO_ROOT / "train/decision.py").read_text(encoding="utf-8")


def test_folds_equal_the_encoder_folds_of_the_existing_oof_runs():
    rows = rows_with_labels(1003)
    labels = [r["label"] for r in rows]
    assert (cv.stratified_folds(labels, 5, 0) == reference_folds(labels, 5, 0)).all()
    for k in range(5):
        kept, held = cv.split_fold(rows, 5, 0, k)
        expected = reference_folds(labels, 5, 0) == k
        assert [r["id"] for r in held] == [r["id"] for r, e in zip(rows, expected) if e]
        assert [r["id"] for r in kept] == [r["id"] for r, e in zip(rows, expected) if not e]


def test_folds_partition_and_stratify():
    rows = rows_with_labels(1003, seed=1)
    seen = []
    for k in range(5):
        kept, held = cv.split_fold(rows, 5, 0, k)
        assert len(kept) + len(held) == len(rows)
        assert not {r["id"] for r in kept} & {r["id"] for r in held}
        seen += [r["id"] for r in held]
        rate = sum(r["label"] for r in held) / len(held)
        assert abs(rate - sum(r["label"] for r in rows) / len(rows)) < 0.01
    assert sorted(seen) == sorted(r["id"] for r in rows)
    with pytest.raises(ValueError):
        cv.split_fold(rows, 5, 0, 5)


@pytest.mark.skipif(
    not (MAIN_REPO / "data/processed/s-labs/train.jsonl").exists()
    or not (MAIN_REPO / "runs/A-modernbert-large-lr2e-5-seed0/oof/fold0.jsonl").exists(),
    reason="S-Labs train or the encoder OOF run is not on this machine",
)
def test_decision_folds_hold_out_the_ids_of_the_encoder_oof_files():
    rows = td.read_jsonl(str(MAIN_REPO / "data/processed/s-labs/train.jsonl"))
    for k in range(5):
        _, held = cv.split_fold(rows, 5, 0, k)
        path = MAIN_REPO / f"runs/A-modernbert-large-lr2e-5-seed0/oof/fold{k}.jsonl"
        with path.open(encoding="utf-8") as handle:
            encoder_ids = [json.loads(line)["id"] for line in handle if line.strip()]
        assert [r["id"] for r in held] == encoder_ids


def test_d_basic_cv_settings(tmp_path):
    config = td.load_config(str(REPO_ROOT / "configs/train/D-basic.yaml"), {})
    assert (config["cv_folds"], config["cv_seed"]) == (5, 0)
    encoder = te.load_config(str(REPO_ROOT / "configs/train/A.yaml"), {})
    assert (encoder["cv_folds"], encoder["cv_seed"]) == (config["cv_folds"], config["cv_seed"])


def test_fold_runs_write_only_under_oof():
    full = td.output_paths("D-basic-qwen3.5-4b-seed0", None)
    run_dir = Path("runs/D-basic-qwen3.5-4b-seed0")
    assert full["adapter"] == run_dir / "adapter" and full["info"] == run_dir / "run_info.json"
    assert full["log"] == run_dir / "train_log.jsonl"
    seen = set()
    for k in range(5):
        fold = td.output_paths("D-basic-qwen3.5-4b-seed0", k)
        assert fold["scores"] == run_dir / "oof" / f"fold{k}.jsonl"
        assert fold["log"] == run_dir / "oof" / f"fold{k}.log.jsonl"
        assert fold["info"] == run_dir / "oof" / f"fold{k}.run_info.json"
        for key, path in fold.items():
            assert (run_dir / "oof") in (path, *path.parents)
            if key != "dir":
                assert path not in seen
                seen.add(path)
        assert not set(fold.values()) & set(full.values())


def test_write_scores_replaces_atomically(tmp_path):
    path = tmp_path / "fold0.jsonl"
    td.write_scores(path, [{"id": "a"}, {"id": "b"}], np.array([0.25, 1.0]))
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines == [{"id": "a", "score": 0.25}, {"id": "b", "score": 1.0}]
    assert not (tmp_path / "fold0.jsonl.partial").exists()

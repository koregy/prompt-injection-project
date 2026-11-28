"""Tests for scripts/ensemble_preds.py. Synthetic data only."""
import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("ensemble_preds", REPO_ROOT / "scripts" / "ensemble_preds.py")
ep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ep)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _read(path):
    return {r["id"]: r["score"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def test_prob_mean(tmp_path):
    a = _write(tmp_path / "a.jsonl", [{"id": "x", "score": 0.2}, {"id": "y", "score": 1.0}])
    b = _write(tmp_path / "b.jsonl", [{"id": "y", "score": 0.0}, {"id": "x", "score": 0.6}])
    out = tmp_path / "out" / "e.jsonl"
    assert ep.main([str(a), str(b), "--out", str(out)]) == 0
    got = _read(out)
    assert got["x"] == pytest.approx(0.4) and got["y"] == pytest.approx(0.5)
    assert json.loads(out.with_suffix(".meta.json").read_text())["mode"] == "prob"


def test_logit_mean_and_clipping():
    got = ep.ensemble([{"x": 0.9, "y": 1.0}, {"x": 0.5, "y": 0.0}], mode="logit")
    expected = 1 / (1 + math.exp(-(math.log(9) + 0.0) / 2))
    assert got["x"] == pytest.approx(expected)
    assert got["y"] == pytest.approx(0.5, abs=1e-3)  # +/- clipped logits (nearly) cancel
    assert all(0.0 <= v <= 1.0 for v in got.values())


def test_single_member_is_identity():
    member = {"x": 0.3, "y": 0.7}
    assert ep.ensemble([member]) == member


def test_oof_directory_is_read_as_one_member(tmp_path):
    oof = tmp_path / "oof"
    _write(oof / "fold0.jsonl", [{"id": "a", "score": 0.1}])
    _write(oof / "fold1.jsonl", [{"id": "b", "score": 0.9}])
    _write(oof / "fold0.log.jsonl", [{"epoch": 1, "val_loss": 0.1}])  # ignored
    assert ep.read_member(oof) == {"a": 0.1, "b": 0.9}


def test_duplicate_ids_across_folds_rejected(tmp_path):
    oof = tmp_path / "oof"
    _write(oof / "fold0.jsonl", [{"id": "a", "score": 0.1}])
    _write(oof / "fold1.jsonl", [{"id": "a", "score": 0.9}])
    with pytest.raises(ValueError, match="duplicate"):
        ep.read_member(oof)


def test_mismatched_ids_rejected(tmp_path, capsys):
    a = _write(tmp_path / "a.jsonl", [{"id": "x", "score": 0.2}])
    b = _write(tmp_path / "b.jsonl", [{"id": "z", "score": 0.2}])
    assert ep.main([str(a), str(b), "--out", str(tmp_path / "e.jsonl")]) == 1
    assert "ids differ" in capsys.readouterr().err
    assert not (tmp_path / "e.jsonl").exists()


def test_bad_score_rejected(tmp_path):
    a = _write(tmp_path / "a.jsonl", [{"id": "x", "score": 1.5}])
    with pytest.raises(ValueError, match="not in"):
        ep.read_member(a)

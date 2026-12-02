"""Track W helper scripts: score mixing, the both-block score and the reproduction check."""
import importlib.util
import math
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


w0 = load("track_w_w0")
check = load("track_w_check")


def test_mix_endpoints_are_exact_and_ids_must_match():
    n, d = {"a": 0.1, "b": 0.7}, {"a": 0.9, "b": 0.2}
    assert w0.mix(n, d, 0.0) == n
    assert w0.mix(n, d, 1.0) == d
    assert w0.mix(n, d, 0.25)["a"] == pytest.approx(0.75 * 0.1 + 0.25 * 0.9)
    with pytest.raises(ValueError):
        w0.mix(n, {"a": 0.5}, 0.5)
    with pytest.raises(ValueError):
        w0.mix(n, d, 1.5)


def test_rescale_is_monotone_and_maps_threshold_to_half():
    t = 0.107
    assert w0.rescale(t, t) == 0.5
    assert w0.rescale(0.0, t) == 0.0 and w0.rescale(1.0, t) == 1.0
    xs = sorted(random.Random(0).random() for _ in range(500))
    ys = [w0.rescale(x, t) for x in xs]
    assert ys == sorted(ys)
    # The next float above a small threshold still maps strictly above 0.5.
    assert w0.rescale(math.nextafter(t, 1.0), t) > 0.5
    assert w0.rescale(math.nextafter(t, 0.0), t) <= 0.5
    with pytest.raises(ValueError):
        w0.rescale(0.5, 0.0)


def test_both_block_reproduces_the_and_rule():
    rng = random.Random(1)
    t_n, t_d = 0.2568, 0.6792
    n = {str(i): rng.random() for i in range(2000)}
    d = {str(i): rng.random() for i in range(2000)}
    n["edge"], d["edge"] = t_n, 0.99  # exactly at a threshold: not flagged
    scores = w0.both_block(n, d, t_n, t_d)
    for i in n:
        assert (scores[i] > 0.5) == (n[i] > t_n and d[i] > t_d)
    assert scores["edge"] <= 0.5


def test_reproduction_check_counts_flips():
    new = {"a": 0.70, "b": 0.10, "c": 0.68}
    ref = {"a": 0.70, "b": 0.11, "c": 0.67}
    r = check.compare(new, ref, threshold=0.675)
    assert r["n"] == 3 and r["n_identical"] == 1
    assert r["max_abs_diff"] == pytest.approx(0.01)
    assert r["n_flips"] == 1 and r["flip_ids"] == ["c"]
    with pytest.raises(ValueError):
        check.compare({"z": 0.1}, ref)


def _write_preds(path, scores):
    import json
    path.write_text("".join(json.dumps({"id": i, "score": s}) + "\n" for i, s in scores.items()),
                    encoding="utf-8")


def test_require_no_flips_passes_on_large_diff_without_a_flip(tmp_path):
    # A big score difference but on the same side of the threshold: no flip -> pass.
    _write_preds(tmp_path / "new.jsonl", {"a": 0.95, "b": 0.10})
    _write_preds(tmp_path / "ref.jsonl", {"a": 0.70, "b": 0.11})
    code = check.main(["--new", str(tmp_path / "new.jsonl"), "--ref", str(tmp_path / "ref.jsonl"),
                       "--threshold", "0.675", "--require-no-flips", "--out", str(tmp_path / "o.json")])
    assert code == 0


def test_require_no_flips_fails_on_a_flip(tmp_path):
    _write_preds(tmp_path / "new.jsonl", {"a": 0.70, "c": 0.68})
    _write_preds(tmp_path / "ref.jsonl", {"a": 0.70, "c": 0.67})  # c crosses 0.675
    code = check.main(["--new", str(tmp_path / "new.jsonl"), "--ref", str(tmp_path / "ref.jsonl"),
                       "--threshold", "0.675", "--require-no-flips"])
    assert code == 1


def test_require_no_flips_needs_a_threshold(tmp_path):
    _write_preds(tmp_path / "new.jsonl", {"a": 0.7})
    _write_preds(tmp_path / "ref.jsonl", {"a": 0.7})
    with pytest.raises(SystemExit):
        check.main(["--new", str(tmp_path / "new.jsonl"), "--ref", str(tmp_path / "ref.jsonl"),
                    "--require-no-flips"])

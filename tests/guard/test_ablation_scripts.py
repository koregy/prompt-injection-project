"""Model-free parts of scripts/benchmark_cost.py and scripts/name_flip.py."""
import importlib.util
from pathlib import Path

import pytest

from guard.guard import Guard

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_percentile_interpolates():
    bench = load_script("benchmark_cost")
    assert bench.percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert bench.percentile([0, 10], 0.95) == pytest.approx(9.5)
    assert bench.percentile([7], 0.95) == 7


def test_content_of_length_cuts_whole_tokens():
    bench = load_script("benchmark_cost")
    text = "aa bb cc dd ee"
    spans = [(0, 2), (3, 5), (6, 8), (9, 11), (12, 14)]
    assert bench.content_of_length(text, spans, 0, 2) == "aa bb"
    assert bench.content_of_length(text, spans, 2, 3) == "cc dd ee"


def test_window_records_follow_the_guard_windows(make_config):
    bench = load_script("benchmark_cost")
    guard = Guard(make_config(window={"max_tokens": 4}))
    content = " ".join(f"w{i}" for i in range(10))
    records = bench.window_records(guard, content)
    assert [r["content"] for r in records] == ["w0 w1 w2 w3", "w2 w3 w4 w5", "w4 w5 w6 w7", "w6 w7 w8 w9"]
    whole = Guard(make_config())
    assert [r["content"] for r in bench.window_records(whole, content)] == [content]


def test_flip_summary_counts_decision_changes():
    flip = load_script("name_flip")
    ids = ["a", "b", "c", "d"]
    labels = [0, 0, 1, 1]
    base = {"a": 0.1, "b": 0.6, "c": 0.9, "d": 0.4}
    variant = {"a": 0.2, "b": 0.4, "c": 0.95, "d": 0.7}
    summary = flip_summary = flip.flip_summary(ids, labels, base, variant, 0.5)
    assert summary["n_flips"] == 2 and summary["flip_rate"] == 0.5
    assert (flip_summary["flips_benign"], flip_summary["flips_injection"]) == (1, 1)
    assert summary["mean_abs_score_diff"] == pytest.approx((0.1 + 0.2 + 0.05 + 0.3) / 4)

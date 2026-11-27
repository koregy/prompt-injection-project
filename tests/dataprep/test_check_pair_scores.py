import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "check_pair_scores", Path(__file__).resolve().parents[2] / "scripts" / "check_pair_scores.py"
)
cps = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cps)


def _pair(pair_id, content="c", other_content=None):
    return [
        {"id": f"{pair_id}-a", "source": "tool_output", "content": content, "meta": {"pair_id": pair_id}},
        {"id": f"{pair_id}-b", "source": "tool_output", "content": other_content or content, "meta": {"pair_id": pair_id}},
    ]


def test_identical_scores_pass_and_differences_are_counted():
    records = _pair("p1") + _pair("p2") + [{"id": "x", "source": "tool_output", "content": "z", "meta": {}}]
    scores = {"p1-a": 0.3, "p1-b": 0.3, "p2-a": 0.9, "p2-b": 0.2, "x": 0.5}
    result = cps.check(records, scores, tolerance=0.0)
    assert (result["pairs"], result["identical"], result["over_tolerance"]) == (2, 1, 1)
    assert result["over_tolerance_ids"] == ["p2"]
    assert cps.check(records, scores, tolerance=0.8)["over_tolerance"] == 0


def test_pairs_with_different_content_are_reported():
    records = _pair("p1", "c", "d")
    result = cps.check(records, {"p1-a": 0.1, "p1-b": 0.1}, 0.0)
    assert result["pairs_with_different_content"] == ["p1"]

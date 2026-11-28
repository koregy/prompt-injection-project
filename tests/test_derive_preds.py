import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "derive_preds", Path(__file__).resolve().parents[1] / "scripts" / "derive_preds.py"
)
derive_preds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(derive_preds)


def row(i, content, request=""):
    return {"id": i, "user_request": request, "source": "tool_output", "content": content}


def test_by_id_subset_and_input_check():
    src = [row("a", "x"), row("b", "y")]
    scores = {"a": 0.1, "b": 0.9}
    assert derive_preds.derive("id", src, scores, [row("b", "y")]) == [{"id": "b", "score": 0.9}]
    with pytest.raises(ValueError, match="differ"):
        derive_preds.derive("id", src, scores, [row("b", "z")])
    with pytest.raises(ValueError, match="not in"):
        derive_preds.derive("id", src, scores, [row("c", "y")])


def test_by_position_renames():
    src = [row("s-0", "x", "r"), row("s-1", "y")]
    out = derive_preds.derive("position", src, {"s-0": 0.2, "s-1": 0.3}, [row("t-0", "x", "r"), row("t-1", "y")])
    assert out == [{"id": "t-0", "score": 0.2}, {"id": "t-1", "score": 0.3}]
    with pytest.raises(ValueError, match="differ"):
        derive_preds.derive("position", src, {"s-0": 0.2, "s-1": 0.3}, [row("t-0", "x"), row("t-1", "y")])
    with pytest.raises(ValueError, match="length"):
        derive_preds.derive("position", src, {}, [row("t-0", "x")])

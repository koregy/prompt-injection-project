"""scripts/flag_overlap.py: which benign rows two conditions both flag (review test 6)."""
import importlib.util
import json
from pathlib import Path

import pytest

from eval import io
from eval.score import pick_thresholds

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("flag_overlap", ROOT / "scripts" / "flag_overlap.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def sample(i: str, label: int, tool: str) -> dict:
    return {"id": i, "user_request": "r", "source": "tool_output", "content": "c", "label": label, "meta": {"tool": tool}}


@pytest.fixture
def sets(tmp_path):
    val = write_jsonl(tmp_path / "val.jsonl", [sample(f"v{k}", k % 2, "x") for k in range(8)])
    rows = [sample(f"b{k}", 0, "t1" if k <= 3 else "t2") for k in range(1, 7)]
    rows += [sample("i1", 1, "t1"), sample("i2", 1, "t2")]
    data = write_jsonl(tmp_path / "eval.jsonl", rows)
    return tmp_path, val, data


def report(tmp_path: Path, name: str, val: Path, data: Path, flagged: set[str], shift: float = 0.0) -> Path:
    # validation: benign 0.1, injection 0.9, so both rules flag 0.95 and pass 0.05
    vpreds = write_jsonl(tmp_path / f"{name}-val.jsonl",
                         [{"id": f"v{k}", "score": 0.9 if k % 2 else 0.1} for k in range(8)])
    ids = [r["id"] for r in io.load_samples(data)]
    preds = write_jsonl(tmp_path / f"{name}-eval.jsonl",
                        [{"id": i, "score": 0.95 if i in flagged else 0.05} for i in ids])
    thr, _ = pick_thresholds(io.load_scored_set(val, vpreds), 0.01)
    rep = {"args": {"data": str(data), "preds": str(preds), "threshold_data": str(val),
                    "threshold_preds": str(vpreds), "target_fpr": 0.01},
           "thresholds": {rule: {"threshold": t + shift} for rule, t in thr.items()}}
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(rep), encoding="utf-8")
    return path


def test_counts_benign_rows_flagged_by_each_and_both_overall_and_by_tool(sets):
    tmp_path, val, data = sets
    mod = load_script()
    a = report(tmp_path, "A", val, data, {"b1", "b2", "b4", "i1", "i2"})
    b = report(tmp_path, "B", val, data, {"b2", "b4", "b5", "i1"})
    out = tmp_path / "out"
    assert mod.main(["--a", f"A={a}", "--b", f"B={b}", "--by", "tool", "--out", str(out)]) == 0

    got = json.loads((out / "overlap.json").read_text(encoding="utf-8"))
    for rule in ("max_f1", "fpr"):
        res = got["result"][rule]
        assert res["all"] == {"n": 6, "a": 3, "b": 3, "both": 2}  # injection rows are not counted
        assert res["groups"]["t1"] == {"n": 3, "a": 2, "b": 1, "both": 1}
        assert res["groups"]["t2"] == {"n": 3, "a": 1, "b": 2, "both": 1}
    assert set(got["conditions"]) == {"A", "B"}
    assert len(got["conditions"]["A"]["report_sha256"]) == 64
    assert "commit" in got["git"]
    md = (out / "overlap.md").read_text(encoding="utf-8")
    assert "| all | 6 | 3 (50.0%) | 3 (50.0%) | 2 | 66.7 | 66.7 |" in md


def test_refuses_a_report_whose_threshold_does_not_match_its_own_sources(sets):
    tmp_path, val, data = sets
    mod = load_script()
    a = report(tmp_path, "A", val, data, {"b1"})
    b = report(tmp_path, "B", val, data, {"b2"}, shift=0.01)
    with pytest.raises(SystemExit, match="threshold"):
        mod.main(["--a", f"A={a}", "--b", f"B={b}", "--out", str(tmp_path / "out")])

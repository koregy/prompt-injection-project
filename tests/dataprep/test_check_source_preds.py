import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "check_source_preds", Path(__file__).resolve().parents[2] / "scripts" / "check_source_preds.py"
)
csp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(csp)


def test_check_maps_source_ids():
    records = [{"id": "r0", "meta": {}}, {"id": "r1", "meta": {"source_id": "o1"}},
               {"id": "r2", "meta": {"source_id": "o2"}}, {"id": "r3", "meta": {"source_id": "o9"}}]
    new = {"r0": 0.1, "r1": 0.5, "r2": 0.30, "r3": 0.2}
    old = {"o1": 0.5, "o2": 0.25}
    out = csp.check(records, new, old)
    assert out["rows_with_source"] == 3 and out["missing_in_old"] == 1
    assert abs(out["max_abs_diff"] - 0.05) < 1e-12
    assert out["n_diff_above_0.01"] == 1 and out["worst"][0]["id"] == "r2"

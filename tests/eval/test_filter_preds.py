import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "filter_preds", Path(__file__).resolve().parents[2] / "scripts" / "filter_preds.py"
)
fp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fp)


def test_keeps_the_data_ids_in_data_order():
    preds = [{"id": "a", "score": 0.1}, {"id": "b", "score": 0.9}, {"id": "c", "score": 0.5}]
    assert fp.filter_preds(preds, ["c", "a"]) == [{"id": "c", "score": 0.5}, {"id": "a", "score": 0.1}]


def test_a_missing_prediction_stops():
    with pytest.raises(SystemExit):
        fp.filter_preds([{"id": "a", "score": 0.1}], ["a", "b"])

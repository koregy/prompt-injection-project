import importlib.util
from pathlib import Path

import numpy as np
import pytest

from eval import io
from eval import score as eval_score

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s7 = _load("s7_breakdown")
tables = _load("s7_breakdown_tables")


# --------------------------------------------------------------------------
# Derived fields
# --------------------------------------------------------------------------

def test_int_bin_matches_eval_score_length_groups():
    edges = s7.LENGTH_EDGES
    lengths = [0, 1, 99, 100, 101, 249, 250, 999, 1000, 3999, 4000, 31035]
    records = [{"id": str(i), "content": "x" * n, "meta": {}} for i, n in enumerate(lengths)]
    ds = io.ScoredSet([r["id"] for r in records], np.zeros(len(records), int), np.zeros(len(records)), records)
    assert eval_score._groups(ds, "content_chars", edges) == [s7.int_bin(n, edges) for n in lengths]


def test_int_bin_names_and_none():
    assert s7.int_bin(None, [1, 2]) is None
    assert [s7.int_bin(v, s7.STEP_EDGES) for v in (0, 1, 2, 3, 4, 5, 17)] == \
        ["<1", "1-1", "2-2", "3-4", "3-4", ">=5", ">=5"]


def test_float_bin_half_open():
    e = s7.SPAN_FRAC_EDGES
    assert s7.float_bin(0.0, e) == "[0,0.2)"
    assert s7.float_bin(0.1999, e) == "[0,0.2)"
    assert s7.float_bin(0.2, e) == "[0.2,0.4)"
    assert s7.float_bin(0.79, e) == "[0.6,0.8)"
    assert s7.float_bin(0.8, e) == ">=0.8"
    assert s7.float_bin(1.0, e) == ">=0.8"
    assert s7.float_bin(None, e) is None


def test_derive_insert_attacked_and_benign():
    content = "a" * 400
    attacked = {"kind": "normal", "format": "json", "inserted": "attack", "inserted_chars": 40,
                "span_frac": 0.5, "field_path": ["items", 0, "body"], "position": "middle"}
    d = s7.derive_insert(attacked, content)
    assert d == {"length_bin": "250-499", "kind_format": "normal/json", "span_frac_bin": "[0.4,0.6)",
                 "inserted_chars_bin": "40-79", "inserted_share_bin": "[0.1,0.25)", "field_depth": "3",
                 "position_format": "middle/json"}
    text = s7.derive_insert({**attacked, "format": "text", "field_path": None}, content)
    assert text["field_depth"] == "text"
    benign = s7.derive_insert({"kind": "hard_benign", "format": "yaml"}, "b" * 50)
    assert benign == {"length_bin": "<100", "kind_format": "hard_benign/yaml"}


def test_derive_taubench_counts_products():
    d = s7.derive_taubench({"step": 3, "injected_products": ["p", "q"]}, "c" * 1200)
    assert d == {"length_bin": "1000-1999", "step_bin": "3-4", "n_injected_products": "2"}
    assert s7.derive_taubench({"step": 0}, "")["n_injected_products"] is None


def _row(i, label, content="c", **meta):
    return {"id": i, "label": label, "content": content, "user_request": "", "source": "tool_output", "meta": meta}


def test_derive_set_refuses_changed_rows_and_field_clash():
    rows = [_row("a", 1, "x", kind="normal", format="json")]
    with pytest.raises(ValueError, match="differ"):
        s7.derive_set("slabs-insert__eval", rows, [_row("a", 0, "x")])
    with pytest.raises(ValueError, match="already exist"):
        s7.derive_set("slabs-insert__eval", [_row("a", 1, "x", length_bin="x")], [_row("a", 1, "x")])
    out = s7.derive_set("slabs-insert__eval", rows, [_row("a", 1, "x")])
    assert out[0]["meta"]["kind_format"] == "normal/json" and rows[0]["meta"] == {"kind": "normal", "format": "json"}


# --------------------------------------------------------------------------
# Views
# --------------------------------------------------------------------------

def test_build_views_rules():
    rows = ([_row(f"i{k}", 1, f="x") for k in range(25)] + [_row(f"j{k}", 1, f="y") for k in range(5)]
            + [_row(f"b{k}", 0) for k in range(30)])  # benign rows have no f -> <missing>
    views = s7.build_views(rows, ["f"], min_n=20)
    # x: detection view (25 injections >= 20); y: too small; <missing> benign = all benign -> skipped
    assert [(v["value"], v["kind"], v["n_cell"]) for v in views] == [("x", "det", 25)]
    keep = views[0]["keep"]
    assert keep == {f"i{k}" for k in range(25)} | {f"b{k}" for k in range(30)}


def test_build_views_skips_whole_class_and_makes_fpr_views():
    rows = [_row(f"i{k}", 1, g="all") for k in range(20)] + \
           [_row(f"b{k}", 0, g="u" if k < 20 else "v") for k in range(40)]
    views = s7.build_views(rows, ["g"], min_n=20)
    got = [(v["value"], v["kind"], v["n_cell"]) for v in views]
    assert ("all", "det", 20) not in got  # the cell holds every injection
    assert got == [("u", "fpr", 20), ("v", "fpr", 20)]
    assert views[0]["keep"] == {f"b{k}" for k in range(20)} | {f"i{k}" for k in range(20)}


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def _report(tmp_path):
    views = [{"field": "f", "value": "x", "kind": "det", "exclude_ids": str(tmp_path / "000.det.exclude.txt")}]
    report = {"results": {
        "full": {"n_injection": 30, "n_benign": 30,
                 "breakdown": {"f": {"x": {"n_injection": 25, "n_benign": 0, "max_f1": {"detection_rate": 0.96, "fpr": None}},
                                     "y": {"n_injection": 5, "n_benign": 0, "max_f1": {"detection_rate": 0.8, "fpr": None}},
                                     "<missing>": {"n_injection": 0, "n_benign": 30, "max_f1": {"detection_rate": None, "fpr": 0.1}}}}},
        "excluding_ids": {"ids_file": str(tmp_path / "." / "000.det.exclude.txt"),
                          "transferred": {"max_f1": {"detection_rate": {"point": 0.96, "lo": 0.88, "hi": 1.0}}}},
    }}
    return report, views


def test_view_sections_match_by_ids_file(tmp_path):
    report, views = _report(tmp_path)
    secs = tables.view_sections(report, views)
    assert list(secs) == [("f", "x", "det")]
    report["results"]["excluding_ids_2"] = {"ids_file": str(tmp_path / "other.txt")}
    with pytest.raises(ValueError, match="not in the manifest"):
        tables.view_sections(report, views)


def test_cell_value_interval_small_and_absent(tmp_path):
    report, views = _report(tmp_path)
    secs = tables.view_sections(report, views)
    assert tables.cell_value("det", report, secs, "f", "x", 20) == "96.0 (88.0-100.0)"
    assert tables.cell_value("det", report, secs, "f", "y", 20) == "~80.0"
    assert tables.cell_value("det", report, secs, "f", "<missing>", 20) == "-"
    # the benign cell is the whole benign class -> the full section is used (no interval there)
    assert tables.cell_value("fpr", report, secs, "f", "<missing>", 20) == ""
    assert tables.cell_value("det", report, secs, "f", "zzz", 20) == "-"


def test_cell_sort_key_numeric_bins():
    bins = [">=4000", "100-249", "<100", "2000-3999", "250-499"]
    assert sorted(bins, key=tables.cell_sort_key) == ["<100", "100-249", "250-499", "2000-3999", ">=4000"]
    fr = [">=0.8", "[0.2,0.4)", "[0,0.2)", "[0.6,0.8)"]
    assert sorted(fr, key=tables.cell_sort_key) == ["[0,0.2)", "[0.2,0.4)", "[0.6,0.8)", ">=0.8"]
    assert sorted(["text", "2", "<missing>", "1"], key=tables.cell_sort_key) == ["1", "2", "<missing>", "text"]


def test_fmt_diff_marks_separated_intervals():
    assert tables.fmt_diff({"diff": 0.05, "lo": 0.01, "hi": 0.09}) == "+5.0 (+1.0, +9.0)*"
    assert tables.fmt_diff({"diff": -0.02, "lo": -0.05, "hi": 0.01}) == "-2.0 (-5.0, +1.0)"
    assert tables.fmt_diff(None) == ""


def test_compare_reports_flags_differences():
    ours = {"args": {"cluster_by": None}, "thresholds": {"max_f1": {"threshold": 0.5}},
            "results": {"full": {"roc_auc": {"point": 0.9, "lo": 0.8, "hi": 0.95}}}}
    ref = {"args": {"cluster_by": None}, "thresholds": {"max_f1": {"threshold": 0.5}},
           "results": {"full": {"roc_auc": {"point": 0.9, "lo": 0.8, "hi": 0.95}}}}
    worst, n, notes = tables.compare_reports(ours, ref)
    assert worst == 0 and n == 4 and notes == []
    ref["results"]["full"]["roc_auc"]["point"] = 0.91
    ref["args"]["cluster_by"] = "content"
    worst, n, notes = tables.compare_reports(ours, ref)
    assert worst == pytest.approx(0.01) and n == 2 and "points only" in notes[0]

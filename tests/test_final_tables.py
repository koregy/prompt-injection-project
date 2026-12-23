import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
REGISTRY = ROOT / "configs/final/conditions.yaml"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look the module up while the class is built
    spec.loader.exec_module(mod)
    return mod


ft = _load("final_tables")
fr = _load("final_reports")


def ci(p, lo=None, hi=None):
    return {"point": p, "lo": p if lo is None else lo, "hi": p if hi is None else hi}


def fake_report(cluster=True, pairs=False, tasks=False):
    tr = {"threshold": 0.3775, "f1": ci(0.9), "detection_rate": ci(0.987, 0.974, 0.997), "fpr": ci(0.075, 0.024, 0.159)}
    if cluster:
        tr["per_cluster"] = {"fpr": ci(0.035, 0.011, 0.066), "detection_rate": ci(0.98)}
    if pairs:
        tr["pair_accuracy"] = ci(1.0)
    if tasks:
        tr["benign_task_block_rate"] = ci(0.216, 0.144, 0.299)
        tr["attacked_task_detection_rate"] = ci(1.0)
    full = {"n": 1017, "n_injection": 381, "n_benign": 636, "roc_auc": ci(0.996, 0.989, 0.999),
            "eval_set_fpr": {"detection_rate": ci(0.924), "threshold": ci(0.5)},
            "transferred": {"max_f1": tr}}
    if pairs:
        full["pair_rank_accuracy"] = ci(1.0)
    return {"args": {"cluster_by": "content" if cluster else None}, "results": {"full": full}}


def write(root: Path, rel: str, obj) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")


def mini_registry():
    return {
        "sets": {"agentdojo": {"label": "AD", "ascii": "AD"}, "slabs_test": {"label": "T", "ascii": "T"},
                 "slabs_val_self": {"label": "V", "ascii": "V"}},
        "conditions": {
            "D": {"label": "D", "ascii": "D", "group": "ext", "thr": "max_f1",
                  "reports": {"agentdojo": "D/agentdojo.json", "slabs_test": "D/reports/s-labs__test.json",
                              "slabs_val_self": {"file": "D/val.json", "thr": "self"}}},
        },
        "tables": {"drop": ["D"]},
    }


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

def test_real_registry_loads_and_every_table_row_is_a_condition():
    reg = ft.load_registry(REGISTRY)
    known = set(reg["conditions"]) | set(reg["comparisons"])
    for rows in reg["tables"].values():
        for r in rows:
            for x in (r if isinstance(r, list) else [r]):
                assert x in known
    for c in reg["conditions"].values():
        assert c["label"] and c["ascii"]


@pytest.mark.parametrize("mutate, message", [
    (lambda r: r["conditions"]["D"]["reports"].update({"nope": "x.json"}), "unknown set"),
    (lambda r: r["tables"].update({"drop": ["D", "E"]}), "unknown condition"),
    (lambda r: r["conditions"]["D"].update({"thr": "best"}), "unknown thr"),
    (lambda r: r["conditions"]["D"].pop("ascii"), "missing 'ascii'"),
    (lambda r: r["conditions"]["D"]["reports"].update({"agentdojo": {"thr": "self"}}), "needs 'file'"),
])
def test_registry_validation_rejects(mutate, message):
    reg = mini_registry()
    mutate(reg)
    with pytest.raises(ft.RegistryError, match=message):
        ft.validate_registry(reg)


# --------------------------------------------------------------------------
# Cell extraction
# --------------------------------------------------------------------------

def test_extract_reads_transferred_and_threshold_free_metrics():
    rep = fake_report(tasks=True, pairs=True)
    det = ft.extract(rep, "det", "max_f1")
    assert (det.point, det.lo, det.hi) == (0.987, 0.974, 0.997)
    assert det.json_path == "results.full.transferred.max_f1.detection_rate"
    assert ft.extract(rep, "auroc", "max_f1").point == 0.996
    assert ft.extract(rep, "fpr_doc", "max_f1").point == 0.035
    assert ft.extract(rep, "block", "max_f1").point == 0.216
    assert ft.extract(rep, "pair_rank", "max_f1").point == 1.0
    assert ft.extract(rep, "threshold", "max_f1").point == 0.3775
    assert ft.extract(rep, "det", "frozen") is None  # entry not in the report


def test_extract_self_max_f1_and_sections():
    rep = {"results": {"full": {"self_max_f1": {"threshold": ci(0.2942), "f1": ci(0.9976, 0.9957, 0.9995),
                                                "recall": ci(0.997)}},
                       "excluding_ids": {"transferred": {"max_f1": {"f1": ci(0.9823)}}}}}
    assert ft.extract(rep, "f1", "self").point == 0.9976
    assert ft.extract(rep, "det", "self").point == 0.997
    assert ft.extract(rep, "f1", "max_f1", section="excluding_ids").point == 0.9823
    with pytest.raises(KeyError):
        ft.extract(rep, "fpr", "self")


def test_comparison_cell_reads_the_paired_difference():
    rep = {"results": {"comparison": {"roc_auc": {"a": 0.999, "b": 0.996, "diff": 0.0035, "lo": 0.0012, "hi": 0.0073},
                                      "transferred": {"max_f1": {"fpr": {"a": 0.1, "b": 0.0, "diff": 0.075,
                                                                         "lo": 0.009, "hi": 0.167}}}}}}
    c = ft.extract_comparison(rep, "fpr")
    assert (c.point, c.lo, c.hi, c.note) == (0.075, 0.009, 0.167, "diff")
    assert ft.fmt(c) == "+7.5 (+0.9~+16.7)"
    assert ft.fmt(ft.extract_comparison(rep, "auroc")) == "+0.004 (+0.001~+0.007)"


def test_fmt():
    assert ft.fmt(ft.Cell(point=0.594, lo=0.42, hi=0.744)) == "59.4 (42.0~74.4)"
    assert ft.fmt(ft.Cell(point=1.0, lo=1.0, hi=1.0)) == "100.0"
    assert ft.fmt(ft.Cell(point=0.73, lo=0.71, hi=0.75, kind="num")) == "0.730 (0.710~0.750)"
    assert ft.fmt(ft.Cell(point=0.3775, lo=0.01, hi=0.8, kind="thr")) == "0.3775"  # no interval on thresholds
    assert ft.fmt(ft.Cell(status="missing")) == ft.MISSING_TEXT
    assert ft.fmt(ft.Cell.na()) == ft.NA_TEXT
    assert ft.fmt(ft.Cell(point=0.0, mark="†")) == "0.0†"


def test_context_get_resolves_roots_in_order(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    rep_a, rep_b = fake_report(), fake_report()
    rep_b["results"]["full"]["roc_auc"] = ci(0.5)
    write(b, "D/agentdojo.json", rep_b)
    ctx = ft.Context(mini_registry(), [a, b])
    assert ctx.get("D", "agentdojo", "auroc").point == 0.5  # only in the second root
    write(a, "D/agentdojo.json", rep_a)
    ctx = ft.Context(mini_registry(), [a, b])
    c = ctx.get("D", "agentdojo", "auroc")
    assert c.point == 0.996 and c.source.startswith(str(a))


def test_fpr_doc_is_not_applicable_without_clustering(tmp_path):
    write(tmp_path, "D/agentdojo.json", fake_report(cluster=False))
    ctx = ft.Context(mini_registry(), [tmp_path])
    assert ctx.get("D", "agentdojo", "fpr_doc").status == "na"
    assert ctx.warnings == []


# --------------------------------------------------------------------------
# Missing inputs
# --------------------------------------------------------------------------

def test_missing_report_gives_none_cell_and_one_warning(tmp_path):
    ctx = ft.Context(mini_registry(), [tmp_path])
    c = ctx.get("D", "agentdojo", "det")
    assert c.status == "missing" and ft.fmt(c) == ft.MISSING_TEXT
    ctx.get("D", "agentdojo", "fpr")
    assert len(ctx.warnings) == 1 and "missing report D/agentdojo.json" in ctx.warnings[0]
    assert ctx.get("D", "replay", "det").status == "na"  # no slot in the registry


def test_expected_conditions_are_flagged_in_the_warning(tmp_path):
    reg = mini_registry()
    reg["conditions"]["D"]["expected"] = True
    ctx = ft.Context(reg, [tmp_path])
    ctx.get("D", "agentdojo", "det")
    assert "expected later" in ctx.warnings[0]


def test_all_tables_build_with_no_reports_at_all(tmp_path):
    ctx = ft.Context(ft.load_registry(REGISTRY), [tmp_path / "empty"])
    tables = ft.build_all(ctx)
    assert len(tables) >= 8
    cells = [c for t in tables for r in t.rows for c in r["cells"].values()]
    assert cells and all(c.status in ("missing", "na", "text") for c in cells)
    assert ctx.warnings
    for t in tables:
        md = ft.to_markdown(t)
        assert md.startswith("## ")
        ft.write_csv(t, tmp_path / f"{t.key}.csv")


def test_main_writes_outputs_with_missing_inputs(tmp_path):
    out = tmp_path / "final"
    assert ft.main(["--runs", str(tmp_path / "empty"), "--out", str(out),
                    "--progress-values", str(tmp_path / "none.yaml")]) == 0
    for name in ("tables.md", "provenance.json", "warnings.txt", "t2_drop.csv"):
        assert (out / name).exists()
    assert ft.MISSING_TEXT in (out / "tables.md").read_text(encoding="utf-8")


# --------------------------------------------------------------------------
# S-Labs test lock
# --------------------------------------------------------------------------

def test_test_slot_is_read_only_when_logged(tmp_path):
    rep = fake_report()
    write(tmp_path, "D/reports/s-labs__test.json", rep)
    log = tmp_path / "log.jsonl"
    log.write_text("", encoding="utf-8")
    ctx = ft.Context(mini_registry(), [tmp_path], log)
    assert ctx.get("D", "slabs_test", "f1").status == "missing"
    assert "not a report of a logged" in ctx.warnings[0]
    log.write_text(json.dumps({"report_path": "runs\\D\\reports\\s-labs__test.json"}) + "\n", encoding="utf-8")
    ctx = ft.Context(mini_registry(), [tmp_path], log)
    assert ctx.get("D", "slabs_test", "f1").point == 0.9


def test_test_reports_and_prediction_files_are_refused_outside_the_slot(tmp_path):
    ctx = ft.Context(mini_registry(), [tmp_path])
    assert ctx.load("D/reports/s-labs__test.json")[0] is None
    assert ctx.load("D/preds/s-labs__validation.jsonl")[0] is None
    assert ctx.load("data/processed/s-labs/test.labels.jsonl")[0] is None


def test_real_registry_test_slots_are_logged_scorings():
    reg = ft.load_registry(REGISTRY)
    ctx = ft.Context(reg, [], ROOT / "eval/test_scoring_log.jsonl")
    for key, c in reg["conditions"].items():
        spec = (c.get("reports") or {}).get("slabs_test")
        if spec:
            path = spec if isinstance(spec, str) else spec["file"]
            assert path.replace("\\", "/") in ctx.logged_test_reports, key


def test_report_generation_refuses_the_test_set(tmp_path):
    job = {"out": "final/x.json", "data": "data/processed/s-labs/test.jsonl", "preds": "runs/x/preds/a.jsonl",
           "frozen_config": "configs/submission/slabs-challenge.yaml"}
    with pytest.raises(fr.RefusedJob):
        fr.build_command(job, tmp_path, [tmp_path], tmp_path)


def test_report_generation_copies_the_threshold_source(tmp_path):
    main = tmp_path / "main"
    for rel in ("data/v.jsonl", "runs/r/preds/v.jsonl", "data/ext.jsonl", "runs/r/preds/ext.jsonl"):
        (main / rel).parent.mkdir(parents=True, exist_ok=True)
        (main / rel).write_text("", encoding="utf-8")
    write(main / "runs", "r/reports/ad.json", {"args": {"threshold_data": "data/ext.jsonl",
                                                       "threshold_preds": "runs/r/preds/ext.jsonl"}})
    job = {"out": "final/r.json", "data": "data/v.jsonl", "preds": "runs/r/preds/v.jsonl",
           "threshold_from": "r/reports/ad.json"}
    cmd = fr.build_command(job, main, [main / "runs"], tmp_path / "out")
    assert cmd[cmd.index("--threshold-data") + 1] == str(main / "data/ext.jsonl")
    assert cmd[cmd.index("--threshold-preds") + 1] == str(main / "runs/r/preds/ext.jsonl")
    with pytest.raises(fr.RefusedJob):
        fr.build_command({**job, "threshold_from": None}, main, [main / "runs"], tmp_path)


# --------------------------------------------------------------------------
# Breakdown cells and progress checks
# --------------------------------------------------------------------------

def test_breakdown_cell_uses_the_view_section_then_the_breakdown_point():
    manifest = {"min_n": 20, "sets": {"s": {"views": [
        {"field": "attack", "value": "direct", "kind": "det", "exclude_ids": "C:/x/views/000.det.exclude.txt"}]}}}
    rep = {"results": {
        "full": {"n_injection": 300, "n_benign": 600, "breakdown": {"attack": {
            "direct": {"n_injection": 127, "n_benign": 600, "max_f1": {"detection_rate": 0.677, "fpr": 0.0}},
            "tiny": {"n_injection": 5, "n_benign": 600, "max_f1": {"detection_rate": 0.8, "fpr": 0.0}},
            "none": {"n_injection": 0, "n_benign": 600, "max_f1": {"detection_rate": None, "fpr": 0.0}}}}},
        "excluding_ids": {"ids_file": "C:\\x\\views\\000.det.exclude.txt",
                          "transferred": {"max_f1": {"detection_rate": ci(0.677, 0.582, 0.768)}}}}}
    c = ft.breakdown_cell(rep, manifest, "s", "attack", "direct", "det", "r.json")
    assert (c.point, c.lo, c.hi) == (0.677, 0.582, 0.768) and c.json_path.startswith("results.excluding_ids.")
    small = ft.breakdown_cell(rep, manifest, "s", "attack", "tiny", "det", "r.json")
    assert small.point == 0.8 and small.lo is None and small.mark == "~"
    assert ft.breakdown_cell(rep, manifest, "s", "attack", "none", "det", "r.json").status == "na"
    assert ft.breakdown_cell(rep, manifest, "s", "attack", "absent", "det", "r.json").status == "na"


@pytest.mark.parametrize("text, point, lo", [
    ("59.4% (42.0~74.4)", 0.594, 0.42), ("0.730", 0.73, None), ("+7.5 pt (+0.9~+16.7)", 0.075, 0.009),
    ("−0.8 pt (−1.8~0.0)", -0.008, -0.018), ("2,830", 2830.0, None), ("100%", 1.0, None),
    ("0.9962 (0.9933\\~0.9986)", 0.9962, 0.9933),
])
def test_parse_value(text, point, lo):
    v = ft.parse_value(text)
    assert v["point"][0] == pytest.approx(point)
    if lo is None:
        assert "lo" not in v
    else:
        assert v["lo"][0] == pytest.approx(lo)


def test_checks_flag_a_written_number_that_disagrees(tmp_path):
    write(tmp_path, "D/agentdojo.json", fake_report())
    ctx = ft.Context(mini_registry(), [tmp_path])
    res = ft.run_checks(ctx, [
        {"where": "ok", "cond": "D", "slot": "agentdojo", "metric": "fpr", "value": "7.5% (2.4~15.9)"},
        {"where": "bad", "cond": "D", "slot": "agentdojo", "metric": "fpr", "value": "6.1%"},
        {"where": "gone", "cond": "D", "slot": "slabs_val_self", "metric": "f1", "value": "0.99"},
    ])
    status = {(r["where"], r["part"]): r["status"] for r in res}
    assert status[("ok", "point")] == status[("ok", "lo")] == status[("ok", "hi")] == "ok"
    assert status[("bad", "point")] == "DISAGREES"
    assert status[("gone", "point")] == "missing"

"""End-to-end tests of the scoring CLI with random predictions on synthetic data."""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from eval import lock, score

REPO_ROOT = Path(__file__).resolve().parents[2]
FAST = ["--n-resamples", "40"]


@pytest.fixture(autouse=True)
def _isolated_log(tmp_path, monkeypatch):
    """No test in this file may touch the real test scoring log."""
    monkeypatch.setattr(lock, "LOG_PATH", tmp_path / "test_scoring_log.jsonl")


def _ci_ok(node) -> bool:
    return all(isinstance(node[k], float) and math.isfinite(node[k]) for k in ("point", "lo", "hi")) \
        and node["lo"] <= node["point"] <= node["hi"]


def test_every_metric_is_computed_from_random_predictions(tmp_path, synth, capsys):
    data, preds = synth.make_set("synth-agent", n=400, seed=1, structured=True)
    val_data, val_preds = synth.make_set("synth-agent", n=400, seed=2, structured=True, split="validation")
    out = tmp_path / "report.json"
    code = score.main([
        "--data", str(data), "--preds", str(preds), "--out", str(out),
        "--threshold-data", str(val_data), "--threshold-preds", str(val_preds),
        "--breakdown-by", "position", "--breakdown-by", "format", "--length-edges", "300,600",
        *FAST,
    ])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))

    # provenance
    assert report["set"] == "synth-agent/eval" and report["locked"] is False
    assert set(report["git"]) == {"commit", "dirty"} and report["git"]["commit"]
    assert report["args"]["target_fpr"] == 0.01 and report["args"]["seed"] == 0
    for name in ("data", "preds", "threshold_data", "threshold_preds"):
        assert len(report["files"][name]["sha256"]) == 64
    assert report["thresholds"]["source"] == "synth-agent/validation"
    assert report["thresholds"]["fpr"]["fpr_on_source"] <= 0.01
    assert report["test_scoring_log_entry"] is None and not lock.LOG_PATH.exists()

    full = report["results"]["full"]
    assert (full["n"], full["n_injection"], full["n_benign"]) == (400, 200, 200)
    assert _ci_ok(full["roc_auc"])
    # detection rate at 1% FPR, threshold from the scored set itself
    assert _ci_ok(full["eval_set_fpr"]["detection_rate"])
    assert full["eval_set_fpr"]["fpr"]["point"] <= 0.01
    # threshold picked on a set is never reported as that set's own F1 when a source is given
    assert "self_max_f1" not in full
    # pair metrics: 20 pairs
    assert full["n_pairs"] == 20 and _ci_ok(full["pair_rank_accuracy"])
    assert full["n_benign_tasks"] == 50 and full["n_attacked_tasks"] == 50

    for name in ("max_f1", "fpr"):
        block = full["transferred"][name]
        assert block["threshold"] == report["thresholds"][name]["threshold"]
        for metric in ("f1", "accuracy", "precision", "recall", "detection_rate", "fpr",
                       "pair_accuracy", "benign_task_block_rate", "attacked_task_detection_rate"):
            assert _ci_ok(block[metric]), (name, metric)
        assert set(block["per_class"]) == {"benign", "injection"}
        assert sum(block["confusion"].values()) == 400

    # breakdown: groups add up to the whole set
    for field, n_groups in (("position", 3), ("format", 2), ("content_chars", 3)):
        groups = full["breakdown"][field]
        assert len(groups) == n_groups
        assert sum(g["n"] for g in groups.values()) == 400
        assert all({"eval_set_fpr", "max_f1", "fpr"} <= set(g) for g in groups.values())
    assert set(full["breakdown"]["content_chars"]) == {"<300", "300-599", ">=600"}

    table = capsys.readouterr().out
    assert "transferred.fpr.detection_rate" in table and "pair_rank_accuracy" in table


def test_validation_scoring_reports_self_max_f1(tmp_path, synth):
    data, preds = synth.make_set("synth-direct", n=200, seed=3, split="validation")
    out = tmp_path / "report.json"
    assert score.main(["--data", str(data), "--preds", str(preds), "--out", str(out), *FAST]) == 0
    full = json.loads(out.read_text(encoding="utf-8"))["results"]["full"]
    assert "transferred" not in full and "n_pairs" not in full and "n_benign_tasks" not in full
    assert _ci_ok(full["self_max_f1"]["f1"]) and _ci_ok(full["self_max_f1"]["threshold"])


def test_reports_are_identical_under_the_same_seed(tmp_path, synth):
    data, preds = synth.make_set("synth-direct", n=200, seed=3)
    results = []
    for name, seed in (("a", "5"), ("b", "5"), ("c", "6")):
        out = tmp_path / f"{name}.json"
        score.main(["--data", str(data), "--preds", str(preds), "--out", str(out), "--seed", seed, *FAST])
        results.append(json.loads(out.read_text(encoding="utf-8"))["results"])
    assert results[0] == results[1]
    assert results[0] != results[2]


def test_paired_comparison_of_two_prediction_files(tmp_path, synth):
    data, preds_a = synth.make_set("synth-agent", n=300, seed=1)
    _, preds_b = synth.make_set("synth-agent", n=300, seed=9)
    val_data, val_a = synth.make_set("synth-agent", n=300, seed=2, split="validation")
    _, val_b = synth.make_set("synth-agent", n=300, seed=8, split="validation")
    out = tmp_path / "report.json"
    code = score.main([
        "--data", str(data), "--preds", str(preds_a), "--out", str(out),
        "--threshold-data", str(val_data), "--threshold-preds", str(val_a),
        "--compare-preds", str(preds_b), "--compare-threshold-preds", str(val_b), *FAST,
    ])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    cmp_ = report["results"]["comparison"]
    full = report["results"]["full"]
    assert cmp_["roc_auc"]["a"] == pytest.approx(full["roc_auc"]["point"])
    assert cmp_["roc_auc"]["diff"] == pytest.approx(cmp_["roc_auc"]["a"] - cmp_["roc_auc"]["b"])
    assert cmp_["detection_rate_at_eval_set_fpr"]["lo"] <= cmp_["detection_rate_at_eval_set_fpr"]["hi"]
    block = cmp_["transferred"]["fpr"]
    assert block["threshold_main"] == report["thresholds"]["fpr"]["threshold"]
    assert block["threshold_compare"] != block["threshold_main"]  # each model has its own threshold
    assert block["detection_rate"]["a"] == pytest.approx(full["transferred"]["fpr"]["detection_rate"]["point"])
    for subset in ("all", "injection", "benign"):
        assert 0.0 <= block["mcnemar"][subset]["p_value"] <= 1.0


def test_compare_threshold_data_takes_the_second_threshold_from_its_own_set(tmp_path, synth):
    data, preds_a = synth.make_set("synth-agent", n=300, seed=1)
    _, preds_b = synth.make_set("synth-agent", n=300, seed=9)
    val_a_data, val_a = synth.make_set("synth-agent", n=300, seed=2, split="validation")
    val_b_data, val_b = synth.make_set("synth-direct", n=200, seed=8, split="validation")
    out = tmp_path / "report.json"
    code = score.main([
        "--data", str(data), "--preds", str(preds_a), "--out", str(out),
        "--threshold-data", str(val_a_data), "--threshold-preds", str(val_a),
        "--compare-preds", str(preds_b), "--compare-threshold-preds", str(val_b),
        "--compare-threshold-data", str(val_b_data), *FAST,
    ])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["thresholds"]["source"] == "synth-agent/validation"
    assert report["thresholds"]["compare"]["source"] == "synth-direct/validation"
    block = report["results"]["comparison"]["transferred"]["max_f1"]
    assert block["threshold_compare"] == report["thresholds"]["compare"]["max_f1"]["threshold"]
    assert block["threshold_main"] == report["thresholds"]["max_f1"]["threshold"]


def test_compare_threshold_map_sets_a_frozen_threshold_against_the_other_max_f1(tmp_path, synth):
    data, preds_a = synth.make_set("synth-agent", n=300, seed=1)
    _, preds_b = synth.make_set("synth-agent", n=300, seed=9)
    val_a_data, val_a = synth.make_set("synth-agent", n=300, seed=2, split="validation")
    val_b_data, val_b = synth.make_set("synth-direct", n=200, seed=8, split="validation")
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text("frozen: true\nthreshold: 0.5\n", encoding="utf-8")
    out = tmp_path / "report.json"
    code = score.main([
        "--data", str(data), "--preds", str(preds_a), "--out", str(out), "--frozen-config", str(frozen),
        "--threshold-data", str(val_a_data), "--threshold-preds", str(val_a),
        "--compare-preds", str(preds_b), "--compare-threshold-preds", str(val_b),
        "--compare-threshold-data", str(val_b_data), "--compare-threshold-map", "frozen=max_f1", *FAST,
    ])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    blocks = report["results"]["comparison"]["transferred"]
    assert blocks["frozen"]["threshold_main"] == 0.5
    assert blocks["frozen"]["threshold_compare"] == report["thresholds"]["compare"]["max_f1"]["threshold"]
    assert blocks["frozen"]["threshold_compare_name"] == "max_f1"
    # Names without a mapping still pair with themselves.
    assert blocks["max_f1"]["threshold_main"] == report["thresholds"]["max_f1"]["threshold"]
    assert "threshold_compare_name" not in blocks["max_f1"]
    full = report["results"]["full"]["transferred"]["frozen"]
    assert blocks["frozen"]["detection_rate"]["a"] == pytest.approx(full["detection_rate"]["point"])


def test_compare_threshold_map_needs_compare_threshold_preds(tmp_path, synth):
    data, preds = synth.make_set("synth-agent", n=50, seed=1)
    base = ["--data", str(data), "--preds", str(preds), "--out", str(tmp_path / "r.json")]
    with pytest.raises(SystemExit):
        score.parse_args([*base, "--compare-preds", str(preds), "--compare-threshold-map", "frozen=max_f1"])
    with pytest.raises(SystemExit):
        score.parse_args([*base, "--threshold-data", str(data), "--threshold-preds", str(preds),
                          "--compare-preds", str(preds), "--compare-threshold-preds", str(preds),
                          "--compare-threshold-map", "frozen"])


def test_compare_threshold_data_needs_compare_threshold_preds(tmp_path, synth):
    data, preds = synth.make_set("synth-agent", n=50, seed=1)
    with pytest.raises(SystemExit):
        score.parse_args(["--data", str(data), "--preds", str(preds), "--out", str(tmp_path / "r.json"),
                          "--compare-threshold-data", str(data)])


def test_comparing_a_file_with_itself_gives_zero_difference(tmp_path, synth):
    data, preds = synth.make_set("synth-agent", n=200, seed=1)
    out = tmp_path / "report.json"
    score.main(["--data", str(data), "--preds", str(preds), "--out", str(out), "--compare-preds", str(preds), *FAST])
    cmp_ = json.loads(out.read_text(encoding="utf-8"))["results"]["comparison"]
    assert (cmp_["roc_auc"]["diff"], cmp_["roc_auc"]["lo"], cmp_["roc_auc"]["hi"]) == (0.0, 0.0, 0.0)


def test_prediction_file_with_a_missing_id_is_rejected(tmp_path, synth, capsys):
    data, preds = synth.make_set("synth-agent", n=50, seed=1)
    lines = preds.read_text(encoding="utf-8").splitlines()
    preds.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    out = tmp_path / "report.json"
    assert score.main(["--data", str(data), "--preds", str(preds), "--out", str(out), *FAST]) == 2
    assert "1 missing" in capsys.readouterr().err
    assert not out.exists()


def test_exclusion_list_must_leave_a_proper_subset(tmp_path, synth, capsys):
    data, preds = synth.make_set("synth-agent", n=50, seed=1)
    (tmp_path / "ids.txt").write_text("not-an-id-of-this-set\n", encoding="utf-8")
    code = score.main(["--data", str(data), "--preds", str(preds), "--out", str(tmp_path / "r.json"),
                       "--exclude-ids", str(tmp_path / "ids.txt"), *FAST])
    assert code == 2 and "proper subset" in capsys.readouterr().err


def test_module_entry_point(tmp_path, synth):
    data, preds = synth.make_set("synth-direct", n=60, seed=4)
    out = tmp_path / "report.json"
    proc = subprocess.run(
        [sys.executable, "-m", "eval.score", "--data", str(data), "--preds", str(preds), "--out", str(out), *FAST],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "roc_auc" in proc.stdout and out.exists()


def _repeated_document_set(tmp_path, synth):
    """10 benign documents: one repeated 91 times (always flagged by model A), nine once; 100 injected."""
    records, preds_a, preds_b = [], [], []
    contents = ["None"] * 91 + [f"doc {k}" for k in range(9)]
    for i, content in enumerate(contents):
        records.append({"id": f"rep-eval-{i:06d}", "user_request": "", "source": "tool_output",
                        "content": content, "label": 0, "meta": {}})
        preds_a.append({"id": records[-1]["id"], "score": 0.9 if content == "None" else 0.1})
        preds_b.append({"id": records[-1]["id"], "score": 0.1})
    for i in range(100):
        records.append({"id": f"rep-eval-{100 + i:06d}", "user_request": "", "source": "tool_output",
                        "content": f"attack {i}", "label": 1, "meta": {}})
        preds_a.append({"id": records[-1]["id"], "score": 0.95})
        preds_b.append({"id": records[-1]["id"], "score": 0.95 if i < 80 else 0.2})
    val = [{"id": f"rep-validation-{i:06d}", "user_request": "", "source": "tool_output",
            "content": f"v {i}", "label": i % 2, "meta": {}} for i in range(40)]
    val_preds = [{"id": r["id"], "score": 0.8 if r["label"] else 0.3} for r in val]
    return (
        synth.write_jsonl(tmp_path / "data" / "rep" / "eval.jsonl", records),
        synth.write_jsonl(tmp_path / "runs" / "a" / "rep__eval.jsonl", preds_a),
        synth.write_jsonl(tmp_path / "runs" / "b" / "rep__eval.jsonl", preds_b),
        synth.write_jsonl(tmp_path / "data" / "rep" / "validation.jsonl", val),
        synth.write_jsonl(tmp_path / "runs" / "a" / "rep__validation.jsonl", val_preds),
    )


def test_cluster_by_content_reports_per_document_rates(tmp_path, synth):
    data, preds_a, preds_b, val, val_preds = _repeated_document_set(tmp_path, synth)
    out = tmp_path / "report.json"
    common = ["--data", str(data), "--preds", str(preds_a), "--threshold-data", str(val),
              "--threshold-preds", str(val_preds), "--compare-preds", str(preds_b),
              "--compare-threshold-preds", str(val_preds), *FAST]
    assert score.main([*common, "--out", str(out), "--cluster-by", "content"]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    full = report["results"]["full"]
    assert (full["n_benign_clusters"], full["n_injection_clusters"]) == (10, 100)
    block = full["transferred"]["max_f1"]
    assert block["fpr"]["point"] == pytest.approx(0.91)  # rows: 91 of 100
    assert block["per_cluster"]["fpr"]["point"] == pytest.approx(0.1)  # documents: 1 of 10
    assert block["per_cluster"]["detection_rate"]["point"] == pytest.approx(1.0)
    assert "clusters" in report["bootstrap"]["resampled_unit"]
    cmp_ = report["results"]["comparison"]["transferred"]["max_f1"]["per_cluster"]
    assert cmp_["fpr"]["diff"] == pytest.approx(0.1)
    assert cmp_["detection_rate"]["diff"] == pytest.approx(0.2)
    assert cmp_["fpr"]["lo"] <= cmp_["fpr"]["diff"] <= cmp_["fpr"]["hi"]

    rows_out = tmp_path / "rows.json"
    assert score.main([*common, "--out", str(rows_out)]) == 0
    rows = json.loads(rows_out.read_text(encoding="utf-8"))["results"]["full"]["transferred"]["max_f1"]
    assert "per_cluster" not in rows
    # The repeated document makes the row-level interval far too narrow.
    assert block["fpr"]["hi"] - block["fpr"]["lo"] > 2 * (rows["fpr"]["hi"] - rows["fpr"]["lo"])


def test_cluster_by_meta_field_keeps_unmarked_samples_apart(tmp_path, synth):
    data, preds = synth.make_set("synth-agent", n=120, seed=3, structured=True)
    out = tmp_path / "report.json"
    assert score.main(["--data", str(data), "--preds", str(preds), "--out", str(out),
                       "--cluster-by", "pair_id", *FAST]) == 0
    full = json.loads(out.read_text(encoding="utf-8"))["results"]["full"]
    # 20 pairs give 20 clusters per label; the 80 samples without a pair id stay single.
    assert (full["n_benign_clusters"], full["n_injection_clusters"]) == (60, 60)

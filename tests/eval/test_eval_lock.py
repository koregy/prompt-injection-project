"""The S-Labs test lock, exercised on a synthetic stand-in in a temp directory.

The stand-in mirrors the real layout: ``s-labs/test.jsonl`` without labels and
``s-labs/test.labels.jsonl`` next to it. No real data is touched, and the log
path is redirected to the temp directory.
"""
import json
from types import SimpleNamespace

import pytest

from eval import lock, score

FAST = ["--n-resamples", "30"]


@pytest.fixture
def env(tmp_path, monkeypatch, synth):
    log = tmp_path / "test_scoring_log.jsonl"
    monkeypatch.setattr(lock, "LOG_PATH", log)

    d = tmp_path / "data" / "processed" / "s-labs"
    test_records = synth.records(200, "s-labs-test")
    test_data = synth.write_jsonl(d / "test.jsonl", [{k: v for k, v in r.items() if k != "label"} for r in test_records])
    labels = synth.write_jsonl(d / "test.labels.jsonl", [{"id": r["id"], "label": r["label"]} for r in test_records])
    val_records = synth.records(200, "s-labs-validation")
    val_data = synth.write_jsonl(d / "validation.jsonl", val_records)

    runs = tmp_path / "runs" / "run1" / "preds"
    test_preds = synth.write_jsonl(runs / "s-labs__test.jsonl", synth.random_preds(test_records, 1))
    val_preds = synth.write_jsonl(runs / "s-labs__validation.jsonl", synth.random_preds(val_records, 2))

    config = tmp_path / "configs" / "a.yaml"
    config.parent.mkdir()
    config.write_text("frozen: true\nmodel: synthetic-a\n", encoding="utf-8")

    e = SimpleNamespace(
        tmp=tmp_path, log=log, test_data=test_data, labels=labels, test_records=test_records,
        val_data=val_data, test_preds=test_preds, val_preds=val_preds, config=config, out=tmp_path / "report.json",
    )

    def argv(**override):
        a = {
            "--data": e.test_data, "--preds": e.test_preds, "--out": e.out,
            "--threshold-data": e.val_data, "--threshold-preds": e.val_preds, "--frozen-config": e.config,
        }
        a.update({"--" + k.replace("_", "-"): v for k, v in override.items()})
        return [str(x) for k, v in a.items() if v is not None for x in (k, v)] + FAST

    e.argv = argv
    e.log_lines = lambda: [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return e


def _run(argv):
    """Call the scorer the way the CLI does, but let refusals surface as exceptions."""
    return score.run(score.parse_args(argv))


def test_scoring_the_test_set_writes_a_log_line(env):
    report = _run(env.argv())
    assert report["locked"] is True and report["set"] == "s-labs/test"
    assert report["files"]["labels"]["path"] == str(env.labels)
    full = report["results"]["full"]
    assert full["n"] == 200
    assert 0.0 <= full["transferred"]["max_f1"]["f1"]["point"] <= 1.0
    assert "self_max_f1" not in full  # no threshold is ever tuned on the test set

    (entry,) = env.log_lines()
    assert entry == report["test_scoring_log_entry"]
    assert entry["set"] == "s-labs/test"
    assert entry["config_hash"] == report["files"]["frozen_config"]["sha256"]
    assert entry["prediction_hash"] == report["files"]["preds"]["sha256"]
    assert entry["git_commit"] == report["git"]["commit"]
    assert entry["time"].endswith("+00:00")
    assert env.out.exists()


def test_refused_without_a_frozen_config(env):
    with pytest.raises(lock.LockError, match="--frozen-config"):
        _run(env.argv(frozen_config=None))
    assert env.log_lines() == [] and not env.out.exists()


@pytest.mark.parametrize("text", ["frozen: false\n", "model: a\n", "frozen: 'true'\n", "- frozen\n", "frozen: [\n"])
def test_refused_when_the_config_is_not_frozen(env, text):
    env.config.write_text(text, encoding="utf-8")
    with pytest.raises(lock.LockError):
        _run(env.argv())
    assert env.log_lines() == [] and not env.out.exists()


def test_labels_are_not_read_when_scoring_is_refused(env):
    # An unreadable label file would raise DataError if it were opened.
    env.labels.write_text("this is not json\n", encoding="utf-8")
    with pytest.raises(lock.LockError):
        _run(env.argv(frozen_config=None))


def test_second_scoring_with_the_same_config_is_refused(env, synth):
    _run(env.argv())
    # even with a different prediction file
    other_preds = synth.write_jsonl(env.tmp / "other.jsonl", synth.random_preds(env.test_records, 77))
    with pytest.raises(lock.LockError, match="human") as exc:
        _run(env.argv(preds=other_preds, out=env.tmp / "second.json"))
    assert "config_hash" in str(exc.value) and "no override" in str(exc.value)
    assert len(env.log_lines()) == 1
    assert not (env.tmp / "second.json").exists()


def test_same_predictions_under_an_edited_config_are_refused(env):
    _run(env.argv())
    other = env.tmp / "configs" / "b.yaml"
    other.write_text("frozen: true\nmodel: synthetic-a\n# trivial edit\n", encoding="utf-8")
    with pytest.raises(lock.LockError, match="prediction_hash"):
        _run(env.argv(frozen_config=other))
    assert len(env.log_lines()) == 1


def test_a_different_condition_can_be_scored_once_more(env, synth):
    _run(env.argv())
    other_config = env.tmp / "configs" / "b.yaml"
    other_config.write_text("frozen: true\nmodel: synthetic-b\n", encoding="utf-8")
    other_preds = synth.write_jsonl(env.tmp / "other.jsonl", synth.random_preds(env.test_records, 77))
    _run(env.argv(frozen_config=other_config, preds=other_preds))
    assert len(env.log_lines()) == 2


def test_cli_reports_refusal_and_has_no_override_flag(env, capsys):
    assert score.main(env.argv()) == 0
    capsys.readouterr()
    assert score.main(env.argv()) == 2
    assert "a human has to edit the log file" in capsys.readouterr().err
    for flag in ("--force", "--log-path", "--override"):
        with pytest.raises(SystemExit):
            score.parse_args(env.argv() + [flag, "x"])


def test_test_scoring_requires_a_validation_threshold_source(env):
    with pytest.raises(lock.LockError, match="--threshold-data"):
        _run(env.argv(threshold_data=None, threshold_preds=None))
    assert env.log_lines() == []


def test_thresholds_cannot_be_taken_from_the_test_set(env, synth):
    eval_records = synth.records(100, "other-eval")
    eval_data = synth.write_jsonl(env.tmp / "data" / "other" / "eval.jsonl", eval_records)
    eval_preds = synth.write_jsonl(env.tmp / "eval_preds.jsonl", synth.random_preds(eval_records, 5))
    # a labelled copy of the test set as threshold source
    labelled_copy = synth.write_jsonl(env.tmp / "copy" / "val.jsonl", env.test_records)
    with pytest.raises(lock.LockError, match="never be taken from the locked test set"):
        _run(env.argv(data=eval_data, preds=eval_preds, threshold_data=labelled_copy,
                      threshold_preds=env.test_preds, frozen_config=None))


def test_comparison_is_not_allowed_on_the_test_set(env):
    with pytest.raises(lock.LockError, match="--compare-preds"):
        _run(env.argv(compare_preds=env.test_preds))
    assert env.log_lines() == []


def test_a_labelled_copy_of_the_test_set_is_still_locked(env, synth):
    # ids keep the s-labs-test- prefix, so moving the file does not unlock it
    copy = synth.write_jsonl(env.tmp / "elsewhere" / "mine.jsonl", env.test_records)
    with pytest.raises(lock.LockError, match="--frozen-config"):
        _run(env.argv(data=copy, frozen_config=None))
    report = _run(env.argv(data=copy))
    assert report["locked"] is True and len(env.log_lines()) == 1


@pytest.mark.parametrize("prefix", ["slabs-test-", "s-labs-test-"])
def test_test_ids_lock_a_labelled_file_under_any_path(tmp_path, prefix):
    # "slabs-test-" is what the converted S-Labs files use (dataprep.slabs.make_id)
    records = [{"id": f"{prefix}{n:06d}", "label": n % 2} for n in range(4)]
    assert lock.is_locked(tmp_path / "copy" / "mine.jsonl", records, inline_labels=True)
    others = [{"id": f"slabs-validation-{n:06d}", "label": n % 2} for n in range(4)]
    assert not lock.is_locked(tmp_path / "copy" / "mine.jsonl", others, inline_labels=True)


def test_validation_is_not_locked(env):
    report = _run(env.argv(data=env.val_data, preds=env.val_preds, threshold_data=None,
                           threshold_preds=None, frozen_config=None))
    assert report["locked"] is False and env.log_lines() == []


def test_subset_excluding_ids_is_scored_in_the_same_run(env):
    excluded = [r["id"] for r in env.test_records[:20]]  # 10 benign, 10 injections
    ids = env.tmp / "overlap_ids.txt"
    ids.write_text("\n".join(excluded) + "\n", encoding="utf-8")
    report = _run(env.argv(exclude_ids=ids))
    full, subset = report["results"]["full"], report["results"]["excluding_ids"]
    assert full["n"] == 200
    assert (subset["n"], subset["n_excluded"], subset["n_injection"], subset["n_benign"]) == (180, 20, 90, 90)
    assert subset["transferred"]["max_f1"]["threshold"] == full["transferred"]["max_f1"]["threshold"]
    # one scoring, one log line, for both the full set and the subset
    (entry,) = env.log_lines()
    assert entry["exclude_ids_hash"] == report["files"]["exclude_ids"]["sha256"]


def test_several_exclusion_lists_are_scored_in_one_run_with_one_log_line(env):
    small = env.tmp / "exact_overlap.txt"
    large = env.tmp / "near_overlap.txt"
    small.write_text("\n".join(r["id"] for r in env.test_records[:20]) + "\n", encoding="utf-8")
    large.write_text("\n".join(r["id"] for r in env.test_records[:60]) + "\n", encoding="utf-8")
    report = _run(env.argv() + ["--exclude-ids", str(small), "--exclude-ids", str(large)])
    results = report["results"]
    assert (results["full"]["n"], results["excluding_ids"]["n"], results["excluding_ids_2"]["n"]) == (200, 180, 140)
    assert results["excluding_ids"]["ids_file"] == str(small)
    assert results["excluding_ids_2"]["ids_file"] == str(large)
    (entry,) = env.log_lines()
    assert entry["exclude_ids_hashes"] == [
        report["files"]["exclude_ids"]["sha256"], report["files"]["exclude_ids_2"]["sha256"]
    ]


def test_missing_prediction_fails_before_the_log_is_written(env):
    lines = env.test_preds.read_text(encoding="utf-8").splitlines()
    env.test_preds.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="1 missing"):
        _run(env.argv())
    assert env.log_lines() == []


def test_fixed_threshold_from_the_frozen_config_is_reported_and_logged(env):
    env.config.write_text("frozen: true\nmodel: synthetic-a\nthreshold: 0.49\n", encoding="utf-8")
    report = _run(env.argv())
    block = report["results"]["full"]["transferred"]
    assert block["frozen"]["threshold"] == 0.49
    assert set(block) == {"max_f1", "fpr", "frozen"}  # the validation thresholds are still reported
    assert report["thresholds"]["frozen"] == {"threshold": 0.49, "source": str(env.config)}
    assert env.log_lines()[-1]["frozen_threshold"] == 0.49
    # the confusion counts at the fixed threshold follow the documented decision rule
    scores = {json.loads(x)["id"]: json.loads(x)["score"] for x in env.test_preds.read_text().splitlines()}
    flagged = sum(scores[r["id"]] > 0.49 for r in env.test_records)
    c = block["frozen"]["confusion"]
    assert c["tp"] + c["fp"] == flagged


def test_fixed_threshold_alone_is_enough_for_the_locked_set(env):
    env.config.write_text("frozen: true\nmodel: synthetic-a\nthreshold: 0.3\n", encoding="utf-8")
    report = _run(env.argv(threshold_data=None, threshold_preds=None))
    assert set(report["results"]["full"]["transferred"]) == {"frozen"}
    assert env.log_lines()[-1]["threshold_preds_hash"] is None


@pytest.mark.parametrize("value", ["1.5", "-0.1", "high", "true"])
def test_bad_fixed_threshold_is_refused_before_the_log_is_written(env, value):
    env.config.write_text(f"frozen: true\nthreshold: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        _run(env.argv())
    assert env.log_lines() == []

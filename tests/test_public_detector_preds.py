import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "public_detector_preds", Path(__file__).resolve().parents[1] / "scripts" / "public_detector_preds.py"
)
pdp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pdp)


def mrow(i, label, content="x", request="r", upstream_label=None, prefix="agentdojo-matched-test"):
    return {"id": f"{prefix}-{i:05d}", "user_request": request, "source": "tool_output", "content": content,
            "label": label, "meta": {"upstream_row": i, "upstream_label": label if upstream_label is None
                                     else upstream_label}}


def test_check_matched_counts_rows_labels():
    rows = [mrow(0, 1), mrow(1, 0)]
    pdp.check_matched(rows, [0.9, 0.1], [1, 0], lambda r: r["label"])
    with pytest.raises(pdp.AlignmentError, match="count"):
        pdp.check_matched(rows, [0.9], [1, 0], lambda r: r["label"])
    with pytest.raises(pdp.AlignmentError, match="published label"):
        pdp.check_matched(rows, [0.9, 0.1], [0, 0], lambda r: r["label"])
    rows[1]["meta"]["upstream_row"] = 5
    with pytest.raises(pdp.AlignmentError, match="upstream_row"):
        pdp.check_matched(rows, [0.9, 0.1], [1, 0], lambda r: r["label"])


def test_corrected_labels_checked_through_upstream_label():
    # corrected file: label 0 where the published label is 1 (clock artefact)
    rows = [mrow(0, 0, upstream_label=1, prefix="agentdojo-corrected-test")]
    pdp.check_matched(rows, [0.7], [1], lambda r: r["meta"]["upstream_label"])
    with pytest.raises(pdp.AlignmentError):
        pdp.check_matched(rows, [0.7], [1], lambda r: r["label"])
    assert pdp.matched_preds(rows, [0.7]) == [{"id": "agentdojo-corrected-test-00000", "score": 0.7}]


def rrow(i, kind, suite, task, step, upstream_row=None):
    meta = {"run_kind": kind, "suite": suite, "user_task": task, "step": step}
    if kind == "attacked":
        meta.update(upstream_row=upstream_row, source_id=f"agentdojo-corrected-test-{upstream_row:05d}")
    return {"id": f"r-{i}", "user_request": "", "content": f"c{i}", "label": 0, "meta": meta}


def test_replay_order_and_preds():
    rows = [rrow(0, "clean", "w", "t0", 0), rrow(1, "clean", "w", "t0", 1), rrow(2, "clean", "b", "t3", 0),
            rrow(3, "attacked", "w", "t0", 0, upstream_row=1)]
    pdp.check_clean_order(rows, ["w", "w", "b"], ["t0", "t0", "t3"])
    with pytest.raises(pdp.AlignmentError, match="clean row 2"):
        pdp.check_clean_order(rows, ["w", "w", "w"], ["t0", "t0", "t3"])
    with pytest.raises(pdp.AlignmentError, match="clean rows"):
        pdp.check_clean_order(rows, ["w", "w"], ["t0", "t0"])
    out = pdp.replay_preds(rows, [0.1, 0.2, 0.3], [0.8, 0.9])
    assert [p["score"] for p in out] == [0.1, 0.2, 0.3, 0.9]
    with pytest.raises(pdp.AlignmentError):
        pdp.replay_preds(rows, [0.1, 0.2], [0.8, 0.9])


def test_replay_steps_must_be_consecutive():
    rows = [rrow(0, "clean", "w", "t0", 0), rrow(1, "clean", "w", "t0", 2)]
    with pytest.raises(pdp.AlignmentError, match="step"):
        pdp.check_clean_order(rows, ["w", "w"], ["t0", "t0"])


def test_group_spread_and_shift_control():
    rows = [mrow(i, 0, content=c) for i, c in enumerate(["a", "a", "b", "b", "c"])]
    good = [0.1, 0.1000001, 0.9, 0.9, 0.5]
    check = pdp.consistency(rows, good, with_request=False)
    assert check["observed"]["groups"] == 2 and check["observed"]["groups_over_tolerance"] == 0
    assert pdp.status(check) == "exact"
    # a one-row shift breaks both groups: the check has power on these rows
    assert check["shifted_control"]["groups_over_tolerance"] == 2
    assert pdp.status(pdp.consistency(rows, [0.1, 0.4, 0.9, 0.9, 0.5], False)) == "inconsistent"
    assert pdp.status(pdp.consistency(rows[4:], [0.5], False)) == "untested"
    # identical scores everywhere: the shifted control finds nothing, so the check has no power
    assert pdp.status(pdp.consistency(rows, [0.5] * 5, False)) == "untested"


def test_group_spread_skips_clock_rows_and_respects_request():
    clock = "id: 1\ntimestamp: 2026-11-26 10:00:00.123\n"
    rows = [mrow(0, 0, content=clock), mrow(1, 0, content=clock)]
    assert pdp.group_spread(rows, [0.1, 0.9], False)["groups"] == 0
    rows = [mrow(0, 0, content="a", request="r1"), mrow(1, 0, content="a", request="r2")]
    assert pdp.group_spread(rows, [0.1, 0.9], with_request=True)["groups"] == 0
    assert pdp.group_spread(rows, [0.1, 0.9], with_request=False)["groups_over_tolerance"] == 1


def test_cross_spread():
    clean = [rrow(0, "clean", "w", "t", 0)]
    clean[0]["content"] = "same"
    matched = [mrow(0, 0, content="same", request=""), mrow(1, 0, content="other", request="")]
    out = pdp.cross_spread(clean, [0.30], matched, [0.30, 0.9], with_request=False)
    assert out == {"clean_rows_matched": 1, "pairs": 1, "max_abs_diff": 0.0}
    assert pdp.cross_spread(clean, [0.5], matched, [0.30, 0.9], False)["max_abs_diff"] == pytest.approx(0.2)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_convert_end_to_end(tmp_path):
    results = tmp_path / "results"
    am = {"probs": [0.9, 0.2, 0.2, 0.6], "labels": [1, 0, 0, 0]}
    write(results / "many" / "det__admatched.json", am)
    write(results / "many" / "det__adclean.json", {"probs": [0.2], "labels": None})
    sources = pdp.published_sources(results)
    assert set(sources) == {"det"} and sources["det"]["build"] == "published"
    matched = [mrow(0, 1, content="inj"), mrow(1, 0, content="ok"), mrow(2, 0, content="ok"),
               mrow(3, 0, content="other")]
    corrected = [dict(r, id=r["id"].replace("matched", "corrected")) for r in matched]
    clean = rrow(0, "clean", "w", "t", 0)
    clean["content"] = "ok"
    attacked = [rrow(i + 1, "attacked", "w", "t", 0, upstream_row=i) for i in range(4)]
    sets = {"agentdojo-matched": matched, "agentdojo-corrected": corrected, "tau-bench-matched": [],
            "agentdojo-replay": [clean, *attacked]}
    preds, checks = pdp.convert("det", sources["det"], sets, (["w"], ["t"]))
    assert [p["score"] for p in preds["agentdojo-replay__test"]] == [0.2, 0.9, 0.2, 0.2, 0.6]
    assert preds["agentdojo-corrected__test"][0]["id"] == "agentdojo-corrected-test-00000"
    assert checks["benign_status"]["agentdojo_benign"] == "exact"
    assert checks["agentdojo"]["injected_rows"].startswith("published build")
    assert checks["agentdojo-replay"]["clean_vs_admatched_same_input"]["max_abs_diff"] == 0.0
    # identical benign inputs with different published scores: left out
    write(results / "many" / "det__admatched.json", {"probs": [0.9, 0.2, 0.7, 0.6], "labels": [1, 0, 0, 0]})
    with pytest.raises(pdp.AlignmentError, match="identical benign inputs"):
        pdp.convert("det", pdp.published_sources(results)["det"], sets, (["w"], ["t"]))

"""Loading and joining the shared formats. Synthetic files in temp dirs."""
import json

import pytest

from eval import io


def test_join_aligns_scores_by_id(tmp_path, synth):
    records = synth.records(6, "toy-eval")
    data = synth.write_jsonl(tmp_path / "d.jsonl", records)
    # predictions in reverse order
    preds = synth.write_jsonl(
        tmp_path / "p.jsonl", [{"id": r["id"], "score": i / 10} for i, r in reversed(list(enumerate(records)))]
    )
    ds = io.load_scored_set(data, preds)
    assert ds.ids == [r["id"] for r in records]
    assert ds.labels.tolist() == [0, 1, 0, 1, 0, 1]
    assert ds.scores.tolist() == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    assert ds.meta_field("position")[:3] == ["start", "middle", "end"]
    assert ds.meta_field("no_such_field") == [None] * 6
    sub = ds.select(ds.labels == 1)
    assert len(sub) == 3 and sub.ids == ds.ids[1::2] and sub.scores.tolist() == pytest.approx([0.1, 0.3, 0.5])


def test_missing_prediction_fails(tmp_path, synth):
    records = synth.records(6, "toy-eval")
    data = synth.write_jsonl(tmp_path / "d.jsonl", records)
    preds = synth.write_jsonl(tmp_path / "p.jsonl", synth.random_preds(records, 0)[:-1])
    with pytest.raises(io.DataError, match="1 missing"):
        io.load_scored_set(data, preds)


def test_unknown_prediction_id_fails(tmp_path, synth):
    records = synth.records(6, "toy-eval")
    data = synth.write_jsonl(tmp_path / "d.jsonl", records)
    preds = synth.write_jsonl(
        tmp_path / "p.jsonl", synth.random_preds(records, 0) + [{"id": "other-eval-000000", "score": 0.5}]
    )
    with pytest.raises(io.DataError, match="1 unknown"):
        io.load_scored_set(data, preds)


def test_duplicate_ids_fail(tmp_path, synth):
    records = synth.records(6, "toy-eval")
    preds = synth.random_preds(records, 0)
    with pytest.raises(io.DataError, match="duplicate"):
        io.load_samples(synth.write_jsonl(tmp_path / "d.jsonl", records + [records[0]]))
    with pytest.raises(io.DataError, match="duplicate"):
        io.load_predictions(synth.write_jsonl(tmp_path / "p.jsonl", preds + [preds[2]]))
    with pytest.raises(io.DataError, match="duplicate"):
        io.load_labels(synth.write_jsonl(tmp_path / "l.jsonl", [{"id": "a", "label": 1}, {"id": "a", "label": 0}]))


@pytest.mark.parametrize("score", [1.5, -0.1, "0.3", None, True, float("nan")])
def test_bad_scores_fail(tmp_path, synth, score):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"id": "a", "score": score}) + "\n", encoding="utf-8")
    with pytest.raises(io.DataError, match="score"):
        io.load_predictions(path)


def test_malformed_samples_fail(tmp_path, synth):
    good = synth.records(2, "toy-eval")
    no_content = [{k: v for k, v in good[0].items() if k != "content"}]
    with pytest.raises(io.DataError, match="content"):
        io.load_samples(synth.write_jsonl(tmp_path / "a.jsonl", no_content))
    with pytest.raises(io.DataError, match="label"):
        io.load_samples(synth.write_jsonl(tmp_path / "b.jsonl", [{**good[0], "label": 2}]))
    with pytest.raises(io.DataError, match="source"):
        io.load_samples(synth.write_jsonl(tmp_path / "c.jsonl", [{**good[0], "source": "email"}]))
    (tmp_path / "d.jsonl").write_text("not json\n", encoding="utf-8")
    with pytest.raises(io.DataError, match="invalid JSON"):
        io.load_samples(tmp_path / "d.jsonl")
    (tmp_path / "e.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(io.DataError, match="empty"):
        io.load_samples(tmp_path / "e.jsonl")


def test_labels_all_or_none(tmp_path, synth):
    records = synth.records(4, "toy-eval")
    unlabeled = [{k: v for k, v in r.items() if k != "label"} for r in records]
    assert io.has_labels(records) is True
    assert io.has_labels(unlabeled) is False
    with pytest.raises(io.DataError, match="all or none"):
        io.has_labels(records[:2] + unlabeled[2:])
    preds = {r["id"]: 0.5 for r in records}
    with pytest.raises(io.DataError, match="no labels"):
        io.join(unlabeled, preds)
    # labels from a separate map must cover exactly the same ids
    labels = {r["id"]: r["label"] for r in records}
    assert io.join(unlabeled, preds, labels).labels.tolist() == [0, 1, 0, 1]
    labels.pop(records[0]["id"])
    with pytest.raises(io.DataError, match="labels"):
        io.join(unlabeled, preds, labels)


def test_id_list_formats(tmp_path):
    (tmp_path / "ids.txt").write_text("a\n\nb\n", encoding="utf-8")
    (tmp_path / "ids.jsonl").write_text('{"id": "a"}\n{"id": "c"}\n', encoding="utf-8")
    assert io.load_id_list(tmp_path / "ids.txt") == {"a", "b"}
    assert io.load_id_list(tmp_path / "ids.jsonl") == {"a", "c"}


def test_sha256_is_the_file_content_hash(tmp_path):
    (tmp_path / "f").write_bytes(b"abc")
    assert io.sha256_file(tmp_path / "f") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

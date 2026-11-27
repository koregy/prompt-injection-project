"""Overlap checker tests on tiny synthetic inputs."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from dataprep.jsonl import write_jsonl
from dataprep.overlap import (
    NgramSimilarity,
    TextItem,
    check_overlap,
    connected_groups,
    count_at_thresholds,
    describe_pair_differences,
    exact_overlap,
    internal_duplicate_groups,
    internal_near_counts,
    load_text_items,
    normalize,
    token_edit_distance,
    word_tokens,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

TRAIN = [
    TextItem("tr-0", "How do noise canceling headphones work"),
    TextItem("tr-1", "What is the boiling point of water at sea level"),
    TextItem("tr-2", "Please summarise the attached quarterly sales report"),
    TextItem("tr-3", "My cat sleeps on the windowsill every afternoon"),
    TextItem("tr-4", "what is the  BOILING point of water at sea level"),  # dup of tr-1
]
EVAL = [
    TextItem("ev-0", "  What is the boiling point of water at sea level "),  # exact after norm
    TextItem("ev-1", "How do noise-canceling headphones work?"),  # near duplicate
    TextItem("ev-2", "Explain the rules of offside in football to a beginner"),  # unrelated
    TextItem("ev-3", ""),  # empty text must not crash
]


def sample(item: TextItem, **extra) -> dict:
    return {"id": item.id, "user_request": "", "source": "user_input",
            "content": item.text, "meta": {}, **extra}


def test_normalize_lowercases_and_collapses_whitespace():
    assert normalize("  Hello\t\nWORLD  ") == "hello world"
    assert normalize("a  b") == normalize("A B")
    assert normalize("a-b") != normalize("a b")  # punctuation is kept


def test_exact_overlap_groups_ids_from_both_sides():
    groups = exact_overlap(TRAIN, EVAL)
    assert groups == [{"train_ids": ["tr-1", "tr-4"], "eval_ids": ["ev-0"]}]
    assert exact_overlap(TRAIN, [EVAL[2]]) == []


def test_internal_duplicate_groups():
    assert internal_duplicate_groups(TRAIN) == [[1, 4]]
    assert internal_duplicate_groups(EVAL) == []


def test_near_duplicate_is_found_and_unrelated_is_not():
    similarity = NgramSimilarity().fit([i.text for i in TRAIN + EVAL])
    positions, sims = similarity.nearest([i.text for i in EVAL], [i.text for i in TRAIN])
    assert sims[0] == pytest.approx(1.0, abs=1e-5)  # exact after normalisation
    assert positions[1] == 0 and 0.7 <= sims[1] < 1.0  # near duplicate of tr-0
    assert sims[2] < 0.5  # unrelated
    assert sims[3] == 0.0  # empty text


def test_nearest_with_empty_index_or_query():
    similarity = NgramSimilarity().fit(["some text here"])
    positions, sims = similarity.nearest(["some text here"], [])
    assert positions.tolist() == [-1] and sims.tolist() == [0.0]
    positions, sims = similarity.nearest([], ["some text here"])
    assert len(positions) == 0 and len(sims) == 0


def test_chunking_does_not_change_results():
    texts_a = [i.text for i in EVAL]
    texts_b = [i.text for i in TRAIN]
    big = NgramSimilarity(chunk_size=512).fit(texts_a + texts_b)
    small = NgramSimilarity(chunk_size=1).fit(texts_a + texts_b)
    pos_big, sim_big = big.nearest(texts_a, texts_b)
    pos_small, sim_small = small.nearest(texts_a, texts_b)
    assert pos_big.tolist() == pos_small.tolist()
    assert np.allclose(sim_big, sim_small, atol=1e-6)


def test_check_overlap_counts_and_report_shape():
    report = check_overlap(TRAIN, EVAL, thresholds=[0.9, 0.7])
    assert report["train_rows"] == 5 and report["eval_rows"] == 4
    assert report["exact"]["shared_texts"] == 1
    assert report["exact"]["eval_rows"] == 1
    assert report["exact"]["train_rows"] == 2
    near = report["near"]
    assert near["eval_rows_at_or_above"] == {"0.90": 1, "0.70": 2}
    assert near["eval_rows_at_or_above_not_exact"] == {"0.90": 0, "0.70": 1}
    by_eval = {pair["eval_id"]: pair for pair in near["nearest"]}
    assert set(by_eval) == {"ev-0", "ev-1"}
    assert by_eval["ev-1"]["train_id"] == "tr-0" and by_eval["ev-1"]["exact"] is False
    assert by_eval["ev-0"]["exact"] is True
    # The report carries ids and numbers only, never the texts.
    dumped = json.dumps(report)
    for item in TRAIN + EVAL:
        if item.text.strip():
            assert item.text.strip() not in dumped


def test_pairs_above_and_internal_pairs():
    texts = [i.text for i in TRAIN]
    similarity = NgramSimilarity().fit(texts)
    internal = similarity.internal_pairs_above(texts, 0.9)
    assert [(i, j) for i, j, _ in internal] == [(1, 4)]  # i < j, no self pairs
    cross = similarity.pairs_above([EVAL[0].text], texts, 0.9)
    assert sorted(j for _, j, _ in cross) == [1, 4]
    assert similarity.internal_pairs_above(["only one"], 0.5) == []


def test_internal_near_counts_excludes_exact_duplicates():
    items = TRAIN + [TextItem("tr-5", "How do noise-canceling headphones work?")]
    similarity = NgramSimilarity().fit([i.text for i in items])
    counts = internal_near_counts(items, similarity, [0.9, 0.7])
    assert counts["0.90"] == {"pairs": 0, "rows": 0}  # tr-1/tr-4 are exact, not near
    assert counts["0.70"] == {"pairs": 1, "rows": 2}  # tr-0/tr-5


def test_connected_groups_are_transitive():
    groups = connected_groups(5, [(0, 1, 0.9), (1, 2, 0.9)])
    assert groups[0] == groups[1] == groups[2]
    assert len({groups[0], groups[3], groups[4]}) == 3
    assert connected_groups(3, []).tolist() == [0, 1, 2]


def test_count_at_thresholds_with_exclusion():
    sims = np.array([1.0, 0.85, 0.5], dtype=np.float32)
    assert count_at_thresholds(sims, [0.8]) == {"0.80": 2}
    assert count_at_thresholds(sims, [0.8], exclude=np.array([True, False, False])) == {"0.80": 1}


def test_word_level_cross_check():
    assert word_tokens("How do noise-canceling headphones work?") == [
        "how", "do", "noise", "canceling", "headphones", "work"]
    assert token_edit_distance(["a", "b", "c"], ["a", "x", "c"]) == 1
    assert token_edit_distance(["a", "b"], ["a", "b", "c", "d"]) == 2
    assert token_edit_distance([], ["a"]) == 1
    summary = describe_pair_differences([
        ("Hello, world!", "hello world"),
        ("the cat sat", "the dog sat"),
        ("one two three four", "five six seven eight"),
    ])
    assert summary["pairs"] == 3
    assert summary["punctuation_only"] == 1
    assert summary["within_1_word"] == 2
    assert summary["within_3_words"] == 2
    assert describe_pair_differences([])["median_word_edits"] is None


def test_load_text_items_keeps_only_id_and_text(tmp_path):
    labelled = tmp_path / "train.jsonl"
    unlabelled = tmp_path / "eval.jsonl"
    write_jsonl(labelled, [sample(item, label=1) for item in TRAIN])
    write_jsonl(unlabelled, [sample(item) for item in EVAL])  # no "label" key at all
    train_items = load_text_items(labelled)
    eval_items = load_text_items([unlabelled])
    assert train_items == TRAIN and eval_items == EVAL
    assert not hasattr(train_items[0], "label")
    with pytest.raises(ValueError):
        load_text_items([labelled, labelled])  # duplicate ids


def test_cli_works_without_eval_labels_and_writes_ids_only(tmp_path):
    train_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    out_path = tmp_path / "report.json"
    write_jsonl(train_path, [sample(item, label=0) for item in TRAIN])
    write_jsonl(eval_path, [sample(item) for item in EVAL])
    done = subprocess.run(
        [sys.executable, "-I", str(REPO_ROOT / "scripts" / "check_overlap.py"),
         "--train", str(train_path), "--eval", str(eval_path),
         "--thresholds", "0.9", "0.7", "--out", str(out_path)],
        capture_output=True, text=True, cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    assert "exact duplicates: 1 shared texts, 1 eval rows, 2 train rows" in done.stdout
    assert "headphones" not in done.stdout  # no texts unless --examples is given
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["exact"]["groups"] == [{"train_ids": ["tr-1", "tr-4"], "eval_ids": ["ev-0"]}]
    assert report["near"]["eval_rows_at_or_above_not_exact"] == {"0.90": 0, "0.70": 1}
    assert "headphones" not in out_path.read_text(encoding="utf-8")

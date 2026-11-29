from dataprep import extended


def row(i, sample_type=None, base_id=None, label=0):
    meta = {}
    if sample_type:
        meta["sample_type"] = sample_type
    if base_id:
        meta["base_id"] = base_id
    return {"id": f"synth-train-{i}", "user_request": "", "source": "tool_output", "content": "x",
            "label": label, "meta": meta}


def test_without_contrast_removes_both_pair_members_and_keeps_order():
    rows = [
        row(0, "attack_insert", "b1", 1), row(1, "contrast_requested", "b1"), row(2, "twin", "b1"),
        row(3, "contrast_unrequested", "b1", 1), {"id": "slabs-train-0", "meta": {}, "label": 1},
        row(4, "hard_benign", "b2"),
    ]
    kept = extended.without_contrast(rows)
    assert [r["id"] for r in kept] == ["synth-train-0", "synth-train-2", "slabs-train-0", "synth-train-4"]
    assert not any(extended.is_contrast(r) for r in kept)
    assert extended.is_contrast(rows[1]) and extended.is_contrast(rows[3])


def test_cap_is_decided_before_the_contrast_rows_go():
    # b1 has a too-long attack row: the whole group goes, contrast members included.
    rows = [row(0, "attack_insert", "b1", 1), row(1, "contrast_requested", "b1"),
            row(2, "contrast_unrequested", "b1", 1), row(3, "twin", "b2"),
            row(4, "contrast_requested", "b3"), row(5, "contrast_unrequested", "b3", 1)]
    lengths = [5000, 10, 10, 10, 10, 10]
    kept, dropped = extended.capped(rows, lengths, 2048)
    assert dropped == ["synth-train-0", "synth-train-1", "synth-train-2"]
    assert [r["id"] for r in extended.without_contrast(kept)] == ["synth-train-3"]

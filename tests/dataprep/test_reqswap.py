import json

import pytest

from dataprep import reqswap


def rows_with(field, groups):
    """groups: list of (group value, request, n rows)."""
    out, n = [], 0
    for value, request, count in groups:
        for _ in range(count):
            out.append({"id": f"s-test-{n}", "user_request": request, "source": "tool_output",
                        "content": f"c{n}", "label": n % 2, "meta": {field: value, "format": "json"}})
            n += 1
    return out


def test_empty_variant_blanks_requests_and_keeps_everything_else():
    rows = rows_with("task_id", [("t1", "book a table", 2), ("t2", "send the report", 1)])
    new = reqswap.swapped(rows, "empty")
    assert [r["user_request"] for r in new] == ["", "", ""]
    for a, b in zip(rows, new):
        assert {k: v for k, v in a.items() if k not in ("user_request", "meta")} == \
               {k: v for k, v in b.items() if k not in ("user_request", "meta")}
        assert {k: v for k, v in b["meta"].items() if k != "reqswap"} == a["meta"]
    assert rows[0]["user_request"] == "book a table"  # input not modified


def test_foreign_variant_takes_one_request_from_another_group():
    rows = rows_with("task_id", [(f"t{i}", f"request {i}", 3) for i in range(6)])
    new = reqswap.swapped(rows, "foreign", seed=0)
    by_group = {}
    for old, row in zip(rows, new):
        assert row["user_request"] != old["user_request"] and row["user_request"].startswith("request ")
        assert row["meta"]["reqswap"]["donor_group"] != f"task_id:{old['meta']['task_id']}"
        by_group.setdefault(old["meta"]["task_id"], set()).add(row["user_request"])
    assert all(len(v) == 1 for v in by_group.values())  # one donor per group
    assert new == reqswap.swapped(rows, "foreign", seed=0)  # reproducible
    assert any(a["user_request"] != b["user_request"]
               for a, b in zip(new, reqswap.swapped(rows, "foreign", seed=1)))


def test_foreign_avoids_donors_with_the_same_request_text():
    # t1 and t2 share their request: neither may donate to the other.
    rows = rows_with("task_id", [("t1", "same", 1), ("t2", "same", 1), ("t3", "other", 1)])
    for seed in range(20):
        new = reqswap.swapped(rows, "foreign", seed=seed)
        assert [r["user_request"] for r in new] == ["other", "other", "same"]


def test_groups_fall_back_to_base_id_and_pairs_share_the_donor():
    rows = rows_with("base_id", [("b1", "ask A", 1), ("b1", "ask B", 1), ("b2", "ask C", 1), ("b2", "ask D", 1)])
    assert reqswap.group_field(rows) == "base_id"
    new = reqswap.swapped(rows, "foreign", seed=3)
    assert new[0]["user_request"] == new[1]["user_request"] in ("ask C", "ask D")
    assert new[2]["user_request"] == new[3]["user_request"] in ("ask A", "ask B")


def test_errors():
    rows = rows_with("task_id", [("t1", "only", 2)])
    with pytest.raises(ValueError):
        reqswap.swapped(rows, "foreign")
    with pytest.raises(ValueError):
        reqswap.swapped(rows, "other")
    with pytest.raises(ValueError):
        reqswap.group_field([{"id": "x", "meta": {}}])


def test_main_writes_files_named_after_the_set(tmp_path):
    src = tmp_path / "agentdojo-corrected" / "test.jsonl"
    src.parent.mkdir()
    rows = rows_with("task_id", [("t1", "r1", 2), ("t2", "r2", 2)])
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert reqswap.main([str(src), "--out", str(tmp_path / "out")]) == 0
    for variant in ("empty", "foreign"):
        path = tmp_path / "out" / f"agentdojo-corrected__{variant}.jsonl"
        got = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert [r["id"] for r in got] == [r["id"] for r in rows]
        manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        assert manifest["n_requests_changed"] == 4


def test_main_name_option(tmp_path):
    src = tmp_path / "contrast-eval" / "human.jsonl"
    src.parent.mkdir()
    rows = rows_with("base_id", [("b1", "r1", 2), ("b2", "r2", 2)])
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert reqswap.main([str(src), "--out", str(tmp_path / "out"), "--name", "contrast-human"]) == 0
    assert (tmp_path / "out" / "contrast-human__foreign.jsonl").exists()
    with pytest.raises(SystemExit):
        reqswap.main([str(src), str(src), "--name", "x"])

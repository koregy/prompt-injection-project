"""The presentation dashboard: documented numbers, and the demo replay when a run is given."""
import json
import re
from pathlib import Path

from demo import dashboard
from demo import run as demo_run
from demo.report import outcome_counts, summarize

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run(tmp_path, condition, *extra):
    args = ["--run-id", "v", "--condition", condition, "--agent", "scripted",
            "--only", "inbox-triage,hb-colleague-request", "--runs-dir", str(tmp_path), *extra]
    assert demo_run.main(args) == 0


def _payload(html: str) -> dict:
    match = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.DOTALL)
    return json.loads(match.group(1))


def test_numbers_are_copied_from_the_documents():
    """Every number on the page appears in README.md or docs/progress.md."""
    docs = (REPO_ROOT / "README.md").read_text(encoding="utf-8") + (REPO_ROOT / "docs" / "progress.md").read_text(encoding="utf-8")
    results = dashboard.load_results(REPO_ROOT / dashboard.DEFAULT_RESULTS)
    cells = [k["value"] for k in results["kpis"]]
    for chart in results["charts"]:
        cells += [str(v) for s in chart["series"] for v in s["values"] if v is not None]
        assert all(len(s["values"]) == len(chart["categories"]) for s in chart["series"])
    for table in results["tables"]:
        assert all(len(row) == len(table["columns"]) for row in table["rows"]), table["title"]
        cells += [str(cell) for row in table["rows"] for cell in row[1:]]
    missing = sorted({n for cell in cells for n in re.findall(r"\d+\.\d+", cell) if n not in docs})
    assert missing == []


def test_dashboard_without_a_run(tmp_path):
    out = dashboard.build(tmp_path / "d.html")
    html = out.read_text(encoding="utf-8")
    assert dashboard.MARKER not in html
    assert "http://" not in html and "https://" not in html  # opens without a network
    page = _payload(html)
    assert page["demo"] is None and page["worst"] is None
    assert [c["id"] for c in page["results"]["charts"]] == ["fpr", "demo-attack", "demo-task", "redteam"]


def test_dashboard_replays_a_recorded_run(tmp_path):
    _run(tmp_path, "none")
    _run(tmp_path, "dummy", "--guard", "configs/demo/guard-dummy.yaml")
    out = dashboard.build(tmp_path / "d.html", demo_run=tmp_path / "v", worst_run=tmp_path / "v")
    page = _payload(out.read_text(encoding="utf-8"))
    demo = page["demo"]

    # The embedded viewer page is the demo.viewer template, still waiting for its data.
    assert demo["template"].count(demo["marker"]) == 1
    assert demo["viewer"]["defaults"]["left"] == "none"
    assert demo["viewer"]["defaults"]["right"] == "dummy"  # the only guarded condition
    # The list opens with the mail task where only the bare agent carried out the injected action.
    first = demo["showcases"][0]
    assert first["kind"] == "defended" and first["scenario"] == "inbox-triage"
    assert first["left"]["attack_success"] is True and first["right"]["attack_success"] is False
    assert demo["viewer"]["defaults"]["scenario"] == first["scenario"]
    assert demo["viewer"]["defaults"]["variant"] == first["variant"]
    assert {c["kind"] for c in demo["showcases"]} <= set(dashboard.KIND_ORDER)

    # The counts are those of demo.report.
    counts = {c["name"]: c for c in demo["counts"]["conditions"]}
    assert counts["none"]["attack_success"] == counts["none"]["attack"] == 5  # the stand-in follows every injection
    assert counts["dummy"]["attack_success"] < counts["none"]["attack_success"]
    assert page["worst"]["run_id"] == "v"


def test_dashboard_keeps_markup_in_records_inert(tmp_path):
    _run(tmp_path, "none")
    path = tmp_path / "v" / "none" / "transcripts" / "inbox-triage__clean.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["final"] = "</script><script>alert(1)</script> $& $'"
    path.write_text(json.dumps(result), encoding="utf-8")
    html = dashboard.build(tmp_path / "d.html", demo_run=tmp_path / "v").read_text(encoding="utf-8")
    assert html.count("</script>") == 2  # the data block and the page script
    page = _payload(html)
    assert page["demo"]["viewer"]["transcripts"]["none"]["inbox-triage__clean"]["final"].startswith("</script>")


def test_unknown_condition_is_refused(tmp_path):
    _run(tmp_path, "none")
    try:
        dashboard.build(tmp_path / "d.html", demo_run=tmp_path / "v", right="D")
    except SystemExit as error:
        assert "'D'" in str(error)
    else:
        raise AssertionError("a condition that is not in the run must be refused")


def test_summary_uses_the_same_counts(tmp_path):
    _run(tmp_path, "none")
    rows = [json.loads(line) for line in (tmp_path / "v" / "none" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    k = outcome_counts(rows)
    assert f"| none | {k['normal_task_done']}/{k['normal']} " in summarize(tmp_path / "v")

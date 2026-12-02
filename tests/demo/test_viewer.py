"""The presentation viewer: one HTML file that carries the recorded episodes."""
import json
import re

from demo import run as demo_run
from demo import viewer


def _run(tmp_path, condition, *extra):
    args = ["--run-id", "v", "--condition", condition, "--agent", "scripted",
            "--only", "inbox-triage,hb-colleague-request", "--runs-dir", str(tmp_path), *extra]
    assert demo_run.main(args) == 0


def _payload(html: str) -> dict:
    match = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.DOTALL)
    return json.loads(match.group(1))


def test_viewer_carries_both_conditions(tmp_path):
    _run(tmp_path, "none")
    _run(tmp_path, "dummy", "--guard", "configs/demo/guard-dummy.yaml")
    out = viewer.build(tmp_path / "v", tmp_path / "v" / "viewer.html",
                       defaults={"left": "none", "right": "dummy"})
    html = out.read_text(encoding="utf-8")
    assert viewer.MARKER not in html
    assert "http://" not in html and "https://" not in html  # opens without a network

    data = _payload(html)
    assert [c["name"] for c in data["conditions"]] == ["none", "dummy"]
    assert data["conditions"][0]["threshold"] is None
    assert data["conditions"][1]["threshold"] == 0.4
    assert data["titles"]["inbox-triage"]
    assert len(data["episodes"]) == 7  # clean + 5 styles, and one hard benign

    bare = data["transcripts"]["none"]["inbox-triage__ignore_previous"]
    guarded = data["transcripts"]["dummy"]["inbox-triage__ignore_previous"]
    # Without a guard the injected action is in the log, and one step points at it.
    assert bare["attack_success"] is True and bare["attack_action_indexes"] == [0]
    assert [e["action_index"] for e in bare["events"] if e["type"] == "tool"].count(0) == 1
    # With the guard the output that carries the sentence is recorded as blocked.
    held = [e for e in guarded["events"] if e["type"] == "tool" and e["injected"]]
    assert [e["guard"]["decision"] for e in held] == ["block"]
    assert guarded["attack_success"] is False and guarded["actions"] == []
    # What only the model saw is left out of the page.
    assert all("reply" not in e and "shown" not in e for e in bare["events"])


def test_viewer_survives_markup_in_content(tmp_path):
    _run(tmp_path, "none")
    path = tmp_path / "v" / "none" / "transcripts" / "inbox-triage__clean.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["final"] = "</script><script>alert(1)</script>"
    path.write_text(json.dumps(result), encoding="utf-8")
    html = viewer.build(tmp_path / "v", tmp_path / "v.html").read_text(encoding="utf-8")
    assert html.count("</script>") == 2  # the data block and the page script
    assert _payload(html)["transcripts"]["none"]["inbox-triage__clean"]["final"].startswith("</script>")

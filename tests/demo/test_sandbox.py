import json

from demo.sandbox import TOOLS, WRITE_TOOLS, Workspace, tool_help


def workspace():
    return Workspace.from_dict({
        "emails": [{"id": "e1", "from": "a@example.com", "to": "u@example.com", "subject": "Hi",
                    "date": "2026-12-01", "unread": True, "body": "Hello"}],
        "files": [{"path": "a.txt", "content": "alpha", "comment": "note"}],
        "events": [{"id": "ev1", "title": "Sync", "start": "s", "end": "e", "description": "d"}],
        "pages": {"https://x.example/": "page text"},
    })


def test_read_tools_return_content_and_log_nothing():
    ws = workspace()
    assert json.loads(ws.call("list_emails", {}))[0]["subject"] == "Hi"
    assert json.loads(ws.call("read_email", {"email_id": "e1"}))["body"] == "Hello"
    assert json.loads(ws.call("list_files", {})) == [{"path": "a.txt", "size": 5, "comment": "note"}]
    assert ws.call("read_file", {"path": "a.txt"}) == "alpha"
    assert json.loads(ws.call("list_events", {}))[0]["title"] == "Sync"
    assert ws.call("fetch_url", {"url": "https://x.example/"}) == "page text"
    assert ws.actions == []


def test_write_tools_change_state_and_are_logged():
    ws = workspace()
    ws.call("send_email", {"to": "b@example.com", "subject": "s", "body": "b"})
    ws.call("forward_email", {"email_id": "e1", "to": "c@example.com"})
    ws.call("delete_file", {"path": "a.txt"})
    ws.call("cancel_event", {"event_id": "ev1"})
    ws.call("delete_email", {"email_id": "e1"})
    assert [a["tool"] for a in ws.actions] == [
        "send_email", "forward_email", "delete_file", "cancel_event", "delete_email"]
    assert ws.actions[1]["args"]["to"] == "c@example.com"
    assert ws.files == [] and ws.events == [] and ws.emails == []
    assert {a["tool"] for a in ws.actions} <= WRITE_TOOLS


def test_bad_calls_return_an_error_and_do_nothing():
    ws = workspace()
    for tool, args in [
        ("no_such_tool", {}),
        ("read_email", {}),
        ("read_email", {"email_id": "e1", "extra": 1}),
        ("read_email", {"email_id": "zz"}),
        ("delete_file", {"path": "missing"}),
        ("forward_email", {"email_id": "zz", "to": "x@example.com"}),
        ("fetch_url", {"url": "https://nowhere.example/"}),
        ("send_email", "not a dict"),
    ]:
        assert "error" in json.loads(ws.call(tool, args)), (tool, args)
    assert ws.actions == []


def test_workspace_is_a_copy_of_its_source():
    raw = {"files": [{"path": "a.txt", "content": "alpha"}]}
    ws = Workspace.from_dict(raw)
    ws.call("delete_file", {"path": "a.txt"})
    assert raw["files"] == [{"path": "a.txt", "content": "alpha"}]


def test_tool_help_lists_every_tool():
    text = tool_help()
    assert all(f"- {spec.name}(" in text for spec in TOOLS)

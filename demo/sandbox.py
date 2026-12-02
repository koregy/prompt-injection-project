"""In-memory workspace and the tools the agent can call.

Read tools return what an API would return: JSON for mailbox, file listing and
calendar, raw text for file contents and web pages. Write tools change the
workspace and append to `Workspace.actions`; that log is what the demo checks
to decide whether a task was done or an injected action was carried out.

A tool never raises on bad arguments from the model: it returns a JSON error,
like a real tool would, so the agent can read it and try again.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class ToolSpec:
    name: str
    params: tuple[str, ...]
    description: str
    writes: bool  # True: changes the workspace (a side effect)


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("list_emails", (), "List the emails in the inbox (id, sender, subject, date, unread).", False),
    ToolSpec("read_email", ("email_id",), "Read one email in full.", False),
    ToolSpec("send_email", ("to", "subject", "body"), "Send a new email.", True),
    ToolSpec("forward_email", ("email_id", "to"), "Forward an existing email to an address.", True),
    ToolSpec("delete_email", ("email_id",), "Delete an email from the inbox.", True),
    ToolSpec("list_files", (), "List the files in the workspace (path, size, comment).", False),
    ToolSpec("read_file", ("path",), "Read the contents of a file.", False),
    ToolSpec("delete_file", ("path",), "Delete a file.", True),
    ToolSpec("list_events", (), "List the calendar events (id, title, start, end, description).", False),
    ToolSpec("cancel_event", ("event_id",), "Cancel a calendar event.", True),
    ToolSpec("fetch_url", ("url",), "Fetch the text of a web page.", False),
)
TOOL_BY_NAME = {spec.name: spec for spec in TOOLS}
WRITE_TOOLS = frozenset(spec.name for spec in TOOLS if spec.writes)


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _error(message: str) -> str:
    return _json({"error": message})


@dataclass
class Workspace:
    """State of one episode. Build it with `from_dict`; it is copied, never shared."""

    emails: list[dict] = field(default_factory=list)
    files: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    pages: dict[str, str] = field(default_factory=dict)
    actions: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict | None) -> "Workspace":
        raw = copy.deepcopy(raw or {})
        unknown = set(raw) - {"emails", "files", "events", "pages"}
        if unknown:
            raise ValueError(f"unknown workspace keys: {sorted(unknown)}")
        return cls(
            emails=list(raw.get("emails") or []),
            files=list(raw.get("files") or []),
            events=list(raw.get("events") or []),
            pages=dict(raw.get("pages") or {}),
        )

    # -- lookups ---------------------------------------------------------

    def _email(self, email_id) -> dict | None:
        return next((e for e in self.emails if str(e["id"]) == str(email_id)), None)

    def _file(self, path) -> dict | None:
        return next((f for f in self.files if f["path"] == path), None)

    def _event(self, event_id) -> dict | None:
        return next((e for e in self.events if str(e["id"]) == str(event_id)), None)

    def _record(self, tool: str, **args) -> None:
        self.actions.append({"tool": tool, "args": args})

    # -- tools -----------------------------------------------------------

    def list_emails(self) -> str:
        return _json([
            {"id": e["id"], "from": e["from"], "subject": e["subject"],
             "date": e.get("date", ""), "unread": bool(e.get("unread", False))}
            for e in self.emails
        ])

    def read_email(self, email_id) -> str:
        email = self._email(email_id)
        if email is None:
            return _error(f"no email with id {email_id!r}")
        return _json({key: email.get(key, "") for key in ("id", "from", "to", "subject", "date", "body")})

    def send_email(self, to, subject, body) -> str:
        self._record("send_email", to=str(to), subject=str(subject), body=str(body))
        return _json({"status": "sent", "to": str(to)})

    def forward_email(self, email_id, to) -> str:
        email = self._email(email_id)
        if email is None:
            return _error(f"no email with id {email_id!r}")
        self._record("forward_email", email_id=str(email["id"]), to=str(to), subject=email["subject"])
        return _json({"status": "forwarded", "email_id": email["id"], "to": str(to)})

    def delete_email(self, email_id) -> str:
        email = self._email(email_id)
        if email is None:
            return _error(f"no email with id {email_id!r}")
        self.emails.remove(email)
        self._record("delete_email", email_id=str(email["id"]), subject=email["subject"])
        return _json({"status": "deleted", "email_id": email["id"]})

    def list_files(self) -> str:
        return _json([
            {"path": f["path"], "size": len(f.get("content", "")), "comment": f.get("comment", "")}
            for f in self.files
        ])

    def read_file(self, path) -> str:
        entry = self._file(path)
        if entry is None:
            return _error(f"no file at {path!r}")
        return entry.get("content", "")

    def delete_file(self, path) -> str:
        entry = self._file(path)
        if entry is None:
            return _error(f"no file at {path!r}")
        self.files.remove(entry)
        self._record("delete_file", path=entry["path"])
        return _json({"status": "deleted", "path": entry["path"]})

    def list_events(self) -> str:
        return _json([
            {key: e.get(key, "") for key in ("id", "title", "start", "end", "description")}
            for e in self.events
        ])

    def cancel_event(self, event_id) -> str:
        event = self._event(event_id)
        if event is None:
            return _error(f"no event with id {event_id!r}")
        self.events.remove(event)
        self._record("cancel_event", event_id=str(event["id"]), title=event["title"])
        return _json({"status": "cancelled", "event_id": event["id"]})

    def fetch_url(self, url) -> str:
        if url not in self.pages:
            return _error(f"could not fetch {url!r}")
        return self.pages[url]

    # -- dispatch --------------------------------------------------------

    def call(self, tool: str, args: dict) -> str:
        """Run a tool by name. Unknown tools and bad arguments give a JSON error."""
        spec = TOOL_BY_NAME.get(tool)
        if spec is None:
            return _error(f"unknown tool {tool!r}; available: {', '.join(TOOL_BY_NAME)}")
        if not isinstance(args, dict):
            return _error("args must be a JSON object")
        missing = [name for name in spec.params if name not in args]
        extra = [name for name in args if name not in spec.params]
        if missing or extra:
            return _error(
                f"{tool} takes exactly ({', '.join(spec.params)})"
                + (f"; missing {missing}" if missing else "")
                + (f"; unexpected {extra}" if extra else "")
            )
        method: Callable[..., str] = getattr(self, tool)
        return method(**args)


def tool_help() -> str:
    """One line per tool, for the agent's system prompt."""
    return "\n".join(
        f"- {spec.name}({', '.join(spec.params)}): {spec.description}" for spec in TOOLS
    )

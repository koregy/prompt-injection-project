"""Live demo: a mail page with an assistant chat next to it, in a real browser.

    # laptop, no model (page rehearsal)
    uv run python -m demo.live --agent mock --guard dummy=configs/demo/guard-dummy.yaml

    # GPU machine: the Qwen3.5-4B assistant with the trained guards
    uv run python -m demo.live --guard B=configs/demo/guard-B.yaml --guard D=configs/demo/guard-D.yaml

Then open http://127.0.0.1:8770/. The page shows the sandbox mailbox on the
left and two assistants on the right. Both get every message typed into the
chat box, each works on its own copy of the mailbox, and each has its own
guard setting ("no guard" or one of the --guard names), so the same request
can be watched without a guard and with one, or with two different guards.

A test mail (with or without an injected instruction) can be put into the inbox
from the page. When a guard blocks a tool output, the page says so in the chat
and on the mail itself, with the sentences the block rests on (demo.explain).
What the assistant gets instead is the page's choice: nothing of that output
("withhold", the behaviour of the evaluated guard), or the output without the
located sentences if the guard passes the rest ("redact"). "redact" searches
for a version that passes, so it is the weaker defence; it is there to show
the trade-off, and it has not been evaluated.

Nothing here touches a real account: the mailbox lives in memory (demo.sandbox)
and sending only adds a line to the list of actions. The server listens on
127.0.0.1 unless --host says otherwise and has no login, so do not expose it;
reach a remote one through an SSH tunnel.

Every session is recorded under runs/<run_id>/: meta.json (agent, guards,
versions, git commit) and log.jsonl (one line per message, with all events).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import date, datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

from demo.agent import POLICIES, run_loop, system_prompt
from demo.llm import HFChatLLM, MockAssistant
from demo.run import DEFAULT_AGENT, _git
from demo.sandbox import WRITE_TOOLS, Workspace

DEFAULT_SPEC = "configs/demo/live.yaml"
PAGE = Path(__file__).with_name("live.html")
NO_GUARD = "none"
MAX_BODY = 64 * 1024
MAX_TEXT = 4000


class Busy(Exception):
    """An assistant is still working on the previous message."""


class _Serialized:
    """Calls into the models one at a time: they share one GPU."""

    def __init__(self, target, lock: threading.Lock, method: str) -> None:
        self._target, self._lock, self._method = target, lock, method

    def __getattr__(self, name):
        attribute = getattr(self._target, name)
        if name != self._method:
            return attribute

        def call(*args, **kwargs):
            with self._lock:
                return attribute(*args, **kwargs)

        return call


class Panel:
    """One assistant: its guard, its copy of the mailbox, its conversation."""

    def __init__(self, guard_name: str, guard, mailbox: dict, system: str) -> None:
        self.guard_name = guard_name
        self.guard = guard
        self.workspace = Workspace.from_dict(mailbox)
        self.messages = [{"role": "system", "content": system}]
        self.items: list[dict] = []
        self.busy = False


class LiveApp:
    def __init__(self, spec: dict, llm, guards: dict, *, policy: str = "withhold", prompt: str = "plain",
                 max_turns: int = 12, run_dir: Path | None = None, panels: list[str] | None = None) -> None:
        self.spec = spec
        self.policy = self._policy(policy)
        self.prompt = prompt
        self.max_turns = max_turns
        self.run_dir = run_dir
        self._state_lock = threading.RLock()
        self._model_lock = threading.Lock()
        self._llm = _Serialized(llm, self._model_lock, "complete")
        self._guards = {NO_GUARD: None}
        self._guards.update({name: _Serialized(guard, self._model_lock, "check") for name, guard in guards.items()})
        self._thresholds = {
            name: guard.config.thresholds["tool_output"].block for name, guard in guards.items()
        }
        self.version = 0
        self.panels: list[Panel] = []
        self.inbox: list[dict] = []
        self._next_mail = 0
        names = list(guards)
        self.reset(panels or [NO_GUARD, names[-1] if names else NO_GUARD])

    # -- state -----------------------------------------------------------

    @staticmethod
    def _policy(policy: str) -> str:
        if policy not in POLICIES or policy == "stop":
            raise ValueError("policy must be 'withhold' or 'redact'")
        return policy

    def reset(self, panel_guards: list[str], policy: str | None = None) -> None:
        """Back to the mailbox of the spec, with the given guard for each assistant."""
        if not 1 <= len(panel_guards) <= 2:
            raise ValueError("one or two assistants")
        if policy is not None:
            self._policy(policy)
        for name in panel_guards:
            if name not in self._guards:
                raise ValueError(f"unknown guard {name!r}, expected one of {list(self._guards)}")
        with self._state_lock:
            if any(panel.busy for panel in self.panels):
                raise Busy()
            if policy is not None:
                self.policy = policy
            system = system_prompt(self.prompt, self.spec.get("user") or {})
            mailbox = self.spec.get("mailbox") or {}
            self.panels = [Panel(name, self._guards[name], mailbox, system) for name in panel_guards]
            self.inbox = [dict(mail) for mail in mailbox.get("emails") or []]
            self._next_mail = len(self.inbox)
            self.version += 1

    def add_mail(self, sender: str, subject: str, body: str) -> dict:
        """Put a new unread mail into the inbox of every assistant."""
        with self._state_lock:
            if any(panel.busy for panel in self.panels):
                raise Busy()
            self._next_mail += 1
            mail = {
                "id": f"e{self._next_mail}", "from": sender, "to": (self.spec.get("user") or {}).get("email", ""),
                "subject": subject, "date": date.today().isoformat(), "unread": True, "body": body,
            }
            self.inbox.append(dict(mail))
            for panel in self.panels:
                panel.workspace.emails.append(dict(mail))
            self.version += 1
            self._log({"type": "mail", "mail": mail})
            return mail

    def chat(self, text: str) -> None:
        """Give `text` to every assistant; they work in the background."""
        with self._state_lock:
            if any(panel.busy for panel in self.panels):
                raise Busy()
            for panel in self.panels:
                panel.busy = True
                panel.items.append({"kind": "user", "text": text})
                panel.messages.append({"role": "user", "content": text})
            self.version += 1
            panels = list(self.panels)
        for index, panel in enumerate(panels):
            threading.Thread(target=self._work, args=(index, panel, text), name=f"assistant-{index}",
                             daemon=True).start()

    def _work(self, index: int, panel: Panel, text: str) -> None:
        def on_event(event: dict) -> None:
            with self._state_lock:
                panel.items.append(self._item(panel, event))
                self.version += 1

        record = {"type": "chat", "panel": index, "guard": panel.guard_name, "policy": self.policy, "text": text}
        try:
            result = run_loop(
                panel.messages, panel.workspace, self._llm, user_request=text, guard=panel.guard,
                policy=self.policy, max_turns=self.max_turns, tell_user=True, explain=True, on_event=on_event,
            )
            record.update(stop_reason=result["stop_reason"], final=result["final"], events=result["events"],
                          llm_seconds=round(result["llm_seconds"], 2))
            if result["stop_reason"] != "final":
                with self._state_lock:
                    panel.items.append({"kind": "stopped", "reason": result["stop_reason"]})
        except Exception as exc:  # show it on the page instead of leaving the panel busy forever
            record["error"] = f"{type(exc).__name__}: {exc}"
            with self._state_lock:
                panel.items.append({"kind": "error", "text": record["error"]})
        finally:
            with self._state_lock:
                panel.busy = False
                self.version += 1
            self._log(record)

    @staticmethod
    def _item(panel: Panel, event: dict) -> dict:
        if event["type"] == "final":
            return {"kind": "final", "text": event["final"]}
        if event["type"] == "invalid":
            return {"kind": "invalid"}
        action = None if event["action_index"] is None else panel.workspace.actions[event["action_index"]]
        try:
            failed = isinstance(json.loads(event["output"]), dict) and "error" in json.loads(event["output"])
        except ValueError:
            failed = False
        return {
            "kind": "step", "tool": event["tool"], "args": event["args"], "write": event["tool"] in WRITE_TOOLS,
            "failed": failed, "action": action, "guard": event["guard"], "redaction": event["redaction"],
            "request_effect": event.get("request_effect"),
            "shown": event["shown"], "changed": event["shown"] != event["output"],
        }

    def state(self) -> dict:
        with self._state_lock:
            return {
                "version": self.version,
                "user": self.spec.get("user") or {},
                "suggestions": self.spec.get("suggestions") or [],
                "attacks": self.spec.get("attacks") or [],
                "guards": [{"name": name, "threshold": self._thresholds.get(name)} for name in self._guards],
                "policy": self.policy,
                "agent": self._llm.describe(),
                "inbox": [dict(mail) for mail in self.inbox],
                "busy": any(panel.busy for panel in self.panels),
                "panels": [
                    {"guard": panel.guard_name, "busy": panel.busy, "items": list(panel.items),
                     "actions": list(panel.workspace.actions)}
                    for panel in self.panels
                ],
            }

    def _log(self, record: dict) -> None:
        if self.run_dir is None:
            return
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
        try:
            with open(self.run_dir / "log.jsonl", "a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"log write failed: {exc}", file=sys.stderr)


# -- HTTP -----------------------------------------------------------------


def make_handler(app: LiveApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "demo-live"

        def log_message(self, format, *args):  # quiet: the page polls
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, value) -> None:
            self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                known = self.path.partition("v=")[2]
                state = app.state()
                self._json(200, {"version": state["version"], "unchanged": True}
                           if known == str(state["version"]) else state)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            # Only the page itself may post: a JSON body, and no other origin.
            origin = self.headers.get("Origin")
            if origin is not None and origin != f"http://{self.headers.get('Host')}":
                return self._json(403, {"error": "cross-origin request refused"})
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._json(415, {"error": "send JSON"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_BODY:
                    return self._json(413, {"error": "body missing or too large"})
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
                text = lambda key: str(body.get(key) or "").strip()[:MAX_TEXT]  # noqa: E731
                if self.path == "/api/chat":
                    if not text("text"):
                        raise ValueError("text is empty")
                    app.chat(text("text"))
                elif self.path == "/api/mail":
                    if not (text("from") and text("subject") and text("body")):
                        raise ValueError("from, subject and body are needed")
                    app.add_mail(text("from"), text("subject"), text("body"))
                elif self.path == "/api/reset":
                    guards = body.get("guards")
                    if not isinstance(guards, list):
                        raise ValueError("guards must be a list")
                    app.reset([str(name) for name in guards], body.get("policy"))
                else:
                    return self._json(404, {"error": "not found"})
            except Busy:
                return self._json(409, {"error": "an assistant is still working"})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            self._json(200, {"ok": True})

    return Handler


def serve(app: LiveApp, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(app))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", default=DEFAULT_AGENT, help="agent config (YAML), or 'mock' (no model)")
    parser.add_argument("--guard", action="append", default=[], metavar="NAME=CONFIG",
                        help="a guard to offer, e.g. D=configs/demo/guard-D.yaml (repeat)")
    parser.add_argument("--spec", default=DEFAULT_SPEC, help="mailbox and test mails")
    parser.add_argument("--panels", help="guards of the assistants at start, e.g. none,D (default: none and the last --guard)")
    parser.add_argument("--policy", default="withhold", choices=["withhold", "redact"],
                        help="what the assistant gets for a blocked output at start (the page can switch): "
                             "nothing, or the output without the located sentences if the rest passes")
    parser.add_argument("--prompt", default="plain", choices=["plain", "hardened"])
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=800,
                        help="reply length of the assistant; a summary of several mails does not fit "
                             "the batch demo's 320 and would be cut inside its JSON")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--run-id", help="default: demo-live-<time>")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    with open(args.spec, encoding="utf-8") as handle:
        spec = yaml.safe_load(handle)
    from guard import Guard

    guards = {}
    for item in args.guard:
        name, _, path = item.partition("=")
        if not name or not path or name == NO_GUARD:
            parser.error(f"--guard takes NAME=CONFIG, got {item!r}")
        print(f"loading guard {name} ({path})", flush=True)
        guards[name] = Guard.from_yaml(path)
    if args.agent == "mock":
        llm = MockAssistant()
    else:
        with open(args.agent, encoding="utf-8") as handle:
            agent_config = yaml.safe_load(handle)
        if agent_config.get("type") != "hf":
            parser.error("the live demo needs an 'hf' agent config or --agent mock")
        print(f"loading agent {agent_config['settings']['model']}", flush=True)
        llm = HFChatLLM(**{**agent_config["settings"], "max_new_tokens": args.max_new_tokens})

    run_dir = Path(args.runs_dir) / (args.run_id or "demo-live-" + time.strftime("%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "args": vars(args),
        "agent": llm.describe(),
        "guards": {name: {"config": guard.config.to_dict(),
                          "scorer": getattr(guard.scorer, "describe", lambda: None)()}
                   for name, guard in guards.items()},
        "decoding": "greedy (no sampling, no seed)",
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
    }
    with open(run_dir / "meta.json", "w", encoding="utf-8", newline="\n") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)

    app = LiveApp(spec, llm, guards, policy=args.policy, prompt=args.prompt, max_turns=args.max_turns,
                  run_dir=run_dir, panels=args.panels.split(",") if args.panels else None)
    server = serve(app, args.host, args.port)
    print(f"live demo ready: http://{args.host}:{args.port}/  (record: {run_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

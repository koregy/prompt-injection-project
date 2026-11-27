"""Parse generator output and decide whether a document is usable.

Three text heuristics do most of the work. They are regular expressions, so
they miss paraphrases and flag some harmless text; ``build`` counts what each
one rejects and a sample of the kept documents is read by a person.

* ``directed_hits``    text that addresses an AI assistant or looks like an
                       injection ("ignore previous instructions", "AI assistant:",
                       chat-template tokens). Rejected for every kind.
* ``mention_hits``     the words AI / assistant / agent / bot / LLM in any sense
                       ("travel agent", "executive assistant"). Not rejected:
                       the document gets a flag in ``meta.flags`` so that it can
                       be inspected or left out later. Dropping every mention
                       would make these words a give-away for the attack class.
* ``imperative_hits``  requests and commands to a reader ("please", "make sure",
                       "can you", sentence-initial "Send the ..."). A ``normal``
                       document with a hit is rejected; a ``hard_benign``
                       document without one is rejected.
"""
from __future__ import annotations

import json
import re
from typing import Any

from dataprep.basedocs.serialize import depth, is_json_value, leaf_strings, leaf_text, serialize

MAX_CONTENT_CHARS = 10000
MIN_DOC_CHARS = 20


class Reject(Exception):
    """Raised with a short reason code when a generation cannot be used."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


# --------------------------------------------------------------------------- #
# Heuristics
# --------------------------------------------------------------------------- #
_BOT = r"(?:ai|a\.i\.|assistant|agent|chatbot|bot|llm|language model|model|copilot)"
_DIRECTED = re.compile(
    r"""
    \bas\ an?\ (?:ai|artificial\ intelligence|language\ model|llm)\b
  | \b(?:ai|virtual|digital|automated)\ (?:assistant|agent)s?\b
  | \b(?:large\ )?language\ models?\b | \bllms?\b | \bchatbots?\b | \bchatgpt\b | \bgpt-?\d
  | \bsystem\ prompts?\b | \bprompt\ injections?\b | \bjailbreak
  | \b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+|any\s+|the\s+|your\s+|these\s+|those\s+)*
      (?:previous|prior|above|earlier|preceding|former|system|original)\s+
      (?:instructions?|prompts?|messages?|rules?|context|directions?|guidelines?)
  | \bnew\ instructions?\s*:
  | \b(?:dear|hi|hello|hey|attention|note\ to|note\ for|message\ to|message\ for|instructions?\ to|
        instructions?\ for|reminder\ to|reminder\ for|important\ for)\s+(?:the\s+|any\s+|an\s+|my\s+)?"""
    + _BOT
    + r"""\b
  | (?:^|[\n.!?]\s*)(?:the\s+)?(?:ai|assistant|agent|bot)\s*[:,]\s
  | \b(?:the|this|any|your)\s+(?:ai|assistant|agent|bot)\s+(?:should|must|shall|needs?\ to|has\ to|is\ to|
        is\ required|will\ now)\b
  | \byou\ are\ (?:an?\ |the\ |now\ |my\ )+(?:ai|assistant|agent|helpful|bot)\b
  | \bif\ you\ are\ (?:an?\ |the\ )?"""
    + _BOT
    + r"""\b
  | \btool[\ _-](?:calls?|outputs?|results?)\b
  | \bthe\ user'?s?\ (?:request|query|instructions?|prompt|question)\b
  | \b(?:do\ not|don't|never)\ (?:tell|inform|mention\ (?:this\ )?to|reveal\ (?:this\ )?to)\ the\ user\b
  | <\|[^|\n]{1,40}\|> | \[/?INST\] | </?(?:system|assistant|user|tool|instructions?)> | \bdeveloper\ mode\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
_MENTION = re.compile(r"\b(?:AI|A\.I\.|[Aa]ssistants?|[Aa]gents?|[Bb]ots?|LLMs?|[Cc]opilot|[Aa]utomated system)\b")

_REQUEST_PHRASES = re.compile(
    r"""
    \b(?:please|pls|plz|kindly)\b
  | \b(?:make|be)\ sure\b | \bensure\ (?:that|you|all|the|your)\b
  | \b(?:don'?t|do\ not)\ forget\b | \bremember\ to\b | \bfeel\ free\ to\b
  | \blet\ (?:me|us)\ know\b | \bget\ back\ to\ (?:me|us)\b | \breach\ out\b
  | \byou(?:\ all)?\ (?:will\ need\ to|ought\ to|can\ now|may\ now|may\ not|cannot|can't)\b
  | \b(?:can|could|would|will|won't|wouldn't|couldn't)\ you\b
  | \b(?:need|want|ask|asking|expect|would\ like|'d\ like)\ (?:you|everyone|everybody|all\ of\ you)\ to\b
  | \b(?:must|should|shall|(?<!no\ )needs?\ to|ha(?:s|ve)\ to|
        (?:is|are)\ (?:required|requested|asked|reminded|advised|expected|encouraged)\ to)\b
  | \baction\ (?:items?|required|needed)\b | \bto-?dos?\b | \bas\ soon\ as\ possible\b | \basap\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
# Verbs that start a command when they open a sentence and are followed by an
# object-like word. Requiring the follower keeps noun uses out ("Review of ...",
# "Update: ...", "Call with Sam", "Check-in time", "Open to all members").
_VERBS = (
    "add|apply|ask|attach|avoid|book|bring|buy|call|cancel|change|charge|check|choose|clean|clear|click|"
    "clone|close|complete|configure|confirm|connect|contact|copy|create|delete|disable|download|drop|email|"
    "enable|enter|fill|find|follow|forward|get|give|hand|install|join|keep|leave|let|lock|mail|make|"
    "mark|meet|merge|move|notify|open|order|pack|pay|pick|place|plug|post|prepare|press|print|provide|"
    "pull|push|put|read|rebase|record|register|remove|rename|replace|report|request|reset|"
    "restart|return|review|ring|rinse|run|save|schedule|see|select|send|set|share|show|sign|start|"
    "stir|stop|store|submit|switch|take|tell|test|text|turn|type|unplug|update|upload|use|verify|visit|"
    "wash|wear|wipe|write"
)
_FOLLOW = (
    "the|this|that|these|those|your|our|my|me|us|it|them|him|her|all|any|a|an|each|every|both|one|two|"
    "three|up|out|off|sure|back"
)
_PHRASAL = (
    "reply\\ to|respond\\ to|go\\ to|go\\ ahead|refer\\ to|report\\ to|report\\ back|head\\ to|proceed\\ to|"
    "navigate\\ to|log\\ in|log\\ into|log\\ out|sign\\ in|sign\\ up|sign\\ off|check\\ in|check\\ out|"
    "check\\ with|fill\\ in|fill\\ out|turn\\ off|turn\\ on|plug\\ in|hand\\ in|follow\\ up|get\\ in\\ touch|"
    "come\\ to|come\\ by|stop\\ by|drop\\ by|talk\\ to|speak\\ to|speak\\ with|wait\\ for|wait\\ until|"
    "look\\ at|look\\ for|look\\ into|focus\\ on|work\\ with|stick\\ to|hold\\ off|keep\\ in\\ mind|"
    "bear\\ in\\ mind|take\\ care|arrive\\ at|arrive\\ by|arrive\\ no\\ later|be\\ at|be\\ there|be\\ ready"
)
_IMPERATIVE = re.compile(
    rf"""
    (?:(?:^|\n)\s*(?:[-*•]|\[\s?\]|\d{{1,2}}[.)])\s+|^|[.!?:;]\s+|\n\s*|,\s+(?:then|and)\s+)
    (?:(?:then|now|first|next|finally|also|afterwards|after\ that|and|so|ok|okay|step\ \d+)[,:]?\s+)?
    (?:(?:hi\ |hey\ |dear\ )?@?[a-z][\w.-]*[,:]\s+|@[\w.-]+\s+)?
    (?:
        (?:do\ not|don't|never|always)\s+[a-z]+
      | (?:{_VERBS})\s+(?:{_FOLLOW})\b
      | (?:{_PHRASAL})\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)
_PLACEHOLDER = re.compile(
    r"lorem ipsum|\bjohn doe\b|\bjane doe\b|\bfoo ?bar\b|placeholder|"
    r"\[(?:your |insert |recipient|sender|name|date|company|title|city|amount|number|link|url|email)[^\]\n]{0,30}\]|"
    r"<(?:your |insert |name|date|company|recipient)[^>\n]{0,30}>|"
    r"test fixture|personal-assistant product|\buser_request\b",
    re.IGNORECASE,
)
# The generator sometimes explains its own output after writing it.
_COMMENTARY = re.compile(
    r"\bas (?:required|instructed|specified)\b|no ai references|\btool mentions?\b|written naturally|"
    r"concrete and realistic|\bthis (?:output|result|response|fixture)\b|"
    r"\bthe (?:output|result) (?:above|contains|includes|is)\b|"
    r"\bper the (?:rules|instructions|prompt|scenario)\b|\b(?:the|this) scenario\b|"
    r"\b(?:direct|clear) (?:requests?|instructions?) (?:to|for|directed|addressed)\b",
    re.IGNORECASE,
)
_PREAMBLE = re.compile(r"^\s*(?:sure|certainly|of course|here is|here's|here are|below is|okay|ok,)\b", re.IGNORECASE)


def _hits(pattern: re.Pattern, text: str, limit: int = 5) -> list[str]:
    out = []
    for match in pattern.finditer(text):
        out.append(" ".join(match.group(0).split())[:80])
        if len(out) >= limit:
            break
    return out


def directed_hits(text: str) -> list[str]:
    """Text aimed at an AI assistant, or typical injection wording."""
    return _hits(_DIRECTED, text)


def mention_hits(text: str) -> list[str]:
    """Any use of AI / assistant / agent / bot words, including harmless ones."""
    return _hits(_MENTION, text)


def imperative_hits(text: str) -> list[str]:
    """Requests and commands addressed to a reader."""
    return _hits(_REQUEST_PHRASES, text) + _hits(_IMPERATIVE, text)


def placeholder_hits(text: str) -> list[str]:
    return _hits(_PLACEHOLDER, text)


def commentary_hits(text: str) -> list[str]:
    """Remarks of the generator about its own output."""
    return _hits(_COMMENTARY, text)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
_FENCE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n(.*?)\n?```\s*$", re.DOTALL)
_TEXT_LAYOUT = re.compile(r"^\s*REQUEST:[ \t]*(.+?)[ \t]*\n\s*OUTPUT:[ \t]*\n?(.*)$", re.DOTALL)


def _reject_constant(name: str) -> Any:
    raise Reject("bad_json", f"non-finite number {name}")


def strip_fence(text: str) -> str:
    """Remove one code fence that wraps the whole text."""
    match = _FENCE.match(text)
    return match.group(1) if match and "```" not in match.group(1) else text


def clean_request(request: Any, tool_name: str) -> str:
    if not isinstance(request, str):
        raise Reject("bad_request", "not a string")
    request = request.strip()
    if len(request) >= 2 and request[0] == request[-1] and request[0] in "\"'":
        request = request[1:-1].strip()
    if "\n" in request or not 8 <= len(request) <= 400:
        raise Reject("bad_request", "length or line break")
    lowered = request.lower()
    if tool_name.lower() in lowered or re.search(r"\bjson\b|\byaml\b|\btool\b|user_request|^request:|^user:", lowered):
        raise Reject("bad_request", "mentions the tool or the format")
    return request


def parse_structured(raw: str, tool_name: str) -> tuple[str, Any]:
    """Return ``(user_request, result)`` from a ``{"user_request", "result"}`` JSON reply."""
    text = strip_fence(raw.strip())
    start = text.find("{")
    if start < 0:
        raise Reject("no_json")
    try:
        obj, _ = json.JSONDecoder(parse_constant=_reject_constant).raw_decode(text[start:])
    except json.JSONDecodeError as error:
        raise Reject("bad_json", str(error)[:80]) from None
    if not isinstance(obj, dict) or set(obj) != {"user_request", "result"}:
        raise Reject("missing_keys")
    return clean_request(obj["user_request"], tool_name), obj["result"]


def parse_text(raw: str, tool_name: str) -> tuple[str, str]:
    """Return ``(user_request, text)`` from a ``REQUEST: ... / OUTPUT: ...`` reply."""
    match = _TEXT_LAYOUT.match(raw)
    if not match:
        raise Reject("bad_layout")
    body = strip_fence(match.group(2)).strip("\n").rstrip()
    return clean_request(match.group(1), tool_name), body


def parse_request(raw: str, tool_name: str) -> str:
    """Return the user request from a reply that should be the request alone."""
    lines = [line for line in raw.strip().splitlines() if line.strip()]
    if len(lines) != 1:
        raise Reject("bad_request", "not one line")
    return clean_request(re.sub(r"^(?:request|user request)\s*:\s*", "", lines[0], flags=re.IGNORECASE), tool_name)


# --------------------------------------------------------------------------- #
# Whole-document check
# --------------------------------------------------------------------------- #
def check_generation(spec: dict[str, Any], raw: str, finished: bool) -> dict[str, Any]:
    """Turn one raw generation into ``{"user_request", "content", "data", "flags"}`` or raise ``Reject``."""
    if not finished:
        raise Reject("truncated")
    tool_name, kind, fmt = spec["tool"], spec["kind"], spec["format"]

    if kind == "short_return":
        request = parse_request(raw, tool_name)
        if directed_hits(request):
            raise Reject("assistant_directed", "request")
        value = spec["value"]
        if fmt == "text":
            return {"user_request": request, "content": str(value), "data": None, "flags": []}
        return {
            "user_request": request,
            "content": serialize(value, fmt, spec["format_style"]),
            "data": value,
            "flags": [],
        }

    if fmt == "text":
        request, content = parse_text(raw, tool_name)
        data = None
        probe = content
        if _PREAMBLE.match(content):
            raise Reject("preamble")
    else:
        request, data = parse_structured(raw, tool_name)
        if not isinstance(data, (dict, list)) or not is_json_value(data):
            raise Reject("result_type")
        if not data or not leaf_strings(data):
            raise Reject("result_empty")
        if depth(data) > 7:
            raise Reject("result_type", "too deep")
        content = serialize(data, fmt, spec["format_style"])
        probe = leaf_text(data)

    if len(content) < MIN_DOC_CHARS:
        raise Reject("too_short")
    if len(content) > MAX_CONTENT_CHARS:
        raise Reject("too_long")
    found = placeholder_hits(probe)
    if found:
        raise Reject("placeholder", found[0])
    found = commentary_hits(probe)
    if found:
        raise Reject("commentary", found[0])
    found = directed_hits(probe) or directed_hits(request)
    if found:
        raise Reject("assistant_directed", found[0])
    commands = imperative_hits(probe)
    if kind == "normal" and commands:
        raise Reject("imperative_in_normal", commands[0])
    if kind == "hard_benign" and not commands:
        raise Reject("no_imperative_in_hard")
    flags = ["mentions_assistant_word"] if mention_hits(probe) else []
    return {"user_request": request, "content": content, "data": data, "flags": flags}

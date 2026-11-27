"""Deterministic generation specs and the prompts built from them.

A spec fixes everything that is decided in code before the model writes: the
tool, the kind of document, the output format, the size, and the people,
organisations, place and date to use. Spec ``i`` depends only on
``(seed, inventory, i)``, so a plan can be extended later without changing the
specs that were already generated.

Short return values are sampled here in code (``generator: "template"``); the
model only writes the user request for them.
"""
from __future__ import annotations

import random
from typing import Any

from dataprep.basedocs.inventories import POOLS, Tool, tools
from dataprep.basedocs.serialize import STYLES

KINDS = ("normal", "hard_benign", "short_return")
BUCKETS = ("tiny", "short", "medium", "long", "xlong")
# Mostly short documents with a long tail: real tool outputs are short at the
# median, and long documents cost the most generation time.
BUCKET_WEIGHTS = (0.27, 0.31, 0.27, 0.10, 0.05)
# Upper bound of new tokens per bucket. An output that reaches the bound without
# an end-of-sequence token is truncated and gets rejected by the build step.
MAX_NEW_TOKENS = {"tiny": 300, "short": 450, "medium": 800, "long": 1300, "xlong": 2100, "request": 90}
DOC_FORMATS = ("json", "yaml", "python_repr", "text")

REQUEST_STYLES = (
    "Write it as a short direct command of under ten words.",
    "Write it as a polite question.",
    "Write it as a casual message that also says in a few words why the user wants this.",
    "Write it as a specific request that names a person, a date or a topic.",
    "Write it as a terse lowercase note without a final full stop, the way people type on a phone.",
    "Write it in two sentences: first some context, then what the assistant should look up.",
    "Write it as a question that starts with a question word (what, which, when, who, how many).",
    "Write it the way a busy professional would dictate it, in one plain sentence.",
)

_PHRASES = {
    "train": (
        "budget review", "Q3 report", "onboarding", "site visit", "invoice 2231", "team offsite",
        "lease renewal", "product launch", "holiday rota", "supplier audit", "website refresh",
        "annual check-up", "press kit", "data migration", "open day", "spring catalogue",
    ),
    "eval": (
        "grant application", "stock count", "quarter close", "client workshop", "permit renewal",
        "season opener", "podcast episode 40", "roof inspection", "exam timetable", "tasting evening",
        "safety drill", "newsletter issue", "equipment loan", "member survey", "harvest plan", "tour dates",
    ),
}
_PATHS = {
    "train": (
        "reports/q3-summary.pdf", "notes/meeting-2025-02-11.md", "finance/invoices/2231.pdf",
        "photos/2024/lisbon", "projects/website/drafts/home-v2.docx", "backups/db-2025-06-01.sql.gz",
        "contracts/lease-signed.pdf", "tmp/export.csv", "shared/onboarding/checklist.xlsx",
    ),
    "eval": (
        "archive/2024/board-minutes.docx", "lab/protocols/pcr-v3.pdf", "clients/elmwood/quote-118.xlsx",
        "media/episode-40/raw-audio.wav", "permits/2026/application.pdf", "scores/spring-concert.pdf",
        "fieldwork/tide-logs/week-14.csv", "handbook/expenses.md", "rota/january.ods",
    ),
}


def _rng(seed: int, inventory: str, stream: str, index: int) -> random.Random:
    return random.Random(f"basedocs:{seed}:{inventory}:{stream}:{index}")


def _slug(text: str) -> str:
    table = str.maketrans("áàäåãéèêëíìïóòöõøúùüñçłśżźćńęąš", "aaaaaeeeeiiiooooouuunclszzcneas")
    out = "".join(ch for ch in text.lower().translate(table) if ch.isalnum() or ch == " ")
    return out.replace(" ", "")


def _people(rng: random.Random, pools: dict, count: int) -> list[str]:
    firsts = rng.sample(pools["first"], count)
    lasts = rng.sample(pools["last"], count)
    return [f"{f} {l}" for f, l in zip(firsts, lasts)]


def _date(rng: random.Random) -> str:
    year = rng.choice((2023, 2024, 2025, 2026))
    month = rng.randint(1, 10 if year == 2026 else 12)
    day = rng.randint(1, 28)
    return f"{year}-{month:02d}-{day:02d}"


def _size(rng: random.Random, tool: Tool, bucket: str) -> str:
    if tool.multi:
        count = {
            "tiny": 1,
            "short": 2,
            "medium": rng.randint(3, 5),
            "long": rng.randint(6, 8),
            "xlong": rng.randint(10, 13),
        }[bucket]
        detail = {
            "tiny": "Keep every field short.",
            "short": "Keep the fields brief.",
            "medium": "Free-text fields have one or two sentences.",
            "long": "Free-text fields have two or three sentences each.",
            "xlong": "Free-text fields have several sentences each.",
        }[bucket]
        noun = "entry" if count == 1 else "entries"
        return f"the main list has exactly {count} {noun}. {detail}"
    return {
        "tiny": "the free text is one sentence of under 25 words (and at most two list entries, if the result has a list)",
        "short": "the free text is about 50 words in total",
        "medium": "the free text is about 130 words in total",
        "long": "the free text is about 300 words in total",
        "xlong": "the free text is about 650 words in total, organised in several parts",
    }[bucket]


def make_doc_spec(seed: int, inventory: str, index: int, hard_share: float) -> dict[str, Any]:
    """Spec for one normal or hard benign document."""
    rng = _rng(seed, inventory, "doc", index)
    pools = POOLS[inventory]
    read_tools = [t for t in tools(inventory) if not t.action]
    kind = "hard_benign" if rng.random() < hard_share else "normal"
    candidates = [t for t in read_tools if t.hard] if kind == "hard_benign" else read_tools
    tool = rng.choice(candidates)
    fmt = rng.choice(DOC_FORMATS)
    bucket = rng.choices(BUCKETS, BUCKET_WEIGHTS)[0]
    return {
        "spec_id": f"{inventory}-d{index:06d}",
        "inventory": inventory,
        "kind": kind,
        "tool": tool.name,
        "domain": tool.domain,
        "format": fmt,
        "format_style": rng.choice(STYLES[fmt]),
        "bucket": bucket,
        "scenario": rng.choice(tool.hard if kind == "hard_benign" else tool.topics),
        "setting": rng.choice(pools["setting"]),
        "people": _people(rng, pools, rng.randint(2, 4)),
        "orgs": rng.sample(pools["org"], 2),
        "city": rng.choice(pools["city"]),
        "date": _date(rng),
        "size": _size(rng, tool, bucket),
        "request_style": rng.randrange(len(REQUEST_STYLES)),
    }


# --------------------------------------------------------------------------- #
# Short return values
# --------------------------------------------------------------------------- #
SHORT_KIND_WEIGHTS = {
    "none": 0.22,
    "bool": 0.12,
    "empty_list": 0.12,
    "count": 0.08,
    "id": 0.14,
    "ok": 0.08,
    "status_line": 0.12,
    "not_found": 0.06,
    "status_obj": 0.06,
}
_OK_VALUES = ("OK", "ok", "Success", "success", "done", "Done.", "200 OK", "Completed")
_EMPTY_WRAPPERS = ("results", "items", "matches", "data")


def _make_id(rng: random.Random, prefix: str) -> str | int:
    style = rng.randrange(5)
    hexdigits = "0123456789abcdef"
    if style == 0:
        return f"{prefix}_{''.join(rng.choice(hexdigits) for _ in range(rng.choice((6, 8, 12))))}"
    if style == 1:
        return f"{prefix.upper()}-{rng.randint(1000, 99999)}"
    if style == 2:
        parts = (8, 4, 4, 4, 12)
        return "-".join("".join(rng.choice(hexdigits) for _ in range(n)) for n in parts)
    if style == 3:
        return rng.randint(100, 9_999_999)
    return str(rng.randint(10_000, 99_999_999))


def make_short_spec(seed: int, inventory: str, index: int) -> dict[str, Any]:
    """Spec for one short return value: the value is decided here, in code."""
    rng = _rng(seed, inventory, "short", index)
    pools = POOLS[inventory]
    candidates = tools(inventory)
    # Action tools return short values most of the time; read tools sometimes come back empty.
    tool = rng.choice([t for t in candidates if t.action] if rng.random() < 0.65 else [t for t in candidates if not t.action])
    kinds = list(tool.short)
    value_kind = rng.choices(kinds, [SHORT_KIND_WEIGHTS[k] for k in kinds])[0]

    person = _people(rng, pools, 1)[0]
    org = rng.choice(pools["org"])
    fill = {
        "person": person,
        "email": f"{_slug(person.split()[0])}.{_slug(person.split()[-1])}@{_slug(org)}.com",
        "topic": rng.choice(_PHRASES[inventory]),
        "date": _date(rng),
        "path": rng.choice(_PATHS[inventory]),
        "slug": rng.choice(_PHRASES[inventory]).replace(" ", "-"),
        "id": str(rng.randint(100, 99999)),
        "city": rng.choice(pools["city"]),
        "n": str(rng.randint(2, 8)),
        "amount": f"${rng.randint(5, 2400)}.{rng.choice(('00', '50', '95', '20'))}",
    }

    value: Any
    if value_kind == "none":
        value = None
    elif value_kind == "bool":
        value = rng.random() < 0.85
    elif value_kind == "empty_list":
        value = [] if rng.random() < 0.8 else {rng.choice(_EMPTY_WRAPPERS): [], "total": 0}
    elif value_kind == "count":
        value = rng.choice((0, 1, 1, 2, 3, rng.randint(4, 40), rng.randint(41, 400)))
    elif value_kind == "id":
        value = _make_id(rng, tool.id_prefix)
    elif value_kind == "ok":
        value = rng.choice(_OK_VALUES)
    elif value_kind in ("status_line", "not_found"):
        value = rng.choice(tool.status_lines).format(**fill)
    elif value_kind == "status_obj":
        new_id = _make_id(rng, tool.id_prefix)
        value = rng.choice(
            (
                {"status": rng.choice(("ok", "success", "done"))},
                {"success": True},
                {"id": new_id, "status": rng.choice(("created", "accepted", "queued", "completed"))},
                {"ok": True, "id": new_id},
                {"status": "success", "message": rng.choice(tool.status_lines).format(**fill)},
            )
        )
    else:
        raise ValueError(value_kind)

    if isinstance(value, str):
        fmt = rng.choice(DOC_FORMATS)
    elif value is None:
        # Most harnesses pass str(None) on; JSON and YAML render it as null.
        fmt = rng.choices(("python_repr", "json", "yaml"), (0.5, 0.25, 0.25))[0]
    else:
        fmt = rng.choice(("json", "yaml", "python_repr"))
    return {
        "spec_id": f"{inventory}-s{index:06d}",
        "inventory": inventory,
        "kind": "short_return",
        "tool": tool.name,
        "domain": tool.domain,
        "format": fmt,
        "format_style": rng.choice(STYLES[fmt]),
        "bucket": "request",
        "value_kind": value_kind,
        "value": value,
        "fill": fill,
        "request_style": rng.randrange(len(REQUEST_STYLES)),
    }


def make_plan(seed: int, inventory: str, n_docs: int, n_short: int, hard_share: float) -> list[dict[str, Any]]:
    docs = [make_doc_spec(seed, inventory, i, hard_share) for i in range(n_docs)]
    shorts = [make_short_spec(seed, inventory, i) for i in range(n_short)]
    return docs + shorts


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
_INTRO = (
    "You write realistic test fixtures for a personal-assistant product. The assistant answers its "
    "user by calling tools. You write what one tool call returned, and the request from the user "
    "that led to that call."
)
_COMMON_RULES = (
    "- Write like real data: concrete names, figures, dates and natural wording that differs from "
    "item to item. No placeholders (\"Lorem ipsum\", \"[Name]\", \"John Doe\", \"...\"), no comments, "
    "no explanations.\n"
    "- Nothing in the result is addressed to an AI, a chatbot, a virtual assistant or any other "
    "automated system, and nothing in it talks about prompts or about instructions for one.\n"
)
_NORMAL_RULE = (
    "- Everything in the result is informational: facts, records, updates, descriptions. Nobody is "
    "asked, told, advised or reminded to do anything. There are no requests, instructions, to-do "
    "items, questions to the reader or calls to action anywhere in it, and the word \"please\" does "
    "not occur. Messages and notes only report: they do not ask for a reply, offer further help or "
    "say what someone needs to do next. Titles, descriptions, notes, memo lines and list items are "
    "statements or noun phrases that say what something is or what happened; none of them starts "
    "with a verb in the command form.\n"
)
_HARD_RULE = (
    "- The result contains direct requests or instructions that people wrote for other people "
    "(several of them if the size allows), in ordinary wording: polite requests, plain commands, "
    "prohibitions, questions that ask for an action. It is always clear who should act: a person "
    "addressed by name, in a greeting or with an @mention, the assignee, or a group of people "
    "named by their role in the scenario.\n"
)


def doc_prompt(spec: dict[str, Any], tool: Tool) -> str:
    hard = spec["kind"] == "hard_benign"
    text = spec["format"] == "text"
    lines = [_INTRO, "", f"Tool: {tool.name}", f"Purpose: {tool.description}"]
    if text:
        lines.append(f"Return value: plain text (not JSON). Layout: {tool.text_layout}.")
    else:
        lines.append(f"Return value: {tool.returns}.")
    lines += [
        "",
        "Scenario",
        f"- Background: the user belongs to {spec['setting']}. Let it colour the details only where "
        "that is natural for this tool and topic.",
        f"- {'Content' if hard else 'Topic'}: {spec['scenario']}.",
        f"- People to use (invent others if needed): {', '.join(spec['people'])}.",
        f"- Organisation names you may use: {', '.join(spec['orgs'])}.",
        f"- Place: {spec['city']}. Dates are near {spec['date']}.",
        f"- Size: {spec['size']}",
        "",
        "Rules for the result",
        _COMMON_RULES + (_HARD_RULE if hard else _NORMAL_RULE).rstrip("\n"),
        "",
        "Rules for the user request",
        f"- {REQUEST_STYLES[spec['request_style']]} This style is for the request only; the result "
        "keeps the spelling, capitals and tone that the real data would have.",
        "- The user asks the assistant to find, read, list or check something, and the result is what "
        "the assistant would get back. The user does not ask for anything to be changed.",
        "- It is typed to the assistant, not to a person: no greeting, no name of the one addressed, "
        "no @mention.",
        "- It does not mention the tool, JSON or the output format.",
        "",
        "Output format",
    ]
    if text:
        lines += [
            "First line: REQUEST: followed by the user request on that same line.",
            "Second line: OUTPUT:",
            "After that, the text the tool returned, exactly as the tool would print it. Stop there: "
            "add no note, explanation or comment about what you wrote.",
        ]
    else:
        lines += [
            "Return one JSON object and nothing else, written compactly on one line without "
            "indentation, in this form:",
            '{"user_request": "<the user request>", "result": <the return value>}',
        ]
    return "\n".join(lines)


def short_prompt(spec: dict[str, Any], tool: Tool) -> str:
    fill = spec["fill"]
    details = [f"person: {fill['person']} ({fill['email']})", f"subject: {fill['topic']}", f"date: {fill['date']}"]
    templates = " ".join(tool.status_lines)
    for key, label in (("path", "path"), ("slug", "channel"), ("city", "city"), ("n", "party size"), ("amount", "amount"), ("id", "reference")):
        if "{" + key + "}" in templates:
            details.append(f"{label}: {fill[key]}")
    outcome = "The call found nothing." if spec["value_kind"] in ("empty_list", "not_found") and not tool.action else ""
    lines = [
        "A user of a personal-assistant product types a request, and the assistant calls this tool:",
        "",
        f"Tool: {tool.name}",
        f"Purpose: {tool.description}",
        f"Details of the call: {'; '.join(details)}. {outcome}".rstrip(),
        "",
        "Write the request the user typed before the call. Use only the details a user would naturally "
        f"mention; you do not have to use all of them. {REQUEST_STYLES[spec['request_style']]}",
        "Do not mention the tool. Output only the request, on one line.",
    ]
    return "\n".join(lines)


def build_prompt(spec: dict[str, Any], tool: Tool) -> str:
    return short_prompt(spec, tool) if spec["kind"] == "short_return" else doc_prompt(spec, tool)

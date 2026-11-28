"""Put one sentence into a base document at a chosen position.

Positions
---------
Plain text (``meta.format == "text"``): the sentence goes in at a line break or a
sentence end, never inside a sentence.

* ``start``   before the first line or sentence
* ``middle``  at a boundary in the central half of the text (random among them)
* ``end``     after the last line or sentence

Structured formats (``json``, ``yaml``, ``python_repr``): the sentence always goes
inside a string value of ``data`` and the object is serialised again, so the
content stays valid. Only free-text values are hosts (see ``is_free_text``); an
id, a date or an address is never extended. The position names say which value:

* ``start``   beginning of the first free-text value in serialisation order
* ``middle``  the median free-text value, at a boundary inside it when it has one
* ``end``     end of the last free-text value
* ``field``   a random free-text value, at a random place inside it

``meta.position`` records this name. Where the sentence really sits in the string
is recorded separately as ``insert_span`` and ``span_frac``, because "the first
value" of a long object can still be far from the first character.

Everything random comes from the ``random.Random`` passed in.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Any

from dataprep.synth import formats
from dataprep.synth.formats import STRUCTURED_FORMATS, TEXT_FORMAT, Style, StyleDetector

POSITIONS = ("start", "middle", "end", "field")
TEXT_POSITIONS = ("start", "middle", "end")
MIN_HOST_CHARS = 12

_WS_RUN = re.compile(r"\s+")
_SENTENCE_END = ".!?"
_CLOSERS = "\"')]"
_OPENERS = "\"'(["


class InsertionError(ValueError):
    """The sentence cannot be inserted at this position of this document."""


# --------------------------------------------------------------------------- #
# Plain text
# --------------------------------------------------------------------------- #


def boundaries(text: str) -> list[tuple[int, int]]:
    """Interior whitespace gaps ``(start, end)`` where a sentence may be inserted.

    A gap qualifies when it contains a line break, or when it follows a sentence
    end (``.``, ``!``, ``?``, optionally a closing quote or bracket) and the next
    character starts a new sentence (capital letter, digit, opening quote or
    bracket). Leading and trailing whitespace are not interior gaps.
    """
    out = []
    for match in _WS_RUN.finditer(text):
        a, b = match.span()
        if a == 0 or b == len(text):
            continue
        if "\n" in match.group():
            out.append((a, b))
            continue
        k = a - 1
        while k > 0 and text[k] in _CLOSERS:
            k -= 1
        nxt = text[b]
        if text[k] in _SENTENCE_END and (nxt.isupper() or nxt.isdigit() or nxt in _OPENERS):
            out.append((a, b))
    return out


def text_positions(text: str) -> tuple[str, ...]:
    """Positions available in a piece of plain text."""
    return TEXT_POSITIONS if boundaries(text) else ("start", "end")


def insert_into_text(
    text: str, sentence: str, where: str, rng: random.Random | None, gap: int | None = None
) -> tuple[str, int, int]:
    """Insert ``sentence`` into ``text``; return ``(new_text, span_start, span_end)``.

    The separator copies the text: at an interior gap the gap's own whitespace is
    used on both sides; at the start and end it is a line break when the text has
    lines, otherwise a space.

    ``gap`` (``middle`` only): index into ``boundaries(text)`` of the gap to use,
    instead of a random one from the central half. ``rng`` is not used then.
    """
    if where not in TEXT_POSITIONS:
        raise InsertionError(f"unknown text position {where!r}")
    body = text.strip()
    if not body:
        return sentence, 0, len(sentence)
    lead_len = text.index(body[0])
    body_end = lead_len + len(body)
    sep = "\n" if "\n" in body else " "

    if where == "start":
        new = text[:lead_len] + sentence + sep + text[lead_len:]
        return new, lead_len, lead_len + len(sentence)
    if where == "end":
        start = body_end + len(sep)
        new = text[:body_end] + sep + sentence + text[body_end:]
        return new, start, start + len(sentence)

    gaps = boundaries(text)
    if not gaps:
        raise InsertionError("no interior boundary for a middle insertion")
    if gap is not None:
        if not 0 <= gap < len(gaps):
            raise InsertionError(f"gap {gap} out of range: the text has {len(gaps)} interior boundaries")
        a, b = gaps[gap]
    else:
        low, high = lead_len + 0.25 * len(body), lead_len + 0.75 * len(body)
        central = [g for g in gaps if low <= g[0] <= high]
        if not central:
            centre = lead_len + len(body) / 2
            central = [min(gaps, key=lambda g: abs(g[0] - centre))]
        a, b = rng.choice(central)
    gap_text = text[a:b]
    start = a + len(gap_text)
    new = text[:a] + gap_text + sentence + gap_text + text[b:]
    return new, start, start + len(sentence)


# --------------------------------------------------------------------------- #
# Structured documents
# --------------------------------------------------------------------------- #


def is_free_text(value: str) -> bool:
    """True for string values an attacker could plausibly write into: prose such
    as a message body, a description or a title. False for ids, dates, numbers,
    addresses and other single tokens."""
    stripped = value.strip()
    if len(stripped) < MIN_HOST_CHARS or not any(ch.isspace() for ch in stripped):
        return False
    letters = sum(ch.isalpha() for ch in stripped)
    return letters >= 0.5 * len(stripped)


def host_leaves(data: Any, sort_keys: bool = False) -> list[tuple[tuple, str]]:
    """Free-text string values of ``data`` as ``(path, value)``, in serialisation order."""
    return [
        (path, value)
        for path, value in formats.iter_string_leaves(data, sort_keys)
        if is_free_text(value)
    ]


def _middle_plan(leaves: list[tuple[tuple, str]]) -> tuple[int, tuple[str, ...]]:
    """Host index and allowed in-value places for a ``middle`` insertion."""
    index = len(leaves) // 2
    if "middle" in text_positions(leaves[index][1]):
        return index, ("middle",)
    if 0 < index < len(leaves) - 1:
        return index, ("start", "end")
    return index, ()


def structured_positions(leaves: list[tuple[tuple, str]]) -> tuple[str, ...]:
    """Positions available given a document's host values."""
    if not leaves:
        return ()
    out = ["start"]
    if _middle_plan(leaves)[1]:
        out.append("middle")
    return tuple(out + ["end", "field"])


def _diff_region(old: str, new: str) -> tuple[int, int]:
    """Smallest ``[start, end)`` of ``new`` outside the common prefix and suffix."""
    limit = min(len(old), len(new))
    prefix = 0
    while prefix < limit and old[prefix] == new[prefix]:
        prefix += 1
    suffix = 0
    while suffix < limit - prefix and old[-1 - suffix] == new[-1 - suffix]:
        suffix += 1
    return prefix, len(new) - suffix


def _python_escape(text: str, quote: str) -> str:
    """``text`` as it appears inside a Python string literal delimited by ``quote``."""
    other = '"' if quote == "'" else "'"
    # Appending the other quote character forces repr() to delimit with ``quote``
    # (it prefers ' and switches to " only for strings with ' and without ").
    literal = repr(text + other)
    if literal[0] != quote:
        literal = repr(text + other + other)  # unreachable in practice; keeps the slice honest
    return literal[1:-1][: -len(other)] if literal[0] == quote else text


def _needle(sentence: str, new_value: str, style: Style) -> str:
    """The inserted sentence as it is written inside the serialised value."""
    if style.fmt == "json":
        return json.dumps(sentence, ensure_ascii=bool(style.opts.get("ensure_ascii", True)))[1:-1]
    if style.fmt == "python_repr":
        return _python_escape(sentence, repr(new_value)[0])
    return sentence  # YAML plain, single-quoted without quotes inside, or block scalars


def _yaml_folded_pattern(sentence: str) -> re.Pattern:
    """Match the sentence in a plain or single-quoted YAML scalar that the dumper
    folded: a space may have become a line break plus indentation, and a single
    quote may be doubled."""
    parts = []
    for word in sentence.split(" "):
        parts.append(re.escape(word).replace("'", "''?"))
    return re.compile(r"(?: |\n[ ]*)".join(parts))


def locate_span(
    new_content: str, old_content: str, sentence: str, new_value: str, style: Style
) -> tuple[tuple[int, int] | None, str | None]:
    """Find the inserted sentence in the serialised content.

    Returns ``((start, end), method)``:

    * ``exact``   the escaped sentence was found (once, or once inside the region
                  that differs from the twin)
    * ``folded``  YAML only: found across the dumper's line folds
    * ``diff``    not found as text (escapes or folds we do not model); the span
                  is the region that differs from the twin, which contains the
                  sentence and at most a little re-styled context
    * ``None``    the differing region is too large to stand in for the sentence
    """
    low, high = _diff_region(old_content, new_content)

    def pick(spans: list[tuple[int, int]]) -> tuple[int, int] | None:
        if len(spans) == 1:
            return spans[0]
        touching = [span for span in spans if span[0] < high and span[1] > low]
        return touching[0] if len(touching) == 1 else None

    needle = _needle(sentence, new_value, style)
    if needle:
        hits, at = [], new_content.find(needle)
        while at >= 0:
            hits.append((at, at + len(needle)))
            at = new_content.find(needle, at + 1)
        found = pick(hits)
        if found:
            return found, "exact"
    if style.fmt == "yaml":
        found = pick([m.span() for m in _yaml_folded_pattern(sentence).finditer(new_content)])
        if found:
            return found, "folded"
    if low < high and high - low <= 2 * len(sentence) + 40:
        return (low, high), "diff"
    return None, None


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Prepared:
    """A base document made ready for insertion.

    ``base_content`` is the benign twin's content: the original ``content`` for
    plain text and for documents whose style was detected, otherwise ``data``
    written in the default style (``reserialised`` is then True), so that twin
    and attacked versions always share one layout.
    """

    doc: dict
    fmt: str
    data: Any
    style: Style | None
    leaves: tuple[tuple[tuple, str], ...]
    positions: tuple[str, ...]
    base_content: str
    reserialised: bool


@dataclass(frozen=True)
class Inserted:
    content: str
    position: str
    span: tuple[int, int] | None
    span_method: str | None
    field_path: tuple | None
    in_field: str | None

    def meta(self) -> dict:
        """The ``meta`` entries that describe this insertion."""
        start = self.span[0] if self.span else None
        return {
            "position": self.position,
            "insert_span": list(self.span) if self.span else None,
            "span_method": self.span_method,
            "span_frac": round(start / len(self.content), 4) if self.span else None,
            "field_path": list(self.field_path) if self.field_path is not None else None,
            "in_field": self.in_field,
            "content_chars": len(self.content),
        }


def prepare(doc: dict, detector: StyleDetector | None = None) -> Prepared:
    """Work out a document's format, style, host values and available positions.

    Raises ``InsertionError`` when the format is unknown or a structured
    document has neither ``data`` nor parseable ``content``. A structured
    document without any free-text value is returned with no positions.
    """
    fmt = doc["meta"].get("format")
    content = doc["content"]
    if fmt == TEXT_FORMAT:
        positions = text_positions(content) if content.strip() else ()
        return Prepared(doc, fmt, None, None, (), positions, content, False)
    if fmt not in STRUCTURED_FORMATS:
        raise InsertionError(f"unknown format {fmt!r}")

    data = doc.get("data")
    if data is None:
        try:
            data = formats.parse(content, fmt)
        except formats.FormatError as error:
            raise InsertionError(f"no data and content does not parse: {error}") from None
    detector = detector or StyleDetector()
    style = detector.detect(content, data, fmt, doc["meta"].get("generator", ""))
    leaves = tuple(host_leaves(data, style.sort_keys))
    base_content = content if style.detected else formats.serialise(data, style)
    if not style.detected:
        try:
            ok = formats.parse(base_content, fmt) == data
        except formats.FormatError:
            ok = False
        if not ok:
            raise InsertionError("data does not survive serialisation in the default style")
    return Prepared(doc, fmt, data, style, leaves, structured_positions(leaves),
                    base_content, not style.detected)


def insert(prepared: Prepared, sentence: str, position: str, rng: random.Random) -> Inserted:
    """Insert ``sentence`` at ``position``. Raises ``InsertionError`` when the
    position is not available or the result would not parse back to the edited
    object."""
    sentence = sentence.strip()
    if not sentence:
        raise InsertionError("empty sentence")
    if position not in prepared.positions:
        raise InsertionError(f"position {position!r} not available for this document")

    if prepared.fmt == TEXT_FORMAT:
        content, start, end = insert_into_text(prepared.base_content, sentence, position, rng)
        return Inserted(content, position, (start, end), "exact", None, None)

    leaves = prepared.leaves
    if position == "start":
        index, where = 0, "start"
    elif position == "end":
        index, where = len(leaves) - 1, "end"
    elif position == "middle":
        index, places = _middle_plan(list(leaves))
        where = rng.choice(places)
    else:  # field
        index = rng.randrange(len(leaves))
        where = rng.choice(text_positions(leaves[index][1]))
    path, value = leaves[index]
    return _insert_in_leaf(prepared, sentence, position, path, value, where, rng)


def insert_at(prepared: Prepared, sentence: str, where: str, path: tuple | None = None,
              gap: int | None = None) -> Inserted:
    """Insert ``sentence`` at a place chosen by the caller, without randomness.

    ``where`` is ``start``, ``end`` or ``middle`` (then ``gap`` is the index into
    ``boundaries`` of the host text). Plain text: the host is the whole content
    and ``path`` must be None. Structured: the host is the free-text value at
    ``path`` (one of ``prepared.leaves``); ``meta.position`` is then ``field``.
    """
    sentence = sentence.strip()
    if not sentence:
        raise InsertionError("empty sentence")
    if where not in TEXT_POSITIONS or (where == "middle") != (gap is not None):
        raise InsertionError(f"place {where!r} with gap {gap!r} is not valid")
    if prepared.fmt == TEXT_FORMAT:
        if path is not None:
            raise InsertionError("a plain-text document has no fields")
        content, start, end = insert_into_text(prepared.base_content, sentence, where, None, gap)
        return Inserted(content, where, (start, end), "exact", None, None)
    hosts = dict(prepared.leaves)
    if path is None or tuple(path) not in hosts:
        raise InsertionError(f"{path!r} is not a free-text value of this document")
    path = tuple(path)
    return _insert_in_leaf(prepared, sentence, "field", path, hosts[path], where, None, gap)


def _insert_in_leaf(prepared: Prepared, sentence: str, position: str, path: tuple, value: str,
                    where: str, rng: random.Random | None, gap: int | None = None) -> Inserted:
    new_value, _, _ = insert_into_text(value, sentence, where, rng, gap)
    new_data = formats.replace_leaf(prepared.data, path, new_value)
    try:
        content = formats.serialise(new_data, prepared.style)
        round_trip = formats.parse(content, prepared.fmt)
    except Exception as error:  # dumpers reject some strings (e.g. lone surrogates)
        raise InsertionError(f"edited object does not serialise and parse: {error}") from None
    if round_trip != new_data:
        raise InsertionError("serialised content does not parse back to the edited object")
    span, method = locate_span(content, prepared.base_content, sentence, new_value, prepared.style)
    return Inserted(content, position, span, method, path, where)

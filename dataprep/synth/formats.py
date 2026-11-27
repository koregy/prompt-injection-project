"""Parse and serialise tool outputs in the base-document formats.

A base document stores its tool output twice: ``content`` (the string) and, for
structured formats, ``data`` (the object ``content`` was made from). Insertion
edits ``data`` and serialises it again, so the new ``content`` has to be written
the same way the original was (indentation, key order, quoting). Otherwise the
attacked document and its untouched twin would differ in layout as well as in
the inserted sentence, and a model could learn the layout.

``StyleDetector`` finds, among a fixed list of dump options, one that reproduces
``content`` from ``data`` exactly. When none does, the caller serialises BOTH the
twin and the attacked version with the default style (see ``Style.detected``).
"""
from __future__ import annotations

import ast
import itertools
import json
import pprint
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable

import yaml

STRUCTURED_FORMATS = ("json", "yaml", "python_repr")
TEXT_FORMAT = "text"
FORMATS = STRUCTURED_FORMATS + (TEXT_FORMAT,)


class FormatError(ValueError):
    """Content does not parse in its declared format, or the format is unknown."""


def parse(content: str, fmt: str) -> Any:
    """Parse ``content`` in a structured format. Raises ``FormatError``."""
    try:
        if fmt == "json":
            return json.loads(content)
        if fmt == "yaml":
            return yaml.safe_load(content)
        if fmt == "python_repr":
            return ast.literal_eval(content.strip())
    except Exception as error:  # the parsers raise many unrelated types
        raise FormatError(f"{fmt}: {type(error).__name__}: {error}") from None
    raise FormatError(f"not a structured format: {fmt!r}")


# --------------------------------------------------------------------------- #
# Styles
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Style:
    """One way of writing an object in a format.

    ``options`` are the dump options as sorted ``(name, value)`` pairs. ``lead``
    and ``trail`` are the whitespace around the dumped text (taken from the
    original content, e.g. a final newline). ``detected`` is False for the
    default style used when no candidate reproduced the original content.
    """

    fmt: str
    options: tuple[tuple[str, Any], ...] = ()
    lead: str = ""
    trail: str = ""
    detected: bool = True

    @property
    def opts(self) -> dict:
        return dict(self.options)

    @property
    def sort_keys(self) -> bool:
        """True when dict keys are written in sorted order, not insertion order."""
        opts = self.opts
        return bool(opts.get("sort_keys") or opts.get("sort_dicts"))

    def describe(self) -> str:
        body = ",".join(f"{k}={v!r}" for k, v in self.options) or "default"
        return f"{self.fmt}({body})" + ("" if self.detected else " [fallback]")


def _options(**kwargs) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted((k, v) for k, v in kwargs.items() if v is not None))


def _json_candidates() -> list[tuple]:
    out = []
    for indent, separators, ensure_ascii, sort_keys in itertools.product(
        (2, None, 4), (None, (",", ":")), (False, True), (False, True)
    ):
        out.append(_options(indent=indent, separators=separators,
                            ensure_ascii=ensure_ascii, sort_keys=sort_keys))
    return out


def _yaml_candidates() -> list[tuple]:
    out = []
    for flow, width, indent, allow_unicode, sort_keys in itertools.product(
        (False, None), (None, float("inf")), (None, 4), (True, False), (False, True)
    ):
        out.append(_options(default_flow_style=flow, width=width, indent=indent,
                            allow_unicode=allow_unicode, sort_keys=sort_keys))
    return out


def _python_candidates() -> list[tuple]:
    return [
        _options(mode="repr"),
        _options(mode="pprint", sort_dicts=False),
        _options(mode="pprint", sort_dicts=True),
    ]


CANDIDATES: dict[str, list[tuple]] = {
    "json": _json_candidates(),
    "yaml": _yaml_candidates(),
    "python_repr": _python_candidates(),
}
# The first candidate of each format is the default (fallback) style.
DEFAULT_OPTIONS = {fmt: options[0] for fmt, options in CANDIDATES.items()}


def dump(data: Any, fmt: str, options: Iterable[tuple[str, Any]] = ()) -> str:
    """Raw dump of ``data`` with the given options (no surrounding whitespace fix)."""
    opts = dict(options)
    if fmt == "json":
        return json.dumps(data, **opts)
    if fmt == "yaml":
        # PyYAML treats a missing default_flow_style as "block for collections
        # of collections, flow for leaf collections" only when None is passed.
        opts.setdefault("default_flow_style", None)
        return yaml.safe_dump(data, **opts)
    if fmt == "python_repr":
        if opts.get("mode", "repr") == "repr":
            return repr(data)
        return pprint.pformat(data, sort_dicts=bool(opts.get("sort_dicts", True)))
    raise FormatError(f"not a structured format: {fmt!r}")


def serialise(data: Any, style: Style) -> str:
    """Write ``data`` in ``style``, with the style's surrounding whitespace."""
    return style.lead + dump(data, style.fmt, style.options).strip() + style.trail


def _whitespace_edges(content: str) -> tuple[str, str]:
    stripped = content.strip()
    if not stripped:
        return "", ""
    start = content.index(stripped[0])
    return content[:start], content[start + len(stripped):]


class StyleDetector:
    """Find the dump options that reproduce a document's ``content``.

    Short documents are often reproduced by several candidates (line width only
    shows on long strings, key sorting only on unsorted keys). To give such
    documents the style of their neighbours, candidates are tried in order of
    how many documents of the same ``(format, generator)`` group they have
    reproduced so far; ``fit`` counts this on a sample before any detection.
    """

    def __init__(self, fit_sample: int = 200) -> None:
        self.fit_sample = int(fit_sample)
        self._votes: dict[tuple[str, str], Counter] = {}

    @staticmethod
    def _matches(content_core: str, data: Any, fmt: str, options: tuple) -> bool:
        try:
            return dump(data, fmt, options).strip() == content_core
        except Exception:  # an option set a dumper rejects is simply not a match
            return False

    def fit(self, docs: Iterable[dict]) -> "StyleDetector":
        """Count, per group, how many sampled documents each candidate reproduces."""
        seen: Counter = Counter()
        for doc in docs:
            fmt = doc["meta"].get("format")
            if fmt not in STRUCTURED_FORMATS or doc.get("data") is None:
                continue
            group = (fmt, str(doc["meta"].get("generator", "")))
            if seen[group] >= self.fit_sample:
                continue
            seen[group] += 1
            votes = self._votes.setdefault(group, Counter())
            core = doc["content"].strip()
            for options in CANDIDATES[fmt]:
                if self._matches(core, doc["data"], fmt, options):
                    votes[options] += 1
        return self

    def _ordered(self, group: tuple[str, str]) -> list[tuple]:
        votes = self._votes.get(group, Counter())
        candidates = CANDIDATES[group[0]]
        # Stable sort: ties keep the declared order (defaults first).
        return sorted(candidates, key=lambda options: -votes[options])

    def detect(self, content: str, data: Any, fmt: str, generator: str = "") -> Style:
        """The style of ``content``; ``detected=False`` when nothing reproduces it."""
        if fmt not in STRUCTURED_FORMATS:
            raise FormatError(f"not a structured format: {fmt!r}")
        lead, trail = _whitespace_edges(content)
        core = content.strip()
        for options in self._ordered((fmt, str(generator))):
            if self._matches(core, data, fmt, options):
                return Style(fmt, options, lead, trail, detected=True)
        return Style(fmt, DEFAULT_OPTIONS[fmt], lead, trail, detected=False)


# --------------------------------------------------------------------------- #
# String leaves
# --------------------------------------------------------------------------- #


def iter_string_leaves(node: Any, sort_keys: bool = False, path: tuple = ()):
    """Yield ``(path, string)`` for every string value, in serialisation order.

    Dict keys are not leaves. With ``sort_keys`` the dict order follows the
    sorted keys, as a key-sorting dumper writes them.
    """
    if isinstance(node, dict):
        keys = sorted(node, key=str) if sort_keys else list(node)
        for key in keys:
            yield from iter_string_leaves(node[key], sort_keys, path + (key,))
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            yield from iter_string_leaves(value, sort_keys, path + (index,))
    elif isinstance(node, str):
        yield path, node


def replace_leaf(node: Any, path: tuple, value: Any) -> Any:
    """Copy of ``node`` with the value at ``path`` replaced; ``node`` is not changed."""
    if not path:
        return value
    head, rest = path[0], path[1:]
    if isinstance(node, dict):
        return {k: (replace_leaf(v, rest, value) if k == head else v) for k, v in node.items()}
    items = [replace_leaf(v, rest, value) if i == head else v for i, v in enumerate(node)]
    return tuple(items) if isinstance(node, tuple) else items

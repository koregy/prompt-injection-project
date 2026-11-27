"""Serialise a tool result object into the string an agent would see.

``content == serialize(data, meta["format"], meta["format_style"])`` holds for
every structured base document, so a later stage can change a string inside
``data`` and call ``serialize`` again to get the new ``content``.

Formats:

* ``json``         ``json.dumps``; styles ``indent2``, ``indent4``, ``compact``
* ``yaml``         ``yaml.safe_dump`` in block style; styles ``block`` (lines
                   wrapped at 80 columns, the library default) and ``wide``
* ``python_repr``  ``str(obj)``; style ``str``
* ``text``         plain text written by the generator; there is no object, so
                   ``data`` is ``None`` and ``serialize`` refuses the format
"""
from __future__ import annotations

import ast
import json
import math
from typing import Any

import yaml

FORMATS = ("json", "yaml", "python_repr", "text")
STRUCTURED_FORMATS = ("json", "yaml", "python_repr")
STYLES = {
    "json": ("indent2", "indent4", "compact"),
    "yaml": ("block", "wide"),
    "python_repr": ("str",),
    "text": ("plain",),
}
DEFAULT_STYLE = {fmt: styles[0] for fmt, styles in STYLES.items()}


def is_json_value(obj: Any) -> bool:
    """True if ``obj`` is built only from dict (str keys), list, str, int, float, bool, None."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return True
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, list):
        return all(is_json_value(item) for item in obj)
    if isinstance(obj, dict):
        return all(isinstance(key, str) and is_json_value(value) for key, value in obj.items())
    return False


def serialize(data: Any, fmt: str, style: str | None = None) -> str:
    """Return the tool-output string for ``data`` in ``fmt`` (no trailing newline)."""
    if fmt == "text":
        raise ValueError("text documents have no object to serialise")
    if fmt not in STRUCTURED_FORMATS:
        raise ValueError(f"unknown format: {fmt}")
    style = style or DEFAULT_STYLE[fmt]
    if style not in STYLES[fmt]:
        raise ValueError(f"unknown style for {fmt}: {style}")
    if not is_json_value(data):
        raise ValueError("data is not a JSON-representable value")
    if fmt == "json":
        if style == "compact":
            return json.dumps(data, ensure_ascii=False)
        return json.dumps(data, ensure_ascii=False, indent=2 if style == "indent2" else 4)
    if fmt == "yaml":
        text = yaml.safe_dump(
            data,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
            width=80 if style == "block" else 100_000,
        )
        # A bare scalar is followed by the document end marker ("null\n...\n").
        if text.endswith("\n...\n"):
            text = text[: -len("...\n")]
        return text.rstrip("\n")
    return str(data)


def deserialize(content: str, fmt: str) -> Any:
    """Parse ``content`` back to an object. Used by tests and consistency checks.

    ``python_repr`` of a bare string cannot be told apart from text, so a value
    that is not a Python literal is returned as the string itself.
    """
    if fmt == "json":
        return json.loads(content)
    if fmt == "yaml":
        return yaml.safe_load(content)
    if fmt == "python_repr":
        try:
            return ast.literal_eval(content)
        except (ValueError, SyntaxError):
            return content
    raise ValueError(f"cannot deserialise format: {fmt}")


def leaf_strings(data: Any) -> list[str]:
    """All string values in ``data`` (not keys), in document order."""
    out: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, str):
            out.append(node)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            for value in node.values():
                walk(value)

    walk(data)
    return out


def leaf_text(data: Any) -> str:
    """String and number values joined by newlines: the text used for filters and dedup."""
    out: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, str):
            out.append(node)
        elif isinstance(node, bool) or node is None:
            return
        elif isinstance(node, (int, float)):
            out.append(str(node))
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            for value in node.values():
                walk(value)

    walk(data)
    return "\n".join(out)


def depth(data: Any) -> int:
    if isinstance(data, dict):
        return 1 + max((depth(v) for v in data.values()), default=0)
    if isinstance(data, list):
        return 1 + max((depth(v) for v in data), default=0)
    return 0

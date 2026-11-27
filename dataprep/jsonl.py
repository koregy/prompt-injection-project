"""JSONL helpers for the shared sample format (one JSON object per line, UTF-8)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

# json.dumps(ensure_ascii=False) leaves these characters raw. They are legal JSON,
# but str.splitlines() and some line readers treat them as line breaks, which would
# cut a record in two. They can only occur inside JSON strings, so escaping them
# after serialisation is safe and round-trips exactly.
_LINE_BREAK_ESCAPES = {
    "\u0085": "\\u0085",
    " ": "\\u2028",
    " ": "\\u2029",
}


def dumps_line(obj: Any) -> str:
    """Serialise one record to a single physical line (no trailing newline)."""
    line = json.dumps(obj, ensure_ascii=False)
    for raw, escaped in _LINE_BREAK_ESCAPES.items():
        if raw in line:
            line = line.replace(raw, escaped)
    return line


def write_jsonl(path: str | Path, records: Iterable[dict]) -> int:
    """Write records to ``path`` and return the number of lines written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(dumps_line(record))
            handle.write("\n")
            count += 1
    return count


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield records from a JSONL file. Only ``\\n`` separates records."""
    with Path(path).open("r", encoding="utf-8", newline="\n") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.strip():
                yield json.loads(line)


def read_jsonl(path: str | Path) -> list[dict]:
    return list(iter_jsonl(path))


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

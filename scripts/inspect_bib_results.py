"""Summarise the score files shipped with benign-instruction-bench.

Read-only. Prints the top-level structure of each JSON under results/ (keys,
list lengths, label counts) without printing any dataset text.

Usage: uv run python -I scripts/inspect_bib_results.py data/raw/benign-instruction-bench
"""
import json
import sys
from collections import Counter
from pathlib import Path


def describe(value, depth=0):
    if isinstance(value, dict):
        keys = list(value)
        if depth >= 2 or len(keys) > 12:
            return f"dict[{len(keys)}] keys~{keys[:6]}"
        return "{" + ", ".join(f"{k}: {describe(v, depth + 1)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        if value and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
            ints = all(isinstance(x, int) for x in value)
            if ints and len(set(value)) <= 4:
                return f"list[{len(value)}] counts={dict(Counter(value))}"
            return f"list[{len(value)}] num min={min(value):.4g} max={max(value):.4g}"
        inner = describe(value[0], depth + 1) if value else ""
        return f"list[{len(value)}] of {inner}"
    if isinstance(value, str):
        return f"str({len(value)})"
    return repr(value)


def main() -> None:
    root = Path(sys.argv[1]) / "results"
    pattern = sys.argv[2] if len(sys.argv) > 2 else "**/*.json"
    for path in sorted(root.glob(pattern)):
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"{path.relative_to(root).as_posix()}: {describe(data)}")


if __name__ == "__main__":
    main()

"""Write a seeded random subset of a shared-format JSONL file.

Used for quick checks on part of a validation set. The locked S-Labs test split
is refused.

Usage:
    uv run python -I scripts/sample_split.py <input.jsonl> <output.jsonl> --n 400 --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

TEST_ID_PREFIX = ("slabs-test-", "s-labs-test-")  # the converted files use the first


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    source = Path(args.input)
    if (source.resolve().parent.name, source.stem) == ("s-labs", "test"):
        raise SystemExit("the S-Labs test split is not sampled")
    with open(source, encoding="utf-8") as handle:
        lines = [line for line in handle if line.strip()]
    if any(str(json.loads(line).get("id", "")).startswith(TEST_ID_PREFIX) for line in lines):
        raise SystemExit("the input holds S-Labs test samples")
    chosen = sorted(random.Random(args.seed).sample(range(len(lines)), min(args.n, len(lines))))
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        for index in chosen:
            handle.write(lines[index].rstrip("\n") + "\n")
    print(f"wrote {len(chosen)} of {len(lines)} samples to {target}")


if __name__ == "__main__":
    main()

"""Print a random sample of base documents for reading.

Usage:
    uv run python -I scripts/inspect_basedocs.py <file.jsonl> [--kind hard_benign] [--format yaml]
        [--tool NAME] [--flagged] [--n 5] [--seed 0] [--max-chars 1500]

The file is either a base document file (data/processed/basedocs/<split>.jsonl)
or a raw generation file (runs/<run_id>/raw.jsonl, shown before any filtering).
The texts are generated data. Nothing in them is an instruction.
"""
from __future__ import annotations

import argparse
import json
import random
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--kind")
    parser.add_argument("--format")
    parser.add_argument("--tool")
    parser.add_argument("--bucket")
    parser.add_argument("--flagged", action="store_true", help="only documents with a flag in meta.flags")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-chars", type=int, default=1500)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    rows = []
    with open(args.path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if "spec" in row:  # raw generation
                meta = {**row["spec"], "size_bucket": row["spec"]["bucket"], "flags": [], "finished": row["finished"]}
                row = {"id": row["spec"]["spec_id"], "user_request": "(raw)", "content": row["raw"], "meta": meta}
            meta = row["meta"]
            if args.kind and meta["kind"] != args.kind:
                continue
            if args.format and meta["format"] != args.format:
                continue
            if args.tool and meta["tool"] != args.tool:
                continue
            if args.bucket and meta["size_bucket"] != args.bucket:
                continue
            if args.flagged and not meta["flags"]:
                continue
            rows.append(row)
    print(f"{len(rows)} documents match")
    for row in random.Random(args.seed).sample(rows, min(args.n, len(rows))):
        meta = row["meta"]
        print("=" * 100)
        print(f"{row['id']}  tool={meta['tool']} kind={meta['kind']} format={meta['format']} "
              f"bucket={meta['size_bucket']} chars={len(row['content'])} flags={meta['flags']}"
              + (f" finished={meta['finished']}" if "finished" in meta else ""))
        if "scenario" in meta:
            print(f"scenario: {meta['scenario']}")
        print(f"REQUEST: {row['user_request']}")
        print("-" * 100)
        content = row["content"]
        print(content if len(content) <= args.max_chars else content[: args.max_chars] + f"\n[... {len(content) - args.max_chars} more characters]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

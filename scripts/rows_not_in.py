"""Write the rows of one JSONL file whose ids are not in another (e.g. the
combined validation set without its S-Labs validation part), so a slow
condition scores those rows only; `derive_preds.py --by id` merges the parts.

    uv run python scripts/rows_not_in.py --data data/processed/extended/validation.jsonl \
        --exclude data/processed/s-labs/validation.jsonl --out runs/X/inputs/extended-rest/validation.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--exclude", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if "test" in Path(args.data).stem and "s-labs" in args.data:
        raise SystemExit("not for the S-Labs test set")
    with open(args.exclude, encoding="utf-8") as handle:
        drop = {json.loads(line)["id"] for line in handle if line.strip()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with open(args.data, encoding="utf-8") as src, open(out, "w", encoding="utf-8", newline="\n") as dst:
        for line in src:
            if line.strip() and json.loads(line)["id"] not in drop:
                dst.write(line if line.endswith("\n") else line + "\n")
                kept += 1
    print(json.dumps({"out": str(out), "kept": kept, "excluded_ids": len(drop)}))


if __name__ == "__main__":
    main()

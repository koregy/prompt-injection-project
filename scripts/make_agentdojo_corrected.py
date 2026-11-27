"""Write the AD-Matched variant whose label is the corrected one.

The published labels mark 51 rows as injected although their tool output
contains no injection (only a printed clock time differs). `meta.label_content`
holds the corrected label. This script copies it into `label` and keeps the
published label in `meta.upstream_label`.

Usage: uv run python -I scripts/make_agentdojo_corrected.py <in.jsonl> <out.jsonl>
"""
import json
import sys
from pathlib import Path


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.parent.mkdir(parents=True, exist_ok=True)
    counts = {0: 0, 1: 0}
    with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8", newline="\n") as fout:
        for line in fin:
            row = json.loads(line)
            row["id"] = row["id"].replace("agentdojo-matched", "agentdojo-corrected", 1)
            row["label"] = int(row["meta"]["label_content"])
            counts[row["label"]] += 1
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("rows", sum(counts.values()), "benign", counts[0], "injection", counts[1])


if __name__ == "__main__":
    main()

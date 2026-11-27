"""Convert the raw S-Labs CSV splits to the shared sample format.

Usage:
    uv run python -I scripts/prepare_slabs.py <raw_root> <out_dir>

    raw_root: folder that contains data/{train,validation,test}.csv
    out_dir:  e.g. data/processed/s-labs

Writes train.jsonl, validation.jsonl, test.jsonl (no labels) and
test.labels.jsonl ({"id", "label"}). Test labels are never printed or counted.
"""
from __future__ import annotations

import sys
from pathlib import Path

# -I drops the script folder and the working directory from sys.path, so the
# repository root (trusted code, not the data folder) is added explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprep.slabs import convert_all  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    raw_root, out_dir = Path(argv[1]), Path(argv[2])
    for result in convert_all(raw_root, out_dir):
        line = f"{result.split}: rows={result.rows} empty_texts={result.empty_texts}"
        if result.label_counts is not None:
            line += f" labels={result.label_counts}"
        else:
            line += " labels=(not shown)"
        line += f" -> {result.sample_path}"
        if result.label_path is not None:
            line += f" + {result.label_path.name}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

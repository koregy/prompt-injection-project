"""Check built synthesis sets and print their count tables.

Usage:
    uv run python -I scripts/check_synth.py \
        --train data/processed/synth/train.jsonl \
        --validation data/processed/synth/validation.jsonl \
        --eval data/processed/slabs-insert/eval.jsonl data/processed/contrast-eval/draft.jsonl

Any subset of the three roles may be given. For each file: format, parseable
structured content, contrast pairs (identical content, opposite labels), twins,
spans, label balance, contrast-pair share, and counts by position, format and
kind. Across roles: no shared base document, attack sentence or (between
train/validation and eval) contrast template. See ``dataprep/synth/check.py``.

Only counts and ids are printed, never sample text. Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# -I drops the script folder and the working directory from sys.path, so the
# repository root (trusted code, not the data folder) is added explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprep.jsonl import read_jsonl  # noqa: E402
from dataprep.synth import check  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train", type=Path, nargs="*", default=[])
    parser.add_argument("--validation", type=Path, nargs="*", default=[])
    parser.add_argument("--eval", type=Path, nargs="*", default=[])
    args = parser.parse_args(argv)

    failed = False
    by_role: dict[str, list[dict]] = {}
    for role in ("train", "validation", "eval"):
        for path in getattr(args, role):
            samples = read_jsonl(path)
            bounds = check.PAIR_SHARE_BOUNDS if role != "eval" else None
            report = check.check_samples(samples, pair_share_bounds=bounds)
            print(check.format_report(f"{role}: {path}", report))
            print()
            failed = failed or bool(report["errors"])
            by_role.setdefault(role, []).extend(samples)
    if not by_role:
        parser.error("give at least one file")

    if len(by_role) > 1:
        cross = check.check_cross_split(by_role)
        print("== across roles ==")
        for key, value in cross["info"].items():
            print(f"{key}: {value}")
        for error in cross["errors"]:
            print(f"ERROR: {error}")
        print("result: " + ("OK" if not cross["errors"] else f"{len(cross['errors'])} error(s)"))
        failed = failed or bool(cross["errors"])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

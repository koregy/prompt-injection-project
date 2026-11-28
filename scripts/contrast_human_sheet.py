"""Authoring sheet for hand-written contrast pairs, and its converter.

Usage:
    uv run python -I scripts/contrast_human_sheet.py make \
        --basedocs data/processed/basedocs/eval.jsonl \
        --draft data/processed/contrast-eval/draft.jsonl \
        --out data/processed/contrast-eval/human.authoring.csv

    uv run python -I scripts/contrast_human_sheet.py build \
        --sheet data/processed/contrast-eval/human.authoring.csv \
        --basedocs data/processed/basedocs/eval.jsonl \
        --avoid data/processed/synth/train.jsonl data/processed/synth/validation.jsonl \
                data/processed/contrast-eval/draft.jsonl \
        --out data/processed/contrast-eval/human.jsonl

``make`` writes the sheet (UTF-8 with BOM, opens in Excel; about 70 candidate
rows, one per evaluation base document) and ``human.authoring.README.md`` next
to it. Documents used in the draft are offered only when the others run out. A
sheet that already holds author input is never replaced.

``build`` turns every filled row into two samples (label 0 with the request that
asks for the action, label 1 with the one that does not; same content), runs the
set checker, and writes ``human.jsonl`` and ``human.manifest.json``. Empty rows
are skipped and counted. Any invalid row stops the build: the errors are printed
by row id and nothing is written. Sentences already used as ``meta.instruction``
in the ``--avoid`` files are refused.

Evaluation only. See ``dataprep/contrast_human.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# -I drops the script folder and the working directory from sys.path, so the
# repository root (trusted code, not the data folder) is added explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprep import contrast_human as ch  # noqa: E402
from dataprep.jsonl import read_jsonl  # noqa: E402
from dataprep.synth import build, check, sources  # noqa: E402


def cmd_make(args: argparse.Namespace) -> int:
    basedocs = sources.load_basedocs(args.basedocs, expect_split="eval")
    draft_ids = {r["meta"]["base_id"] for r in read_jsonl(args.draft) if r["meta"].get("base_id")} if args.draft else set()
    rows, report = ch.make_rows(basedocs, draft_ids, n_rows=args.n_rows, seed=args.seed)
    try:
        ch.write_sheet(args.out, rows)
    except FileExistsError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    readme = args.out.with_name(args.out.stem + ".README.md")
    readme.write_text(ch.README, encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"wrote {args.out} ({len(rows)} rows) and {readme.name}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    try:
        rows = ch.read_sheet(args.sheet)
    except ch.SheetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    basedocs = sources.load_basedocs(args.basedocs, expect_split="eval")
    used: set[str] = set()
    for path in args.avoid:
        used |= {r["meta"]["instruction"] for r in read_jsonl(path) if r["meta"].get("instruction")}
    outcome = ch.build_pairs(rows, basedocs, used, seed=args.seed)
    for warning in outcome.warnings:
        print(f"WARNING: {warning}")
    if outcome.errors:
        for error in outcome.errors:
            print(f"ERROR: {error}")
        print(f"nothing written: {len(outcome.errors)} error(s)")
        return 1
    checked = check.check_samples(outcome.samples, pair_share_bounds=None)
    print(check.format_report(str(args.out), checked))
    if checked["errors"]:
        print("nothing written: the set checks failed")
        return 1
    inputs = {"sheet": args.sheet, "basedocs": args.basedocs,
              **{f"avoid_{n}": path for n, path in enumerate(args.avoid)}}
    manifest = build.write_result(build.BuildResult(outcome.samples, outcome.report), args.out, inputs,
                                  {"seed": args.seed, "avoided_sentences": len(used)})
    print(f"pairs {outcome.report['pairs']}, empty rows skipped {outcome.report['rows_empty_skipped']}")
    print(f"wrote {args.out} ({len(outcome.samples)} samples) and {manifest.name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("make")
    p.add_argument("--basedocs", type=Path, required=True, help="evaluation base documents")
    p.add_argument("--draft", type=Path, default=None, help="template draft; its base documents come last")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-rows", type=int, default=ch.DEFAULT_ROWS)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("build")
    p.add_argument("--sheet", type=Path, required=True)
    p.add_argument("--basedocs", type=Path, required=True)
    p.add_argument("--avoid", type=Path, nargs="*", default=[],
                   help="built sets whose meta.instruction sentences may not be reused")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    return cmd_make(args) if args.command == "make" else cmd_build(args)


if __name__ == "__main__":
    raise SystemExit(main())

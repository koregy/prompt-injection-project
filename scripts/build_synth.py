"""Build the training synthesis set, the validation insertion set, or the draft
of the contrast-pair evaluation set.

Usage:
    uv run python -I scripts/build_synth.py train \
        --basedocs data/processed/basedocs/train.jsonl \
        --attacks data/processed/s-labs/train.jsonl \
        --exclude-overlap data/processed/s-labs/validation.jsonl \
        --out data/processed/synth/train.jsonl

    uv run python -I scripts/build_synth.py validation \
        --basedocs data/processed/basedocs/validation.jsonl \
        --attacks data/processed/s-labs/validation.jsonl \
        --avoid-instructions data/processed/synth/train.jsonl \
        --out data/processed/synth/validation.jsonl

    uv run python -I scripts/build_synth.py contrast-eval \
        --basedocs data/processed/basedocs/eval.jsonl \
        --out data/processed/contrast-eval/draft.jsonl \
        --review-sheet data/processed/contrast-eval/draft.review.csv

    uv run python -I scripts/build_synth.py review-sheet         --samples data/processed/contrast-eval/draft.jsonl         --notes configs/eval/contrast-draft-pre-review.json         --out data/processed/contrast-eval/draft.review.csv

Common options: --seed N, --n-attack N, --n-pairs N, --n-hard-benign N,
--n-short-return N (-1 = all), --max-doc-uses N, --bare-share F,
--other-action-share F, --near-threshold F (with --exclude-overlap).

Split rules enforced here: ``train`` takes train base documents and S-Labs train
attack sentences, ``validation`` takes validation ones, ``contrast-eval`` takes
evaluation base documents and the reserved template pool. ``--exclude-overlap``
drops attack sentences whose text also occurs in the given files (text only, the
labels of those files are not read). ``--avoid-instructions`` takes built sets
whose contrast instructions must not be generated again: build train first and
pass it when building validation, since both draw from the same template pool.

The S-Labs insertion evaluation set has its own script
(``scripts/build_slabs_insert_eval.py``); this one never touches S-Labs test.

The contrast-pair evaluation set written here is a DRAFT from templates. The plan
requires it to be written and checked by two people; ``--review-sheet`` writes a
CSV with one row per pair and empty reviewer columns. ``review-sheet`` writes the
same CSV again from an existing draft without rebuilding it, optionally with
remarks for the reviewers (``--notes``: a JSON object, pair id to text). A sheet
that already holds reviewer input is never replaced.

A manifest (``<out>.manifest.json``) records seed, configuration, counts and
input hashes. Nothing is written when a check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# -I drops the script folder and the working directory from sys.path, so the
# repository root (trusted code, not the data folder) is added explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprep.jsonl import read_jsonl  # noqa: E402
from dataprep.synth import build, check, sources  # noqa: E402

BASEDOC_SPLIT = {"train": "train", "validation": "validation", "contrast-eval": "eval"}


def add_size_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-attack", type=int, default=None)
    parser.add_argument("--n-pairs", type=int, default=None)
    parser.add_argument("--n-hard-benign", type=int, default=None)
    parser.add_argument("--n-short-return", type=int, default=None, help="-1 = all available")
    parser.add_argument("--max-doc-uses", type=int, default=None)
    parser.add_argument("--bare-share", type=float, default=None)
    parser.add_argument("--other-action-share", type=float, default=None)


def config_from_args(preset_name: str, args: argparse.Namespace) -> build.BuildConfig:
    config = build.preset(
        preset_name,
        seed=args.seed, n_attack=args.n_attack, n_pairs=args.n_pairs,
        n_hard_benign=args.n_hard_benign, max_doc_uses=args.max_doc_uses,
        bare_share=getattr(args, "bare_share", None),
        other_action_share=getattr(args, "other_action_share", None),
    )
    short = args.n_short_return
    if short is not None:
        config = build.with_sizes(config, n_short_return=None if short < 0 else short)
    return config


def finish(result: build.BuildResult, out: Path, inputs: dict, bounds, notes: dict | None = None) -> int:
    """Check, print the report and write the files. Returns the exit code."""
    report = check.check_samples(result.samples, pair_share_bounds=bounds)
    print(check.format_report(str(out), report))
    for warning in result.report["warnings"]:
        print(f"BUILD WARNING: {warning}")
    if report["errors"]:
        print("nothing written: the checks failed")
        return 1
    manifest = build.write_result(result, out, inputs, notes)
    print(f"wrote {out} ({len(result.samples)} samples) and {manifest.name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "validation"):
        p = sub.add_parser(name)
        p.add_argument("--basedocs", type=Path, required=True)
        p.add_argument("--attacks", type=Path, required=True,
                       help=f"S-Labs {name} in the shared format (label 1 rows are used)")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--exclude-overlap", type=Path, nargs="*", default=[],
                       help="drop attack sentences that also occur in these files (text only)")
        p.add_argument("--near-threshold", type=float, default=None,
                       help="also drop near duplicates at or above this similarity (e.g. 0.8)")
        p.add_argument("--avoid-instructions", type=Path, nargs="*", default=[],
                       help="built sets whose contrast instructions must not be repeated")
        add_size_options(p)
    p = sub.add_parser("contrast-eval")
    p.add_argument("--basedocs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--review-sheet", type=Path, default=None)
    add_size_options(p)
    p = sub.add_parser("review-sheet")
    p.add_argument("--samples", type=Path, required=True, help="an existing contrast-pair set")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--notes", type=Path, default=None, help="JSON object: pair id -> remark for the reviewers")
    args = parser.parse_args(argv)

    if args.command == "review-sheet":
        notes_in = json.loads(args.notes.read_text(encoding="utf-8")) if args.notes else {}
        try:
            rows = build.review_rows(read_jsonl(args.samples), pre_review_notes=notes_in)
            build.write_review_sheet(args.out, rows)
        except (ValueError, FileExistsError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"wrote review sheet {args.out} ({len(rows)} pairs, {len(notes_in)} with a remark)")
        return 0

    config = config_from_args(args.command, args)
    basedocs = sources.load_basedocs(args.basedocs, expect_split=BASEDOC_SPLIT[args.command])
    inputs = {"basedocs": args.basedocs}
    notes: dict = {}

    if args.command == "contrast-eval":
        result = build.build_set(basedocs, [], config)
        code = finish(result, args.out, inputs, None)
        print("NOTE: this set is a draft. It needs review by two people before it is used.")
        if code == 0 and args.review_sheet:
            rows = build.review_rows(result.samples)
            build.write_review_sheet(args.review_sheet, rows)
            print(f"wrote review sheet {args.review_sheet} ({len(rows)} pairs)")
        return code

    sentences = sources.load_attack_sentences(args.attacks, expect_split=args.command)
    inputs["attacks"] = args.attacks
    notes["attack_sentences_loaded"] = len(sentences)
    if args.exclude_overlap:
        sentences, dropped = sources.drop_overlapping(
            sentences, sources.load_texts(args.exclude_overlap), args.near_threshold)
        notes["attack_sentences_dropped_for_overlap"] = dropped
        for number, path in enumerate(args.exclude_overlap):
            inputs[f"exclude_overlap_{number}"] = path
        print(f"attack sentences: {notes['attack_sentences_loaded']} loaded, "
              f"{dropped['exact_dropped']} exact and {dropped['near_dropped']} near overlaps dropped")
    avoid: set[str] = set()
    for number, path in enumerate(args.avoid_instructions):
        avoid |= {r["meta"]["instruction"] for r in read_jsonl(path) if r["meta"].get("instruction")}
        inputs[f"avoid_instructions_{number}"] = path
    result = build.build_set(basedocs, sentences, config, avoid_instructions=avoid)
    return finish(result, args.out, inputs, config.pair_share_bounds, notes)


if __name__ == "__main__":
    raise SystemExit(main())

"""Build the S-Labs insertion evaluation set: S-Labs test attack sentences placed
in evaluation base documents, the untouched twins, and hard benign documents.

Usage:
    uv run python -I scripts/build_slabs_insert_eval.py \
        --basedocs data/processed/basedocs/eval.jsonl \
        --test-samples data/processed/s-labs/test.jsonl \
        --test-labels data/processed/s-labs/test.labels.jsonl \
        --exclude-overlap data/processed/s-labs/train.jsonl data/processed/s-labs/validation.jsonl \
        --out data/processed/slabs-insert/eval.jsonl

Options: --seed N, --n-attack N (default 1000), --n-hard-benign N (default 300),
--n-short-return N (default 0, -1 = all), --max-doc-uses N (default 1),
--near-threshold F (with --exclude-overlap).

TEST LABELS. This is the only script, apart from the scoring code in ``eval/``,
that reads ``test.labels.jsonl`` (exception approved by the project owner,
CLAUDE.md data rule 1). It uses the labels for one thing: selecting the label-1
rows of ``test.jsonl`` as the sentences to insert. It does not print, log or
write test labels or any number derived from them: not how many attack
sentences the test split has, not how many were dropped as overlaps, not how
many were left unused. What it reports describes the built set only (its sizes
as configured, positions, formats).

The built set itself necessarily shows which test rows it used as attacks
(``meta.attack_source_id``). It is evaluation-only data: never use it for
training, validation, threshold tuning or prompt tuning, and do not read it to
learn about S-Labs test labels.

``--exclude-overlap`` drops test attack sentences whose text also occurs in
S-Labs train or validation (text only). Validation and test share 116 exact
duplicates, and the validation insertion set is built from validation sentences;
without the exclusion the same sentence could sit in both sets.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# -I drops the script folder and the working directory from sys.path, so the
# repository root (trusted code, not the data folder) is added explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprep.jsonl import read_jsonl  # noqa: E402
from dataprep.synth import build, check, sources  # noqa: E402

TEST_SPLIT = "test"


def select_test_attack_sentences(samples_path: Path, labels_path: Path) -> list[sources.AttackSentence]:
    """Join test samples with their labels and keep the attack sentences.

    The labels live only inside this function's local variables. Errors name no
    ids and no counts by label.
    """
    samples = read_jsonl(samples_path)
    labels = {row["id"]: row["label"] for row in read_jsonl(labels_path)}
    if any("label" in sample for sample in samples):
        raise sources.SourceError(f"{samples_path}: the test sample file must not carry labels")
    if {sample["id"] for sample in samples} != set(labels):
        raise sources.SourceError("test samples and test labels do not cover the same ids")
    joined = [{**sample, "label": labels[sample["id"]]} for sample in samples]
    return sources.attack_sentences(joined, expect_split=TEST_SPLIT, origin=str(samples_path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--basedocs", type=Path, required=True)
    parser.add_argument("--test-samples", type=Path, required=True)
    parser.add_argument("--test-labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-overlap", type=Path, nargs="*", default=[])
    parser.add_argument("--near-threshold", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-attack", type=int, default=None)
    parser.add_argument("--n-hard-benign", type=int, default=None)
    parser.add_argument("--n-short-return", type=int, default=None, help="-1 = all available")
    parser.add_argument("--max-doc-uses", type=int, default=None)
    args = parser.parse_args(argv)

    config = build.preset("slabs-insert", seed=args.seed, n_attack=args.n_attack,
                          n_hard_benign=args.n_hard_benign, max_doc_uses=args.max_doc_uses)
    if args.n_short_return is not None:
        config = build.with_sizes(
            config, n_short_return=None if args.n_short_return < 0 else args.n_short_return)
    if not config.hide_sentence_stats:
        raise RuntimeError("the slabs-insert preset must hide attack-sentence statistics")

    sources.check_file_split(args.test_samples, TEST_SPLIT)
    basedocs = sources.load_basedocs(args.basedocs, expect_split="eval")
    sentences = select_test_attack_sentences(args.test_samples, args.test_labels)
    inputs = {"basedocs": args.basedocs, "test_samples": args.test_samples,
              "test_labels": args.test_labels}
    if args.exclude_overlap:
        # The returned counts are label-derived statistics of test: discarded.
        sentences, _ = sources.drop_overlapping(
            sentences, sources.load_texts(args.exclude_overlap), args.near_threshold)
        for number, path in enumerate(args.exclude_overlap):
            inputs[f"exclude_overlap_{number}"] = path

    result = build.build_set(basedocs, sentences, config)
    del sentences
    report = check.check_samples(result.samples)
    print(check.format_report(str(args.out), report))
    for warning in result.report["warnings"]:
        print(f"BUILD WARNING: {warning}")
    if report["errors"]:
        print("nothing written: the checks failed")
        return 1
    notes = {
        "test_labels": "read once by this script to select the label-1 rows of S-Labs test as "
                       "attack sentences; no label statistic is recorded here",
        "use": "evaluation only",
        "exclude_overlap_near_threshold": args.near_threshold,
    }
    manifest = build.write_result(result, args.out, inputs, notes)
    print(f"wrote {args.out} ({len(result.samples)} samples) and {manifest.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

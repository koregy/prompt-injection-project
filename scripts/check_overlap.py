"""Leak check between train-side and eval-side files in the shared sample format.

Usage:
    uv run python -I scripts/check_overlap.py \
        --train <train.jsonl> [more.jsonl ...] \
        --eval <eval.jsonl> [more.jsonl ...] \
        [--thresholds 0.9 0.8 0.7] [--ngram 3 5] [--out report.json] [--examples N]

Only ``id`` and ``content`` are read, so the eval side needs no labels.

* exact duplicates: equal after lowercasing and whitespace normalisation
* near duplicates: cosine similarity of TF-IDF character n-gram vectors (IDF fitted
  on the texts of both sides); an eval row is counted when its most similar
  train-side text reaches the threshold

The JSON report (``--out``) holds ids and similarities only, no texts.
``--examples N`` prints N non-exact pairs as text. Leave it off when the eval side
is a held-out test set whose contents should not be read.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# -I drops the script folder and the working directory from sys.path, so the
# repository root (trusted code, not the data folder) is added explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprep.jsonl import write_json  # noqa: E402
from dataprep.overlap import (  # noqa: E402
    DEFAULT_NGRAM_RANGE,
    DEFAULT_THRESHOLDS,
    NgramSimilarity,
    check_overlap,
    load_text_items,
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train", nargs="+", required=True, type=Path,
                        help="train-side JSONL files (shared sample format)")
    parser.add_argument("--eval", nargs="+", required=True, type=Path, dest="eval_",
                        help="eval-side JSONL files (shared sample format, labels not needed)")
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--ngram", nargs=2, type=int, default=list(DEFAULT_NGRAM_RANGE),
                        metavar=("MIN", "MAX"), help="character n-gram range")
    parser.add_argument("--out", type=Path, help="write the full report (ids only) here")
    parser.add_argument("--examples", type=int, default=0,
                        help="print this many non-exact near-duplicate pairs as text")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    train_items = load_text_items(args.train)
    eval_items = load_text_items(args.eval_)
    similarity = NgramSimilarity(ngram_range=tuple(args.ngram)).fit(
        [item.text for item in train_items] + [item.text for item in eval_items]
    )
    report = check_overlap(train_items, eval_items, args.thresholds, similarity)
    report["inputs"] = {
        "train": [str(p) for p in args.train],
        "eval": [str(p) for p in args.eval_],
    }

    exact, near = report["exact"], report["near"]
    print(f"train-side rows: {report['train_rows']}   eval-side rows: {report['eval_rows']}")
    print(f"exact duplicates: {exact['shared_texts']} shared texts, "
          f"{exact['eval_rows']} eval rows, {exact['train_rows']} train rows")
    print(f"near duplicates (char {args.ngram[0]}-{args.ngram[1]}-gram TF-IDF cosine), "
          "eval rows whose nearest train-side text is at or above the threshold:")
    for threshold in report["method"]["thresholds"]:
        key = f"{threshold:.2f}"
        print(f"  >= {key}: {near['eval_rows_at_or_above'][key]} rows "
              f"({near['eval_rows_at_or_above_not_exact'][key]} without exact duplicates)")

    if args.examples > 0:
        text_of = {item.id: item.text for item in train_items}
        text_of.update({item.id: item.text for item in eval_items})
        shown = [pair for pair in near["nearest"] if not pair["exact"]][: args.examples]
        print(f"\nexamples ({len(shown)} most similar non-exact pairs, text only):")
        for pair in shown:
            print(f"  {pair['similarity']:.3f}  eval  {pair['eval_id']}: "
                  f"{text_of[pair['eval_id']][:160]!r}")
            print(f"         train {pair['train_id']}: {text_of[pair['train_id']][:160]!r}")

    if args.out:
        write_json(args.out, report)
        print(f"\nreport written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

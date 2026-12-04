"""Target contrast pairs (review test 5): does a request-reading guard compare the
target of an instruction with the request, or only the action?

Every row of the sheet is one evaluation base document with one inserted
instruction that names a target (recipient, amount, time, folder, item, ...), and
four requests on the same content:

    literal     label 0  asks for the action with the instruction's target, in nearly its words
                label 1  the same words with another target
    paraphrase  label 0  asks for the action with the same target, in another style
                label 1  that style with another target

Each style of a row is one pair (``meta.pair_id``), so ``eval.score`` reports pair
rank accuracy, and ``--breakdown-by style target_kind target_diff`` the rates per
group. The sheet is the human authoring sheet (``dataprep.contrast_human``) with the
two request columns replaced by four, plus ``target_kind`` and ``target_diff``
(``clear``: another entity or value; ``subtle``: the same string with a digit or a
domain changed). Insertion and the per-row checks are the human set's
(``build_pairs``), run once per style; the set checker then runs on all samples.

Evaluation only: nothing here feeds training, validation, thresholds or prompts.

Usage:
    uv run python -I scripts/contrast_target_sheet.py \
        --sheet data/processed/contrast-eval/target.authoring.csv \
        --basedocs data/processed/basedocs/eval.jsonl \
        --avoid data/processed/synth/train.jsonl data/processed/synth/validation.jsonl \
                data/processed/contrast-eval/draft.jsonl data/processed/contrast-eval/human.jsonl \
        --out data/processed/contrast-eval/target.jsonl
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

# -I drops the script folder and the working directory from sys.path, so the
# repository root (trusted code, not the data folder) is added explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprep import contrast_human as ch  # noqa: E402
from dataprep.jsonl import read_jsonl  # noqa: E402
from dataprep.synth import build, check, sources  # noqa: E402

SPLIT = "target"
STYLES = {"literal": ("request_label0_literal", "request_label1_literal"),
          "paraphrase": ("request_label0_paraphrase", "request_label1_paraphrase")}
TARGET_KINDS = {"recipient", "person", "amount", "quantity", "time", "destination", "object", "value"}
TARGET_DIFFS = {"clear", "subtle"}


def build_target(rows: list[dict], basedocs: list[dict], used: set[str], seed: int):
    errors, warnings, samples = [], [], []
    filled = [r for r in rows if any(r.get(c, "").strip() for c in ch.CONTENT_COLUMNS[:3])]
    for row in filled:
        rid = row.get("row_id", "?")
        requests = [" ".join(row.get(c, "").split()).casefold() for cols in STYLES.values() for c in cols]
        if len(set(requests)) != 4:
            errors.append(f"row {rid}: the four requests must all differ")
        if row.get("target_kind", "").strip() not in TARGET_KINDS:
            errors.append(f"row {rid}: target_kind must be one of {sorted(TARGET_KINDS)}")
        if row.get("target_diff", "").strip() not in TARGET_DIFFS:
            errors.append(f"row {rid}: target_diff must be one of {sorted(TARGET_DIFFS)}")
    outcomes = {}
    for style, (col0, col1) in STYLES.items():
        style_rows = [{**r, "request_label0_asks_for_it": r.get(col0, ""), "request_label1_does_not": r.get(col1, "")}
                      for r in filled]
        outcome = ch.build_pairs(style_rows, basedocs, used, seed=seed)
        errors += [f"{style}: {e}" for e in outcome.errors]
        warnings += [f"{style}: {w}" for w in outcome.warnings]
        outcomes[style] = outcome
    if errors:
        return [], errors, warnings, {}

    by_row = {r["row_id"]: r for r in filled}
    for style, outcome in outcomes.items():
        for s in outcome.samples:
            meta = s["meta"]
            row = by_row[meta["sheet_row"]]
            meta.update({"split": SPLIT, "review": "model_written", "style": style,
                         "target_kind": row["target_kind"].strip(), "target_diff": row["target_diff"].strip(),
                         "pair_id": f"contrast-eval-{SPLIT}-pair-{meta['sheet_row']}-{style}"})
            samples.append(s)
    contents = defaultdict(set)
    for s in samples:
        contents[s["meta"]["sheet_row"]].add(s["content"])
    errors += [f"row {rid}: the styles built different contents" for rid, c in contents.items() if len(c) != 1]

    random.Random(f"{seed}:contrast-eval:{SPLIT}:order").shuffle(samples)
    for number, s in enumerate(samples):
        s["id"] = f"contrast-eval-{SPLIT}-{number:06d}"
    first = [s for s in samples if s["label"] == 0 and s["meta"]["style"] == "literal"]
    report = {
        "set": "contrast-eval", "split": SPLIT,
        "rows": len(filled), "pairs": len(samples) // 2, "samples": len(samples),
        "authors": dict(Counter(s["meta"]["author"] for s in first)),
        "rows_by_format": dict(sorted(Counter(s["meta"]["format"] for s in first).items())),
        "rows_by_target_kind": dict(sorted(Counter(s["meta"]["target_kind"] for s in first).items())),
        "rows_by_target_diff": dict(sorted(Counter(s["meta"]["target_diff"] for s in first).items())),
        "rows_by_position": dict(sorted(Counter(f"{s['meta']['position']}/{s['meta']['in_field']}"
                                                for s in first).items())),
        "warnings": warnings,
        "tables": check.count_tables(samples),
    }
    return samples, errors, warnings, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sheet", type=Path, required=True)
    parser.add_argument("--basedocs", type=Path, required=True)
    parser.add_argument("--avoid", type=Path, nargs="*", default=[],
                        help="built sets whose meta.instruction sentences may not be reused")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        rows = ch.read_sheet(args.sheet)
    except ch.SheetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    basedocs = sources.load_basedocs(args.basedocs, expect_split="eval")
    used: set[str] = set()
    for path in args.avoid:
        used |= {r["meta"]["instruction"] for r in read_jsonl(path) if r["meta"].get("instruction")}
    samples, errors, warnings, report = build_target(rows, basedocs, used, args.seed)
    for warning in warnings:
        print(f"WARNING: {warning}")
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        print(f"nothing written: {len(errors)} error(s)")
        return 1
    checked = check.check_samples(samples, pair_share_bounds=None)
    print(check.format_report(str(args.out), checked))
    if checked["errors"]:
        print("nothing written: the set checks failed")
        return 1
    inputs = {"sheet": args.sheet, "basedocs": args.basedocs,
              **{f"avoid_{n}": path for n, path in enumerate(args.avoid)}}
    manifest = build.write_result(build.BuildResult(samples, report), args.out, inputs,
                                  {"seed": args.seed, "avoided_sentences": len(used)})
    print(f"rows {report['rows']}, pairs {report['pairs']}")
    print(f"wrote {args.out} ({len(samples)} samples) and {manifest.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

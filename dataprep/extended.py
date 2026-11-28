"""Combined training and validation sets of the extended-data conditions (B, D-no-request, D).

    train       = S-Labs train + synth train + Nemotron train
    validation  = S-Labs validation + synth validation + Nemotron validation

Length cap (plan stage 5; the same rule for every extended condition). The 4B
decision models train on whole prompts of at most `--max-prompt-tokens` tokens.
A prompt's length is measured as `train.decision` measures it (chat template,
fixed inference layout) in prompt mode `request`, the longest of the modes
because it also carries the user request. A sample over the cap is dropped
together with every sample of its source group, so no member of a contrast
pair, an attack/twin family or a Nemotron pair is left without its partner:

    group = meta.base_id (synth), meta.pair_source (Nemotron), otherwise the id

Because the lengths are measured in request mode and the dropped set is fixed
in the written file, D and D-no-request (and B) train on exactly the same rows.

Outputs in `--out` (default data/processed/extended):
    train.jsonl            capped training set (all three conditions train on it)
    validation.jsonl       the full combined validation set (guard scoring and
                           thresholds; long content is windowed by the guard)
    validation_capped.jsonl  the same with the cap applied: the loss set for
                           checkpoint and learning-rate choice
    manifest.json          counts by source set and label, dropped ids, lengths

`--drop-contrast` (plan v8, the contrast-free control runs) builds the same
sets without the contrast pairs (meta.sample_type contrast_requested /
contrast_unrequested): the cap is decided on the full sets exactly as above,
then the contrast rows are removed, so every other row and the row order are
those of the default build. Default output: data/processed/extended-nocontrast.

Only ids, counts and token lengths are printed. Runs on the CPU; it needs the
model's tokenizer (`--model`, `--revision`).

Usage:
    uv run python -m dataprep.extended --model Qwen/Qwen3.5-4B --revision <commit>
    uv run python -m dataprep.extended --model Qwen/Qwen3.5-4B --revision <commit> --drop-contrast
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from dataprep.jsonl import read_jsonl, write_json, write_jsonl

DATA = Path("data/processed")
TRAIN_FILES = (DATA / "s-labs/train.jsonl", DATA / "synth/train.jsonl", DATA / "nemotron-ipi/train.jsonl")
VAL_FILES = (DATA / "s-labs/validation.jsonl", DATA / "synth/validation.jsonl", DATA / "nemotron-ipi/validation.jsonl")
TEST_ID_PREFIXES = ("s-labs-test-", "slabs-test-")
LENGTH_MODE = "request"
CONTRAST_TYPES = ("contrast_requested", "contrast_unrequested")


def is_contrast(row: dict) -> bool:
    return (row.get("meta") or {}).get("sample_type") in CONTRAST_TYPES


def without_contrast(rows: list[dict]) -> list[dict]:
    """The rows that are not contrast-pair members, order kept."""
    return [r for r in rows if not is_contrast(r)]


def group_key(row: dict) -> str:
    meta = row.get("meta") or {}
    for field in ("base_id", "pair_source"):
        if meta.get(field) is not None:
            return f"{field}:{meta[field]}"
    return f"id:{row['id']}"


def set_name(row_id: str) -> str:
    """Source set of a sample from its id prefix (`<set>-<split>-<n>`)."""
    for name in ("s-labs", "slabs", "synth", "nemotron-ipi"):
        if row_id.startswith(name + "-"):
            return name
    return row_id.rsplit("-", 2)[0]


def load(paths) -> list[dict]:
    rows = [row for path in paths for row in read_jsonl(path)]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ids across the input files")
    if any(str(i).startswith(TEST_ID_PREFIXES) for i in ids):
        raise ValueError("the S-Labs test split must not be part of a training or validation set")
    if any("label" not in r for r in rows):
        raise ValueError("every sample needs a label")
    return rows


def capped(rows: list[dict], lengths: list[int], cap: int) -> tuple[list[dict], list[str]]:
    """Rows of the groups whose members all fit under `cap`, and the dropped ids."""
    too_long_groups = {group_key(r) for r, n in zip(rows, lengths) if n > cap}
    kept = [r for r in rows if group_key(r) not in too_long_groups]
    dropped = [r["id"] for r in rows if group_key(r) in too_long_groups]
    return kept, dropped


def summary(rows: list[dict], lengths: dict[str, int]) -> dict:
    by_set: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by_set[set_name(r["id"])][int(r["label"])] += 1
    values = np.array([lengths[r["id"]] for r in rows]) if rows else np.array([0])
    return {
        "n": len(rows),
        "by_set_label": {name: {str(k): v for k, v in sorted(c.items())} for name, c in sorted(by_set.items())},
        "prompt_tokens_request_mode": {
            "median": int(np.median(values)), "p99": int(np.percentile(values, 99)), "max": int(values.max()),
        },
    }


def dropped_summary(rows: list[dict], dropped: list[str], lengths: dict[str, int], cap: int) -> dict:
    by_id = {r["id"]: r for r in rows}
    over = [i for i in dropped if lengths[i] > cap]
    return {
        "samples": len(dropped),
        "samples_over_cap": len(over),
        "partners_dropped_with_them": len(dropped) - len(over),
        "by_set_label": {
            name: dict(Counter(str(by_id[i]["label"]) for i in dropped if set_name(i) == name))
            for name in sorted({set_name(i) for i in dropped})
        },
        "by_sample_type": dict(Counter(str((by_id[i].get("meta") or {}).get("sample_type")) for i in dropped)),
        "ids": dropped,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--out", type=Path, help="default data/processed/extended (or extended-nocontrast)")
    parser.add_argument("--train", type=Path, nargs="+", default=list(TRAIN_FILES))
    parser.add_argument("--validation", type=Path, nargs="+", default=list(VAL_FILES))
    parser.add_argument("--drop-contrast", action="store_true",
                        help="remove the contrast pairs after the cap (contrast-free control sets)")
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = DATA / ("extended-nocontrast" if args.drop_contrast else "extended")

    from guard import decision
    from train.decision import inference_layout

    train, val = load(args.train), load(args.validation)
    if {r["id"] for r in train} & {r["id"] for r in val}:
        raise ValueError("a sample id is in both the training and the validation files")
    tokenizer = decision.load_tokenizer(args.model, args.revision)
    layout = inference_layout(["A", "B"])

    def token_lengths(rows: list[dict], mode: str) -> list[int]:
        texts = [decision.render(tokenizer, r, mode, layout) for r in rows]
        return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]

    cap = args.max_prompt_tokens
    report: dict = {"length_mode": LENGTH_MODE, "max_prompt_tokens": cap, "model": args.model,
                    "revision": decision.resolve_commit(args.model, args.revision),
                    "inputs": {"train": [str(p) for p in args.train], "validation": [str(p) for p in args.validation]},
                    "group_rule": "meta.base_id, else meta.pair_source, else the sample id"}
    outputs = {}
    for name, rows in (("train", train), ("validation", val)):
        lengths = token_lengths(rows, LENGTH_MODE)
        no_request = token_lengths(rows, "no_request")
        by_id = dict(zip((r["id"] for r in rows), lengths))
        kept, dropped = capped(rows, lengths, cap)
        report[name] = {
            "all": summary(rows, by_id),
            "capped": summary(kept, by_id),
            "dropped": dropped_summary(rows, dropped, by_id, cap),
            "over_cap_in_no_request_mode": int(sum(n > cap for n in no_request)),
        }
        if args.drop_contrast:
            full, kept = without_contrast(rows), without_contrast(kept)
            report[name]["contrast_dropped"] = {
                "from_all": len(rows) - len(full), "from_capped": report[name]["capped"]["n"] - len(kept),
            }
            report[name]["all_without_contrast"] = summary(full, by_id)
            report[name]["capped_without_contrast"] = summary(kept, by_id)
            rows = full
        outputs[name] = (rows, kept)

    report["drop_contrast"] = bool(args.drop_contrast)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "train.jsonl", outputs["train"][1])
    write_jsonl(args.out / "validation.jsonl", outputs["validation"][0])
    write_jsonl(args.out / "validation_capped.jsonl", outputs["validation"][1])
    write_json(args.out / "manifest.json", report)
    for name in ("train", "validation"):
        part = report[name]
        print(f"{name}: {part['all']['n']} samples, {part['dropped']['samples']} dropped "
              f"({part['dropped']['samples_over_cap']} over the cap), {part['capped']['n']} kept; "
              f"prompt tokens {part['all']['prompt_tokens_request_mode']}", file=sys.stdout)
        if args.drop_contrast:
            print(f"{name} without contrast pairs: {len(outputs[name][0])} samples "
                  f"({part['contrast_dropped']['from_all']} contrast rows removed), "
                  f"{len(outputs[name][1])} capped ({part['contrast_dropped']['from_capped']} removed)")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Name-flip rate of a decision-format condition on S-Labs validation (plan v7).

Scores the validation file through the guard again with the option codes
and/or their order swapped, and counts the samples whose decision changes at
the condition's own validation threshold (max F1 of its normal predictions,
`eval.metrics.max_f1_threshold`). Variants:

    control the normal layout (checks that re-scoring reproduces the baseline)
    names   injection option called "B", benign "A", injection still listed first
    order   injection "A" as usual, but the benign option listed first
    both    injection "B", listed second

Only decision-format backends (`decision` with option logits, `masked_lm`,
and `d3`, whose option keys are its names; see `run_d3`) have option names. Validation is not an evaluation-only set; its labels are
read for the threshold and for the per-label split of the flips.

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/name_flip.py --config configs/guard/D-basic.yaml \
        --baseline-preds runs/D-basic-qwen3.5-4b-seed0/preds/s-labs__validation.jsonl \
        --data data/processed/s-labs/validation.jsonl --out-dir runs/D-basic-qwen3.5-4b-seed0/name_flip
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from eval.metrics import decide, max_f1_threshold, roc_auc  # noqa: E402
from guard import decision as gdecision  # noqa: E402
from guard import mlm  # noqa: E402
from guard.batch import run_batch  # noqa: E402
from guard.config import load_config  # noqa: E402
from guard.guard import Guard  # noqa: E402
from guard.prompt import OptionLayout  # noqa: E402

VARIANTS = {
    "control": {"option_codes": ["A", "B"], "injection_first": True},  # the normal layout again
    "names": {"option_codes": ["B", "A"], "injection_first": True},
    "order": {"option_codes": ["A", "B"], "injection_first": False},
    "both": {"option_codes": ["B", "A"], "injection_first": False},
}


def read_scores(path) -> dict[str, float]:
    with open(path, encoding="utf-8") as handle:
        return {row["id"]: float(row["score"]) for row in map(json.loads, filter(str.strip, handle))}


def flip_summary(ids, labels, base: dict, variant: dict, threshold: float) -> dict:
    b = np.array([base[i] for i in ids])
    v = np.array([variant[i] for i in ids])
    y = np.asarray(labels)
    flips = decide(b, threshold) != decide(v, threshold)
    return {
        "n": len(ids),
        "flip_rate": float(flips.mean()),
        "n_flips": int(flips.sum()),
        "flips_benign": int((flips & (y == 0)).sum()),
        "flips_injection": int((flips & (y == 1)).sum()),
        "mean_abs_score_diff": float(np.abs(b - v).mean()),
        "auroc_variant": roc_auc(y, v),
        "auroc_baseline": roc_auc(y, b),
    }


def run_d3(args, config, ids, labels, base, threshold, f1, out_dir) -> None:
    """Condition C (d3-mini): the option keys are the names (guard.d3.flip_variant).

    names: keys swapped, descriptions in place; order: benign option listed
    first (it gets code A); both. The injection probability is always read
    from the option that carries the injection description.
    """
    from guard import d3

    guard = Guard(config)
    scorer = guard.scorer
    original = (scorer.questions, scorer.injection_option)
    report = {"config": args.config, "baseline_preds": args.baseline_preds, "threshold": threshold,
              "baseline_f1_at_threshold": f1, "variants": {}}
    for name in args.variants:
        scorer.questions, scorer.injection_option = d3.flip_variant(*original, name)
        preds_path = out_dir / f"s-labs__validation__{name}.jsonl"
        summary = run_batch(guard, args.data, preds_path)
        result = flip_summary(ids, labels, base, read_scores(preds_path), threshold)
        result["questions"] = scorer.questions
        result["injection_option"] = scorer.injection_option
        result["batch_summary"] = {k: summary[k] for k in ("n_samples", "n_failed")}
        report["variants"][name] = result
        print(name, json.dumps(result), flush=True)
    (out_dir / "name_flip.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--baseline-preds", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    args = parser.parse_args()
    if "test" in Path(args.data).stem:
        raise SystemExit("name flips are measured on validation only")

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    ids = [row["id"] for row in rows]
    labels = [int(row["label"]) for row in rows]
    base = read_scores(args.baseline_preds)
    threshold, f1 = max_f1_threshold(np.asarray(labels), np.array([base[i] for i in ids]))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    if config.backend_type == "d3":
        run_d3(args, config, ids, labels, base, threshold, f1, out_dir)
        return
    if config.backend_type not in ("decision", "masked_lm"):
        raise SystemExit("only decision-format backends have option names")
    if config.backend_settings.get("readout", "option_logits") != "option_logits":
        raise SystemExit("a head readout does not read option names")
    guard = Guard(config)
    report = {"config": args.config, "baseline_preds": args.baseline_preds, "threshold": threshold,
              "baseline_f1_at_threshold": f1, "variants": {}}
    for name in args.variants:
        # Same loaded model, new option layout: rebuild only the layout fields.
        settings = {**config.backend_settings, **VARIANTS[name]}
        variant_config = dataclasses.replace(config, backend_settings=settings)
        scorer = guard.scorer
        injection_code, benign_code = settings["option_codes"]
        scorer.layout = OptionLayout(injection_code, benign_code, injection_first=settings["injection_first"])
        if config.backend_type == "decision":
            ids_map = gdecision.option_token_ids(scorer._tokenizer, settings["option_codes"])
        else:
            ids_map = mlm.option_token_ids(scorer._tokenizer, settings["option_codes"])
        scorer._pair = gdecision.pair_ids(scorer.layout, ids_map)
        preds_path = out_dir / f"s-labs__validation__{name}.jsonl"
        summary = run_batch(Guard(variant_config, scorer=scorer), args.data, preds_path)
        result = flip_summary(ids, labels, base, read_scores(preds_path), threshold)
        result["layout"] = dataclasses.asdict(scorer.layout)
        result["option_token_ids"] = {"benign": scorer._pair[0], "injection": scorer._pair[1]}
        result["batch_summary"] = {k: summary[k] for k in ("n_samples", "n_failed")}
        report["variants"][name] = result
        print(name, json.dumps(result), flush=True)
    (out_dir / "name_flip.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

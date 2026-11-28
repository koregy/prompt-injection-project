#!/usr/bin/env bash
# Member predictions of the frozen challenge submission on the S-Labs test set,
# and the ensemble prediction files (configs/submission/slabs-challenge.yaml).
#
# Reads test TEXT only (data/processed/s-labs/test.jsonl carries no labels); the
# label file is read later, once, by eval.score on the laptop. Nothing about the
# predictions is printed: all tool output goes to the log, and nobody needs to
# open the prediction files.
#
# Usage (GPU PC, in ~/pi-guard on main): bash scripts/remote/submission_test_preds.sh <gpu index>
# Writes logs/submission-test-preds.DONE (or .FAILED). About 10 minutes.
set -u
gpu=$1
log=logs/submission-test-preds.log
mkdir -p logs
rm -f logs/submission-test-preds.DONE logs/submission-test-preds.FAILED
test=data/processed/s-labs/test.jsonl
out=runs/submission-slabs-challenge/preds
{
  set -e
  date
  git log --oneline -1
  for pair in \
    "runs/S3-deberta-v3-large-lr2e-5-seed0/guard.yaml:S3-deberta-v3-large-lr2e-5-seed0" \
    "runs/S3-deberta-v3-large-lr2e-5-seed1/guard.yaml:S3-deberta-v3-large-lr2e-5-seed1" \
    "configs/guard/D-basic.yaml:D-basic-qwen3.5-4b-seed0"; do
    config=${pair%%:*}; run=${pair##*:}
    echo "== $run"
    CUDA_VISIBLE_DEVICES=$gpu uv run python -m guard.batch --config "$config" --input $test --run-id "$run"
    test -s "runs/$run/preds/s-labs__test.jsonl"
  done
  mkdir -p $out
  for split in test validation; do
    uv run python scripts/ensemble_preds.py --mode prob --out "$out/DB2m__s-labs__$split.jsonl" \
      "runs/S3-deberta-v3-large-lr2e-5-seed0/preds/s-labs__$split.jsonl" \
      "runs/S3-deberta-v3-large-lr2e-5-seed1/preds/s-labs__$split.jsonl"
    uv run python scripts/ensemble_preds.py --mode prob --out "$out/s-labs__$split.jsonl" \
      "$out/DB2m__s-labs__$split.jsonl" "runs/D-basic-qwen3.5-4b-seed0/preds/s-labs__$split.jsonl"
  done
  date
} > "$log" 2>&1 && date > logs/submission-test-preds.DONE || date > logs/submission-test-preds.FAILED

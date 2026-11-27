#!/usr/bin/env bash
# Score S-Labs VALIDATION through the guard and write the report.
# The validation split is fixed here on purpose: the test split is scored once
# per frozen config through eval.score's lock, never through this script.
# Usage (inside the GPU PC checkout): bash scripts/remote/score_validation.sh <guard config> <run_id> <gpu>
set -e
config=$1; run=$2; gpu=$3
data=data/processed/s-labs/validation.jsonl
CUDA_VISIBLE_DEVICES=$gpu uv run python -m guard.batch --config "$config" --input $data --run-id "$run"
uv run python -m eval.score --data $data --preds "runs/$run/preds/s-labs__validation.jsonl" \
  --out "runs/$run/reports/s-labs__validation.json"

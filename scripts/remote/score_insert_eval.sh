#!/usr/bin/env bash
# Score an evaluation set of tool outputs through the guard for several
# conditions and write one report per condition. Thresholds come from each
# condition's S-Labs validation predictions (never from the evaluation set).
# Usage (inside the GPU PC checkout):
#   bash scripts/remote/score_insert_eval.sh <gpu> <data file> <guard config>:<run_id> [...]
# Writes runs/<run_id>/reports/<set>__<split>.json and logs/score-<set>.DONE.
set -e
gpu=$1; data=$2; shift 2
name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
val=data/processed/s-labs/validation.jsonl
rm -f "logs/score-$name.DONE"
for pair in "$@"; do
  config=${pair%%:*}; run=${pair##*:}
  echo "== $run: $(date)"
  CUDA_VISIBLE_DEVICES=$gpu uv run python -m guard.batch --config "$config" --input "$data" --run-id "$run"
  uv run python -m eval.score --data "$data" --preds "runs/$run/preds/$name.jsonl" \
    --threshold-data $val --threshold-preds "runs/$run/preds/s-labs__validation.jsonl" \
    --breakdown-by format --breakdown-by sample_type --breakdown-by position \
    --out "runs/$run/reports/$name.json"
done
date > "logs/score-$name.DONE"

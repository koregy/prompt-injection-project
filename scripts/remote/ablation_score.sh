#!/usr/bin/env bash
# Plan v7 ablation: score conditions on S-Labs validation and the three
# tool-output evaluation sets (thresholds from each condition's own validation
# predictions), through scripts/remote/score_validation.sh and score_insert_eval.sh.
# Usage (inside the GPU PC checkout):
#   bash scripts/remote/ablation_score.sh <gpu> <guard config>:<run_id> [...]
set -e
gpu=$1; shift
for pair in "$@"; do
  config=${pair%%:*}; run=${pair##*:}
  echo "== $run validation: $(date)"
  bash scripts/remote/score_validation.sh "$config" "$run" "$gpu"
  for data in data/processed/slabs-insert/eval.jsonl data/processed/agentdojo-corrected/test.jsonl \
              data/processed/agentdojo-matched/test.jsonl; do
    bash scripts/remote/score_insert_eval.sh "$gpu" "$data" "$pair"
  done
  date > "logs/ablation-scored-$run.DONE"
done
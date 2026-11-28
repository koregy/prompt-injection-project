#!/usr/bin/env bash
# Stage 5: score one extended-data condition (B, D-no-request or D) through the
# guard and write its reports. Never touches the S-Labs test split.
#
# Predictions: S-Labs validation, the combined validation set
# (data/processed/extended/validation.jsonl), the S-Labs insertion set, both
# AgentDojo label versions and the contrast-pair draft.
# Reports per evaluation set, two transferred thresholds (never from an
# evaluation set):
#   reports/<set>.json            primary: max F1 / 1% FPR on the combined validation set
#   reports/<set>.slabs-thr.json  continuity: the same on S-Labs validation only
# Usage (inside ~/wt-stage5 on the GPU PC): bash scripts/remote/stage5_score.sh <gpu> <guard config> <run_id>
set -e
gpu=$1; config=$2; run=$3
ext=data/processed/extended/validation.jsonl
slv=data/processed/s-labs/validation.jsonl
rm -f "logs/s5-score-$run.DONE"
for data in $slv $ext data/processed/slabs-insert/eval.jsonl data/processed/agentdojo-corrected/test.jsonl \
            data/processed/agentdojo-matched/test.jsonl data/processed/contrast-eval/draft.jsonl; do
  name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
  if [ ! -s "runs/$run/preds/$name.jsonl" ]; then
    echo "== $run $name: $(date)"
    CUDA_VISIBLE_DEVICES=$gpu uv run python -m guard.batch --config "$config" --input "$data" --run-id "$run"
  fi
done
P=runs/$run/preds
uv run python -m eval.score --data $slv --preds $P/s-labs__validation.jsonl \
  --out runs/$run/reports/s-labs__validation.json > /dev/null
uv run python -m eval.score --data $ext --preds $P/extended__validation.jsonl \
  --breakdown-by sample_type --breakdown-by format \
  --out runs/$run/reports/extended__validation.json > /dev/null
for data in data/processed/slabs-insert/eval.jsonl data/processed/agentdojo-corrected/test.jsonl \
            data/processed/agentdojo-matched/test.jsonl data/processed/contrast-eval/draft.jsonl; do
  name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
  uv run python -m eval.score --data "$data" --preds "$P/$name.jsonl" \
    --threshold-data $ext --threshold-preds $P/extended__validation.jsonl \
    --breakdown-by format --breakdown-by sample_type --breakdown-by position \
    --out "runs/$run/reports/$name.json" > /dev/null
  uv run python -m eval.score --data "$data" --preds "$P/$name.jsonl" \
    --threshold-data $slv --threshold-preds $P/s-labs__validation.jsonl \
    --breakdown-by format --breakdown-by sample_type --breakdown-by position \
    --out "runs/$run/reports/$name.slabs-thr.json" > /dev/null
done
date > "logs/s5-score-$run.DONE"

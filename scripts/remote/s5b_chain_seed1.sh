#!/usr/bin/env bash
# Stage 5b, GPU job (step F): seed 1 of a stage 5 decision condition (D or D-noreq,
# with contrast pairs, the stage 5 config with seed 1), every evaluated adapter
# kept; then predictions of the adapters at steps 1059 and 2822 and at the run's
# own best step on the combined validation set, the S-Labs insertion set,
# AgentDojo (corrected labels) and the contrast draft. S-Labs validation
# predictions are the combined-validation predictions filtered to its ids (it is
# a subset, scored row by row: the scores are identical, checked on stage 5 D).
# Prediction folders: runs/<run>-step<step>/preds.
# Usage: bash scripts/remote/s5b_chain_seed1.sh <gpu> D|D-noreq
set -e
gpu=$1; cond=$2
run=$cond-qwen3.5-4b-seed1
rm -f logs/s5b-$cond-seed1-train.DONE logs/s5b-$cond-seed1-score.DONE
echo "== train $run on GPU $gpu: $(date)"
if [ ! -s runs/$run/run_info.json ]; then
  CUDA_VISIBLE_DEVICES=$gpu uv run python -m train.decision --config configs/train/$cond.yaml \
    --seed 1 --run-id $run --save-every-eval
fi
date > logs/s5b-$cond-seed1-train.DONE
best=$(python3 -c "import json; print(json.load(open('runs/$run/run_info.json'))['best']['step'])")
echo "best step: $best"
for step in $(printf '%s\n' 1059 2822 $best | sort -nu); do
  [ -d runs/$run/checkpoint-$step ] || { echo "no checkpoint-$step"; exit 1; }
  bash scripts/remote/s5b_score.sh $gpu configs/guard/$cond.yaml runs/$run/checkpoint-$step $run-step$step \
    data/processed/extended/validation.jsonl data/processed/agentdojo-corrected/test.jsonl \
    data/processed/contrast-eval/draft.jsonl data/processed/contrast-eval/human.jsonl data/processed/slabs-insert/eval.jsonl \
    data/processed/tau-bench-matched/test.jsonl data/processed/agentdojo-replay/test.jsonl
  uv run python scripts/filter_preds.py runs/$run-step$step/preds/extended__validation.jsonl \
    data/processed/s-labs/validation.jsonl runs/$run-step$step/preds/s-labs__validation.jsonl
done
date > logs/s5b-$cond-seed1-score.DONE
echo "== done: $(date)"

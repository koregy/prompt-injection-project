#!/usr/bin/env bash
# Stage 5b, GPU job: D-noreq without contrast pairs (seed 0, every evaluated
# adapter kept), then its predictions on the stage 5 sets.
# Usage: bash scripts/remote/s5b_chain_dnc.sh <gpu>
set -e
gpu=$1
run=D-noreq-nocontrast-qwen3.5-4b-seed0
rm -f logs/s5b-dnc-train.DONE logs/s5b-dnc-score.DONE
echo "== train $run on GPU $gpu: $(date)"
if [ ! -s runs/$run/run_info.json ]; then
  CUDA_VISIBLE_DEVICES=$gpu uv run python -m train.decision --config configs/train/D-noreq-nocontrast.yaml
fi
date > logs/s5b-dnc-train.DONE
bash scripts/remote/s5b_score.sh $gpu configs/guard/D-noreq.yaml runs/$run/adapter $run \
  data/processed/s-labs/validation.jsonl data/processed/extended/validation.jsonl \
  data/processed/slabs-insert/eval.jsonl data/processed/agentdojo-corrected/test.jsonl \
  data/processed/agentdojo-matched/test.jsonl data/processed/contrast-eval/draft.jsonl \
  data/processed/contrast-eval/human.jsonl
date > logs/s5b-dnc-score.DONE
echo "== done: $(date)"

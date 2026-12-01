#!/usr/bin/env bash
# Track W (plan v12): one mixing ratio alpha of one seed 1 checkpoint pair.
#   1. merged adapter W(alpha) = W_base + (1 - alpha) dW_Dnoreq + alpha dW_D
#      (train.merge_weights lora: one rank-64 adapter, no cross terms), built on the CPU;
#   2. predictions in REQUEST prompt mode (D's guard config, configs/guard/D.yaml,
#      with only the adapter replaced), through the stage 5b scoring path
#      (scripts/remote/s5b_score.sh -> guard.batch);
#   3. S-Labs validation predictions filtered from extended/validation, as stage 5b
#      did (scripts/remote/s5b_chain_seed1.sh: a subset scored row by row).
# The stage 5b adapters are read in place and never written.
# Output: runs/track-w/step<step>/a<alpha>/{adapter,guard.yaml,preds,guard_logs}.
# Usage (inside ~/wt-track-w): bash scripts/remote/track_w_score.sh <gpu> <step> <alpha>
set -e
gpu=$1; step=$2; alpha=$3
S=${STAGE5B_RUNS:-$HOME/wt-stage5b/runs}
A=$(printf '%.2f' "$alpha")
run=track-w/step$step/a$A
dir=runs/$run
N=$S/D-noreq-qwen3.5-4b-seed1/checkpoint-$step
D=$S/D-qwen3.5-4b-seed1/checkpoint-$step
[ -s $N/adapter_model.safetensors ] && [ -s $D/adapter_model.safetensors ] || { echo "missing checkpoint $N or $D"; exit 1; }
if [ ! -s $dir/adapter/merge_info.json ]; then  # merge_info.json is written last
  rm -rf $dir/adapter
  echo "== merge alpha $A: $(date)"
  CUDA_VISIBLE_DEVICES= uv run python -m train.merge_weights lora --a $N --b $D --alpha "$alpha" --out $dir/adapter
fi
bash scripts/remote/s5b_score.sh "$gpu" configs/guard/D.yaml $dir/adapter $run \
  data/processed/extended/validation.jsonl data/processed/contrast-eval/human.jsonl \
  data/processed/tau-bench-matched/test.jsonl data/processed/agentdojo-corrected/test.jsonl \
  data/processed/agentdojo-replay/test.jsonl
uv run python scripts/filter_preds.py $dir/preds/extended__validation.jsonl \
  data/processed/s-labs/validation.jsonl $dir/preds/s-labs__validation.jsonl
date > $dir/SCORED
echo "== done alpha $A: $(date)"

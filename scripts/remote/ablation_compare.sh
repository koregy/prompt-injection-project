#!/usr/bin/env bash
# Plan v7 ablation: paired comparisons (eval.score --compare-preds) for the five
# contrasts on S-Labs validation and the three tool-output sets. Main minus
# compare; transferred thresholds from each condition's own validation preds.
# Usage (inside ~/wt-ablation on the GPU PC, CPU only): bash scripts/remote/ablation_compare.sh
set -e
P=~/pi-guard/runs
A=$P/A-modernbert-large-lr2e-5-seed0
D=$P/D-basic-qwen3.5-4b-seed0
AD=runs/A-decision-modernbert-large-lr2e-5-seed0
QH=runs/Q-head-qwen3.5-4b-seed0
QHP=runs/Q-head-prompt-qwen3.5-4b-seed0
JD=runs/judge-D-basic-prompt-qwen3.5-4b
val=data/processed/s-labs/validation.jsonl
out=runs/ablation-compare
mkdir -p $out
# name main compare: main minus compare
for contrast in "backbone $QH $A" "prompt $QHP $QH" "readout $D $QHP" "small_encoder_format $AD $A" "training $D $JD"; do
  set -- $contrast; name=$1; main=$2; other=$3
  uv run python -m eval.score --data $val --preds $main/preds/s-labs__validation.jsonl \
    --compare-preds $other/preds/s-labs__validation.jsonl --out $out/${name}__s-labs__validation.json > /dev/null
  for data in data/processed/slabs-insert/eval.jsonl data/processed/agentdojo-corrected/test.jsonl \
              data/processed/agentdojo-matched/test.jsonl; do
    set_name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
    uv run python -m eval.score --data $data --preds $main/preds/$set_name.jsonl \
      --threshold-data $val --threshold-preds $main/preds/s-labs__validation.jsonl \
      --compare-preds $other/preds/$set_name.jsonl --compare-threshold-preds $other/preds/s-labs__validation.jsonl \
      --out $out/${name}__$set_name.json > /dev/null
  done
  echo "done $name"
done
date > logs/ablation-compare.DONE
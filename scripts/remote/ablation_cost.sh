#!/usr/bin/env bash
# Plan v7 ablation: cost benchmark of every condition and name-flip rates.
# Usage (inside ~/wt-ablation): bash scripts/remote/ablation_cost.sh <gpu> cost|flip
# The cost numbers are valid only on an otherwise idle GPU: the script waits
# until the GPU shows less than 600 MB in use, and benchmark_cost.py records
# the load during each measurement.
set -e
gpu=$1; what=$2; only=$3   # optional: space-separated condition names for cost
out=runs/cost-benchmark
mkdir -p $out
idle() { until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $gpu | tr -d ' ')" -lt 600 ]; do sleep 60; done; }
case $what in
  cost)
    for pair in A:configs/guard/A.yaml A-window:configs/guard/A-window.yaml A-decision:configs/guard/A-decision.yaml \
                Q-head:configs/guard/Q-head.yaml Q-head-prompt:configs/guard/Q-head-prompt.yaml \
                D-basic:configs/guard/D-basic.yaml judge:configs/guard/judge-D-basic-prompt.yaml; do
      name=${pair%%:*}; config=${pair##*:}
      if [ -n "$only" ] && [[ " $only " != *" $name "* ]]; then continue; fi
      idle
      echo "== $name $(date)"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
      CUDA_VISIBLE_DEVICES=$gpu uv run python scripts/benchmark_cost.py measure --config $config --name $name \
        --text-file data/processed/basedocs/eval.jsonl --token-file data/processed/s-labs/validation.jsonl \
        --out $out/$name.json > logs/cost-$name.log 2>&1
    done
    uv run python scripts/benchmark_cost.py collect --out $out/training.json \
      ~/pi-guard/runs/A-modernbert-large-lr2e-5-seed0 runs/A-decision-modernbert-large-lr2e-5-seed0 \
      runs/Q-head-qwen3.5-4b-seed0 runs/Q-head-prompt-qwen3.5-4b-seed0 ~/pi-guard/runs/D-basic-qwen3.5-4b-seed0
    ;;
  flip)
    val=data/processed/s-labs/validation.jsonl
    for triple in "configs/guard/D-basic.yaml ~/pi-guard/runs/D-basic-qwen3.5-4b-seed0 runs/D-basic-qwen3.5-4b-seed0" \
                  "configs/guard/A-decision.yaml runs/A-decision-modernbert-large-lr2e-5-seed0 runs/A-decision-modernbert-large-lr2e-5-seed0" \
                  "configs/guard/judge-D-basic-prompt.yaml runs/judge-D-basic-prompt-qwen3.5-4b runs/judge-D-basic-prompt-qwen3.5-4b"; do
      set -- $triple; config=$1; base=$(eval echo $2); dest=$3
      CUDA_VISIBLE_DEVICES=$gpu uv run python scripts/name_flip.py --config $config \
        --baseline-preds $base/preds/s-labs__validation.jsonl --data $val --out-dir $dest/name_flip \
        > logs/flip-$(basename $dest).log 2>&1
    done
    ;;
esac
date > logs/ablation-$what.DONE
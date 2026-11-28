#!/usr/bin/env bash
# Plan v8 stage 1c, part B: generating judge vs single-forward check, one GPU,
# one session. Order: D-basic single forward (guard path, benchmark_cost.py),
# judge generating (verdict, then reason, benchmark_generate.py), judge single
# forward, D-basic single forward again (drift check).
# Usage (inside ~/wt-lowdata): bash scripts/remote/lowdata_latency.sh <gpu>
# Needs runs/D-basic-qwen3.5-4b-seed0/adapter (a link to ~/pi-guard's run).
set -eE
gpu=$1
out=runs/lowdata-latency
mkdir -p $out logs
trap 'date > logs/ld-latency.FAILED' ERR
rm -f logs/ld-latency.DONE logs/ld-latency.FAILED
state() {  # what runs on the GPUs right now
  { date; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
    tmux ls 2>/dev/null; } >> $out/gpu_state.log
  echo "--" >> $out/gpu_state.log
}
cost() {  # name config
  state
  CUDA_VISIBLE_DEVICES=$gpu uv run python scripts/benchmark_cost.py measure --config "$2" --name "$1" \
    --text-file data/processed/basedocs/eval.jsonl --token-file data/processed/s-labs/validation.jsonl \
    --out $out/$1.json > logs/ld-latency-$1.log 2>&1
}
cost D-basic configs/guard/D-basic.yaml
state
CUDA_VISIBLE_DEVICES=$gpu uv run python scripts/benchmark_generate.py --config configs/guard/judge-D-basic-prompt.yaml \
  --text-file data/processed/basedocs/eval.jsonl --out $out/judge-generate.json > logs/ld-latency-generate.log 2>&1
cost judge-forward configs/guard/judge-D-basic-prompt.yaml
cost D-basic-again configs/guard/D-basic.yaml
state
date > logs/ld-latency.DONE

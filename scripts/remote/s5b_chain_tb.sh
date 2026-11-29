#!/usr/bin/env bash
# Stage 5b, GPU job: tau-bench (TB-Matched) and the AgentDojo task-level replay.
#   1. The existing predictions of B, D-noreq and D on both sets (tau-bench lane,
#      ~/wt-taubench/runs) are copied into this checkout's runs/<run id>/preds.
#   2. Request swap on tau-bench through the existing D adapter (empty / foreign).
#   3. Every run named on the command line after the GPU is scored on both sets
#      (weights: runs/<run>/model for an encoder run, runs/<run>/adapter otherwise).
#   4. The tau-bench request-swap reports (CPU).
# Usage: bash scripts/remote/s5b_chain_tb.sh <gpu> [run ...]
set -e
gpu=$1; shift
TB=$HOME/wt-taubench/runs
P=$HOME/pi-guard/runs
tau=data/processed/tau-bench-matched/test.jsonl
replay=data/processed/agentdojo-replay/test.jsonl
rm -f logs/s5b-tb.DONE
for run in B-modernbert-large-lr5e-5-seed0 D-noreq-qwen3.5-4b-seed0 D-qwen3.5-4b-seed0; do
  mkdir -p runs/$run/preds
  for name in tau-bench-matched__test agentdojo-replay__test; do
    cp -n $TB/$run/preds/$name.jsonl $TB/$run/preds/$name.meta.json runs/$run/preds/
  done
done
uv run python -m dataprep.reqswap $tau
bash scripts/remote/s5b_score.sh $gpu configs/guard/D.yaml $P/D-qwen3.5-4b-seed0/adapter D-reqswap-qwen3.5-4b-seed0 \
  data/processed/reqswap/tau-bench-matched__empty.jsonl data/processed/reqswap/tau-bench-matched__foreign.jsonl
bash scripts/remote/s5b_reports.sh tb
for run in "$@"; do
  case $run in
    B-*) config=configs/guard/B.yaml; weights=runs/$run/model ;;
    D-noreq-*) config=configs/guard/D-noreq.yaml; weights=runs/$run/adapter ;;
    *) echo "unknown run $run"; exit 1 ;;
  esac
  bash scripts/remote/s5b_score.sh $gpu $config $weights $run $tau $replay
done
date > logs/s5b-tb.DONE

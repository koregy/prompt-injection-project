#!/usr/bin/env bash
# Stage 5b, GPU job after D-noreq-nocontrast: its tau-bench and AgentDojo-replay
# predictions, the E reports (CPU), then step F's seed-1 run of D-noreq.
# Waits for logs/s5b-dnc-score.DONE first (the GPU is reserved by the dispatcher
# only when this job starts, so start it after the D-noreq-nocontrast chain ends).
# Usage: bash scripts/remote/s5b_chain_post.sh <gpu>
set -e
gpu=$1
while [ ! -e logs/s5b-dnc-score.DONE ]; do sleep 60; done
bash scripts/remote/s5b_chain_tb.sh $gpu D-noreq-nocontrast-qwen3.5-4b-seed0
bash scripts/remote/s5b_reports.sh e > logs/s5b-rep-e.log 2>&1
bash scripts/remote/s5b_chain_seed1.sh $gpu D-noreq

#!/usr/bin/env bash
# Stage 1 sanity check: the untrained base model read through DecisionScorer on
# a seeded 400-sample subset of S-Labs VALIDATION (never the test split).
# Usage (inside the GPU PC checkout): bash scripts/remote/judge_sanity.sh <gpu>
set -e
gpu=$1
run=stage1-judge-sanity
subset=runs/$run/inputs/s-labs-val400/validation.jsonl
uv run python -I scripts/sample_split.py data/processed/s-labs/validation.jsonl "$subset" --n 400 --seed 0
CUDA_VISIBLE_DEVICES=$gpu uv run python -m guard.batch --config configs/guard/judge-sanity.yaml \
  --input "$subset" --run-id $run
uv run python -m eval.score --data "$subset" --preds runs/$run/preds/s-labs-val400__validation.jsonl \
  --out runs/$run/report__s-labs-val400__validation.json

#!/usr/bin/env bash
# Run all cross-validation folds of an encoder config one after another on one GPU.
# Usage (inside the GPU PC checkout): bash scripts/remote/cv_encoder.sh <config> <gpu> [extra args]
set -e
config=$1; gpu=$2; shift 2
for fold in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=$gpu uv run python -m train.encoder --config "$config" --cv-fold $fold "$@"
done

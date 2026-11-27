#!/usr/bin/env bash
# Helpers for S3 job chains on the GPU PC. Source this from a chain script that
# runs inside the checkout (e.g. ~/wt-s3) with CUDA_VISIBLE_DEVICES set.
#
#   full_train <run_id> <train config> [trainer args]
#       train on S-Labs train (validation picks the epoch), then score S-Labs
#       validation through the guard with a copy of configs/guard/A.yaml whose
#       model path points at the new run.
#   cv <run_id> <train config> [trainer args]
#       5-fold CV on S-Labs train (folds fixed by cv_seed, not by --seed).
set -eE  # -E: an ERR trap set by the chain also fires inside these functions

# GPU 0 is shared with other lanes: start a job only when the GPU is idle.
wait_idle() {
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' ')" -lt 2000 ]; do
    sleep 60
  done
}

full_train() {
  local run_id=$1 config=$2; shift 2
  if [ -s "runs/$run_id/preds/s-labs__validation.jsonl" ]; then echo "== skip $run_id (done)"; return; fi
  wait_idle
  echo "== $(date -Is) full_train $run_id $*"
  uv run python -m train.encoder --config "$config" --run-id "$run_id" "$@"
  sed "s#runs/A-modernbert-large-lr2e-5-seed0/model#runs/$run_id/model#" configs/guard/A.yaml > "runs/$run_id/guard.yaml"
  grep -q "runs/$run_id/model" "runs/$run_id/guard.yaml"
  uv run python -m guard.batch --config "runs/$run_id/guard.yaml" \
    --input data/processed/s-labs/validation.jsonl --run-id "$run_id"
}

cv() {
  local run_id=$1 config=$2; shift 2
  for fold in 0 1 2 3 4; do
    if [ -s "runs/$run_id/oof/fold$fold.jsonl" ]; then echo "== skip $run_id fold $fold (done)"; continue; fi
    wait_idle
    echo "== $(date -Is) cv $run_id fold $fold $*"
    uv run python -m train.encoder --config "$config" --run-id "$run_id" --cv-fold $fold "$@"
  done
}

#!/usr/bin/env bash
# 5-fold CV of condition D-basic, one fold after another on one GPU.
# Run inside the checkout, detached, with CUDA_VISIBLE_DEVICES set to one device:
#
#   a100 (scripts/remote/a100.ps1 environment, 2g.20gb MIG slice only):
#     CUDA_VISIBLE_DEVICES=MIG-ab6ee6af-0b2e-5a8c-a5fd-94b7a1bf8f1f \
#       nohup setsid bash scripts/remote/cv_decision_chain.sh [folds...] > ~/pi-guard-a100/logs/cv.log 2>&1 &
#   GPU PC (scripts/remote/gpu.ps1 -Dir wt-cv), in tmux:
#     CUDA_VISIBLE_DEVICES=0 WAIT_TMUX_PREFIX=s5- bash scripts/remote/cv_decision_chain.sh 4 3 2
#
# Optional waits before the first fold: WAIT_PID (until that process is gone)
# and WAIT_TMUX_PREFIX (until no tmux session name starts with it; another
# lane's GPU jobs). folds default to 0 1 2 3 4. A fold whose two OOF files exist is skipped, so
# the chain can be restarted. Per fold it writes runs/<run_id>/oof/fold<k>.done
# or fold<k>.failed. After training it scores the held-out fold with guard.batch
# and the fold's adapter (runs/<run_id>/oof_guard/fold<k>.jsonl) and compares
# with the trainer's scores (oof/fold<k>.guard_check.json).
set -eE
CONFIG=configs/train/D-basic.yaml
RUN_ID=D-basic-qwen3.5-4b-seed0
OOF=runs/$RUN_ID/oof
GUARD_OOF=runs/$RUN_ID/oof_guard
TRAIN=data/processed/s-labs/train.jsonl
MIN_FREE_MIB=14336
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to the one device this chain may use}"
case "$CUDA_VISIBLE_DEVICES" in *,*) echo "one device only, got $CUDA_VISIBLE_DEVICES"; exit 1;; esac
export CUDA_VISIBLE_DEVICES
folds=${*:-0 1 2 3 4}
mkdir -p "$OOF"

if [ -n "${WAIT_PID:-}" ]; then
  echo "== $(date -Is) waiting for process $WAIT_PID to end"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
if [ -n "${WAIT_TMUX_PREFIX:-}" ]; then
  echo "== $(date -Is) waiting until no tmux session starts with $WAIT_TMUX_PREFIX"
  while tmux ls -F '#{session_name}' 2>/dev/null | grep -q "^$WAIT_TMUX_PREFIX"; do sleep 120; done
fi

current=""
trap 'echo "== $(date -Is) FAILED fold ${current:-none} (line $LINENO)"; [ -n "$current" ] && touch "$OOF/fold$current.failed"' ERR

free_mib() {
  uv run python -c "import torch; f, t = torch.cuda.mem_get_info(); print(f // 2**20)"
}

# The whole held-out fold through guard.batch with the fold's adapter, i.e. one
# record per forward pass as Guard.check runs it. The trainer scores in
# length-sorted batches of 64; in bf16 the padded batch shape moves a few
# scores by up to ~0.03 (median ~5e-8), the same as trainer_val_scores.jsonl
# vs preds/ of the full D-basic run. oof_guard/ holds what the guard outputs.
guard_check() {
  local fold=$1 dir="$OOF/check"
  mkdir -p "$dir" "$GUARD_OOF"
  sed "s#runs/D-basic-qwen3.5-4b-seed0/adapter#$OOF/fold$fold.adapter#" configs/guard/D-basic.yaml > "$dir/guard_fold$fold.yaml"
  grep -q "$OOF/fold$fold.adapter" "$dir/guard_fold$fold.yaml"
  uv run python -I scripts/oof_guard_check.py subset --train "$TRAIN" --oof "$OOF/fold$fold.jsonl" \
    --n 1000000 --out "$dir/subset_fold$fold.jsonl"
  uv run python -m guard.batch --config "$dir/guard_fold$fold.yaml" --input "$dir/subset_fold$fold.jsonl" \
    --output "$GUARD_OOF/fold$fold.jsonl"
  rm -f "$dir/subset_fold$fold.jsonl"
  if uv run python -I scripts/oof_guard_check.py compare --oof "$OOF/fold$fold.jsonl" \
      --guard "$GUARD_OOF/fold$fold.jsonl" --out "$OOF/fold$fold.guard_check.json"; then
    echo "== guard check fold $fold within 1e-3"
  else
    echo "== guard check fold $fold: largest difference above 1e-3 (see fold$fold.guard_check.json)"
  fi
}

echo "== $(date -Is) chain start, folds: $folds, commit $(git rev-parse HEAD)"
for fold in $folds; do
  current=$fold
  if [ -s "$OOF/fold$fold.jsonl" ] && [ -s "$GUARD_OOF/fold$fold.jsonl" ]; then
    echo "== skip fold $fold (OOF files exist)"; continue
  fi
  free=$(free_mib)
  echo "== $(date -Is) fold $fold: slice has $free MiB free"
  if [ "$free" -lt "$MIN_FREE_MIB" ]; then
    echo "== not launching fold $fold: less than $MIN_FREE_MIB MiB free on the slice"
    touch "$OOF/fold$fold.failed"; exit 1
  fi
  rm -f "$OOF/fold$fold.failed" "$OOF/fold$fold.done"
  if [ ! -s "$OOF/fold$fold.jsonl" ]; then
    echo "== $(date -Is) train fold $fold"
    uv run python -m train.decision --config "$CONFIG" --cv-fold "$fold"
    test -s "$OOF/fold$fold.jsonl"
  fi
  echo "== $(date -Is) guard check fold $fold"
  guard_check "$fold"
  touch "$OOF/fold$fold.done"
  echo "== $(date -Is) fold $fold done"
done
current=""
echo "== $(date -Is) chain end"

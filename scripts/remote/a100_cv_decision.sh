#!/usr/bin/env bash
# 5-fold CV of condition D-basic on a100's 2g.20gb MIG slice, one fold after another.
# Run inside ~/pi-guard-a100/repo with the environment of scripts/remote/a100.ps1, detached:
#
#   nohup setsid bash scripts/remote/a100_cv_decision.sh [folds...] > ~/pi-guard-a100/logs/cv.log 2>&1 &
#
# folds default to 0 1 2 3 4. A fold whose OOF file exists is skipped, so the
# chain can be restarted. Per fold it writes runs/<run_id>/oof/fold<k>.done or
# fold<k>.failed, and after training checks the trainer's OOF scores against
# guard.batch with the fold's adapter on 100 held-out records
# (fold<k>.guard_check.json; fold<k>.check_failed if the largest difference is above 1e-3).
set -eE
CONFIG=configs/train/D-basic.yaml
RUN_ID=D-basic-qwen3.5-4b-seed0
OOF=runs/$RUN_ID/oof
TRAIN=data/processed/s-labs/train.jsonl
SLICE=MIG-ab6ee6af-0b2e-5a8c-a5fd-94b7a1bf8f1f   # the 2g.20gb slice; nothing else on this server is ours
MIN_FREE_MIB=14336
export CUDA_VISIBLE_DEVICES=$SLICE
folds=${*:-0 1 2 3 4}
mkdir -p "$OOF"

current=""
trap 'echo "== $(date -Is) FAILED fold ${current:-none} (line $LINENO)"; [ -n "$current" ] && touch "$OOF/fold$current.failed"' ERR

free_mib() {
  uv run python -c "import torch; f, t = torch.cuda.mem_get_info(); print(f // 2**20)"
}

guard_check() {
  local fold=$1 dir="$OOF/check"
  mkdir -p "$dir"
  sed "s#runs/D-basic-qwen3.5-4b-seed0/adapter#$OOF/fold$fold.adapter#" configs/guard/D-basic.yaml > "$dir/guard_fold$fold.yaml"
  grep -q "$OOF/fold$fold.adapter" "$dir/guard_fold$fold.yaml"
  uv run python -I scripts/oof_guard_check.py subset --train "$TRAIN" --oof "$OOF/fold$fold.jsonl" \
    --n 100 --out "$dir/subset_fold$fold.jsonl"
  uv run python -m guard.batch --config "$dir/guard_fold$fold.yaml" --input "$dir/subset_fold$fold.jsonl" \
    --output "$dir/guard_fold$fold.jsonl"
  if uv run python -I scripts/oof_guard_check.py compare --oof "$OOF/fold$fold.jsonl" \
      --guard "$dir/guard_fold$fold.jsonl" --out "$OOF/fold$fold.guard_check.json"; then
    echo "== guard check fold $fold ok"
  else
    echo "== guard check fold $fold ABOVE TOLERANCE"; touch "$OOF/fold$fold.check_failed"
  fi
}

echo "== $(date -Is) chain start, folds: $folds, commit $(git rev-parse HEAD)"
for fold in $folds; do
  current=$fold
  if [ -s "$OOF/fold$fold.jsonl" ]; then echo "== skip fold $fold (OOF file exists)"; continue; fi
  free=$(free_mib)
  echo "== $(date -Is) fold $fold: slice has $free MiB free"
  if [ "$free" -lt "$MIN_FREE_MIB" ]; then
    echo "== not launching fold $fold: less than $MIN_FREE_MIB MiB free on the slice"
    touch "$OOF/fold$fold.failed"; exit 1
  fi
  rm -f "$OOF/fold$fold.failed" "$OOF/fold$fold.done" "$OOF/fold$fold.check_failed"
  echo "== $(date -Is) train fold $fold"
  uv run python -m train.decision --config "$CONFIG" --cv-fold "$fold"
  test -s "$OOF/fold$fold.jsonl"
  echo "== $(date -Is) guard check fold $fold"
  guard_check "$fold"
  touch "$OOF/fold$fold.done"
  echo "== $(date -Is) fold $fold done"
done
current=""
echo "== $(date -Is) chain end"

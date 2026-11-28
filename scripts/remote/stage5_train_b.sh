#!/usr/bin/env bash
# Stage 5, condition B: train ModernBERT-large on the extended data with the
# three learning rates of A, then report which has the lowest loss on the
# combined validation set (data/processed/extended/validation_capped.jsonl).
# Usage (inside ~/wt-stage5 on the GPU PC): bash scripts/remote/stage5_train_b.sh <gpu>
set -e
gpu=$1
rm -f logs/s5-train-B.DONE
for lr in 1e-5 2e-5 5e-5; do
  run=B-modernbert-large-lr$lr-seed0
  echo "== $run: $(date)"
  CUDA_VISIBLE_DEVICES=$gpu uv run python -m train.encoder --config configs/train/B.yaml --lr $lr --run-id $run
done
uv run python - <<'EOF'
import json
best = {}
for lr in ("1e-5", "2e-5", "5e-5"):
    info = json.load(open(f"runs/B-modernbert-large-lr{lr}-seed0/run_info.json"))
    best[lr] = info["best"]["val_loss"]
    print(lr, info["best"])
print("chosen lr:", min(best, key=best.get))
EOF
date > logs/s5-train-B.DONE

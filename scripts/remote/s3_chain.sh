#!/usr/bin/env bash
# S3 chain (GPU 0): A seeds 1 and 2, DeBERTa-v3-large at lr 1e-5 and 2e-5,
# then 5-fold CV of DeBERTa at the lr with the lower validation loss, and of A
# seeds 1 and 2. Every CV uses cv_seed 0, the folds of A seed 0. Finished steps
# are skipped, so the chain can be restarted.
# Start: tmux new-session -d -s s3-chain "cd ~/wt-s3 && bash scripts/remote/s3_chain.sh > logs/s3-chain.log 2>&1"
export CUDA_VISIBLE_DEVICES=0
source scripts/remote/s3_lib.sh
rm -f logs/s3-chain.done logs/s3-chain.failed
trap 'echo "failed at line $LINENO" > logs/s3-chain.failed' ERR

full_train A-modernbert-large-lr2e-5-seed1 configs/train/A.yaml --seed 1
full_train A-modernbert-large-lr2e-5-seed2 configs/train/A.yaml --seed 2
full_train S3-deberta-v3-large-lr1e-5-seed0 configs/train/S3-deberta.yaml --lr 1e-5
full_train S3-deberta-v3-large-lr2e-5-seed0 configs/train/S3-deberta.yaml --lr 2e-5

lr=$(uv run python - <<'EOF'
import json
loss = {lr: json.load(open(f"runs/S3-deberta-v3-large-lr{lr}-seed0/run_info.json"))["best"]["val_loss"]
        for lr in ("1e-5", "2e-5")}
print(min(loss, key=loss.get))
EOF
)
echo "== chosen DeBERTa lr $lr" | tee logs/s3-chain.lr
cv "S3-deberta-v3-large-lr${lr}-seed0" configs/train/S3-deberta.yaml --lr "$lr"
cv A-modernbert-large-lr2e-5-seed1 configs/train/A.yaml --seed 1
cv A-modernbert-large-lr2e-5-seed2 configs/train/A.yaml --seed 2
date -Is > logs/s3-chain.done

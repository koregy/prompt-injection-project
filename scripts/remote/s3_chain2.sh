#!/usr/bin/env bash
# S3 chain 2 (GPU 0): 5-fold CV of DeBERTa at the chosen learning rate, then of A seed 1.
# Same folds as A (cv_seed 0 in both configs; --seed changes init and order only).
# Start: tmux new-session -d -s s3-chain2 "cd ~/wt-s3 && bash scripts/remote/s3_chain2.sh <lr> > logs/s3-chain2.log 2>&1"
lr=$1
export CUDA_VISIBLE_DEVICES=0
source scripts/remote/s3_lib.sh
rm -f logs/s3-chain2.done logs/s3-chain2.failed
trap 'echo "failed at line $LINENO" > logs/s3-chain2.failed' ERR

cv "S3-deberta-v3-large-lr${lr}-seed0" configs/train/S3-deberta.yaml --lr "$lr"
cv A-modernbert-large-lr2e-5-seed1 configs/train/A.yaml --seed 1
date -Is > logs/s3-chain2.done

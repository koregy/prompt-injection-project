#!/usr/bin/env bash
# S3 follow-up (GPU 0): DeBERTa-v3-large lr 2e-5 seed 1, full train and 5-fold CV
# (cv_seed 0, the same folds as A). Restartable like s3_chain.sh.
# Start: tmux new-session -d -s s3-db1 "cd ~/wt-s3 && bash scripts/remote/s3_chain_db1.sh > logs/s3-db1.log 2>&1"
export CUDA_VISIBLE_DEVICES=0
source scripts/remote/s3_lib.sh
rm -f logs/s3-db1.done logs/s3-db1.failed
trap 'echo "failed at line $LINENO" > logs/s3-db1.failed' ERR

full_train S3-deberta-v3-large-lr2e-5-seed1 configs/train/S3-deberta.yaml --lr 2e-5 --seed 1
cv S3-deberta-v3-large-lr2e-5-seed1 configs/train/S3-deberta.yaml --lr 2e-5 --seed 1
date -Is > logs/s3-db1.done

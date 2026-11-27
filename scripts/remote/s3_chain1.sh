#!/usr/bin/env bash
# S3 chain 1 (GPU 0): A seeds 1 and 2, DeBERTa-v3-large at lr 1e-5 and 2e-5.
# Start: tmux new-session -d -s s3-chain1 "cd ~/wt-s3 && bash scripts/remote/s3_chain1.sh > logs/s3-chain1.log 2>&1"
export CUDA_VISIBLE_DEVICES=0
source scripts/remote/s3_lib.sh
rm -f logs/s3-chain1.done logs/s3-chain1.failed
trap 'echo "failed at line $LINENO" > logs/s3-chain1.failed' ERR

full_train A-modernbert-large-lr2e-5-seed1 configs/train/A.yaml --seed 1
full_train A-modernbert-large-lr2e-5-seed2 configs/train/A.yaml --seed 2
full_train S3-deberta-v3-large-lr1e-5-seed0 configs/train/S3-deberta.yaml --lr 1e-5
full_train S3-deberta-v3-large-lr2e-5-seed0 configs/train/S3-deberta.yaml --lr 2e-5
date -Is > logs/s3-chain1.done

#!/usr/bin/env bash
# Plan v7 ablation chains on the GPU PC (run from ~/wt-ablation, in tmux).
#   bash scripts/remote/ablation_chain.sh train   # GPU 0: checks, three trainings, Q-head+prompt scoring
#   bash scripts/remote/ablation_chain.sh score-ad  # GPU 0: A-decision scoring once it is trained
#   bash scripts/remote/ablation_chain.sh gpu1      # GPU 1: judge and Q-head scoring once GPU 1 is free
# Flags: logs/ablation-trained-<run_id>.DONE, logs/ablation-scored-<run_id>.DONE, logs/ablation-<chain>.DONE
set -e
AD=A-decision-modernbert-large-lr2e-5-seed0
QH=Q-head-qwen3.5-4b-seed0
QHP=Q-head-prompt-qwen3.5-4b-seed0
JD=judge-D-basic-prompt-qwen3.5-4b
BASEDOCS_FLAG=~/wt-basedocs/runs/basedocs-trainval-granite/DONE

free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
wait_free() {  # gpu, MB
  until [ "$(free_mb "$1")" -ge "$2" ]; do sleep 60; done
  echo "GPU $1 free: $(free_mb "$1") MB at $(date)"
}
wait_flag() { until [ -e "$1" ]; do sleep 60; done; }

link_existing() {  # read-only links to the model folders of existing runs in ~/pi-guard
  for pair in A-modernbert-large-lr2e-5-seed0:model D-basic-qwen3.5-4b-seed0:adapter; do
    run=${pair%%:*}; sub=${pair##*:}
    mkdir -p "runs/$run"
    [ -e "runs/$run/$sub" ] || ln -s ~/pi-guard/runs/$run/$sub "runs/$run/$sub"
  done
}

train_qwen() {  # config run
  wait_free 0 14000
  echo "== train $2: $(date)"
  CUDA_VISIBLE_DEVICES=0 uv run python -m train.decision --config "$1" > "logs/train-$2.log" 2>&1
  date > "logs/ablation-trained-$2.DONE"
}

case $1 in
  train)
    link_existing
    mkdir -p runs/ablation-checks
    head -300 data/processed/s-labs/validation.jsonl > runs/ablation-checks/s-labs-validation-first300.jsonl
    CUDA_VISIBLE_DEVICES=0 uv run python -m guard.batch --config configs/guard/D-basic.yaml \
      --input runs/ablation-checks/s-labs-validation-first300.jsonl \
      --output runs/ablation-checks/D-basic-validation-first300.jsonl
    uv run python scripts/compare_preds.py runs/ablation-checks/D-basic-validation-first300.jsonl \
      ~/pi-guard/runs/D-basic-qwen3.5-4b-seed0/preds/s-labs__validation.jsonl \
      > runs/ablation-checks/D-basic-first300-vs-original.json
    echo "== train $AD: $(date)"
    CUDA_VISIBLE_DEVICES=0 uv run python -m train.encoder --config configs/train/A-decision.yaml > "logs/train-$AD.log" 2>&1
    date > "logs/ablation-trained-$AD.DONE"
    train_qwen configs/train/Q-head.yaml $QH
    train_qwen configs/train/Q-head-prompt.yaml $QHP
    bash scripts/remote/ablation_score.sh 0 configs/guard/Q-head-prompt.yaml:$QHP
    ;;
  score-ad)
    wait_flag "logs/ablation-trained-$AD.DONE"
    bash scripts/remote/ablation_score.sh 0 configs/guard/A-decision.yaml:$AD
    ;;
  gpu1)
    wait_flag "$BASEDOCS_FLAG"
    wait_free 1 14000
    bash scripts/remote/ablation_score.sh 1 configs/guard/judge-D-basic-prompt.yaml:$JD
    wait_flag "logs/ablation-trained-$QH.DONE"
    bash scripts/remote/ablation_score.sh 1 configs/guard/Q-head.yaml:$QH
    ;;
  *) echo "unknown chain $1"; exit 2 ;;
esac
date > "logs/ablation-$1.DONE"
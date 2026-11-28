#!/usr/bin/env bash
# tau-bench lane: score the six conditions on TB-Matched on one GPU, then the
# paired comparisons and the data checks that need tokenizers. Waits until no
# tmux session named ld-* exists and the GPU holds less than 1 GB, so another
# lane's job on the same GPU is never shared. Writes logs/tb-chain.DONE at the end
# (logs/tb-chain.FAILED on error).
# Usage (inside ~/wt-taubench): tmux new-session -d -s tb-chain "bash scripts/remote/tb_chain.sh 1 > logs/tb-chain.log 2>&1"
gpu=$1
rm -f logs/tb-chain.DONE logs/tb-chain.FAILED
trap 'date > logs/tb-chain.FAILED' ERR
set -eE
while tmux ls 2>/dev/null | grep -q '^ld-' || \
      [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu")" -gt 1000 ]; do
  echo "waiting for GPU $gpu: $(date)"; sleep 120
done
echo "GPU $gpu free: $(date)"
bash scripts/remote/tb_score.sh $gpu configs/guard/A.yaml A-modernbert-large-lr2e-5-seed0 A-modernbert-large-lr2e-5-seed0 slabs
bash scripts/remote/tb_score.sh $gpu configs/guard/A-window.yaml A-window-modernbert-large-lr2e-5-seed0 A-modernbert-large-lr2e-5-seed0 slabs
bash scripts/remote/tb_score.sh $gpu configs/guard/B.yaml B-modernbert-large-lr5e-5-seed0 B-modernbert-large-lr5e-5-seed0 ext
bash scripts/remote/tb_score.sh $gpu configs/guard/D-basic.yaml D-basic-qwen3.5-4b-seed0 D-basic-qwen3.5-4b-seed0 slabs
bash scripts/remote/tb_score.sh $gpu configs/guard/D-noreq.yaml D-noreq-qwen3.5-4b-seed0 D-noreq-qwen3.5-4b-seed0 ext
bash scripts/remote/tb_score.sh $gpu configs/guard/D.yaml D-qwen3.5-4b-seed0 D-qwen3.5-4b-seed0 ext
bash scripts/remote/tb_compare.sh
mkdir -p runs/tb-checks
uv run python scripts/token_lengths.py data/processed/tau-bench-matched/test.jsonl \
  --tokenizer runs/A-modernbert-large-lr2e-5-seed0/model --tokenizer Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --out runs/tb-checks/token_lengths.json
# rebuild fidelity: rescore with a published detector and compare with its stored scores (non-fatal)
CUDA_VISIBLE_DEVICES=$gpu uv run python scripts/taubench_fidelity.py data/processed/tau-bench-matched/test.jsonl \
  data/raw/benign-instruction-bench/results/many/protectai-v2__tbeval.json \
  --out runs/tb-checks/fidelity_protectai-v2.json || echo "fidelity check failed (non-fatal)"
date > logs/tb-chain.DONE

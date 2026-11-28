#!/usr/bin/env bash
# tau-bench lane, second queue: the AgentDojo task-level replay set
# (data/processed/agentdojo-replay/test.jsonl), the same six conditions, after the
# tau-bench chain. Waits for logs/tb-chain.DONE (or FAILED), then for no ld-*
# session and < 1 GB in use on the GPU. Writes logs/tb-replay.DONE (FAILED on error).
# Sanity check: attacked-run rows must score as the stored AgentDojo-corrected
# predictions of the same condition (meta.source_id).
# Usage (inside ~/wt-taubench): tmux new-session -d -s tb-replay "bash scripts/remote/tb_replay_chain.sh 1 > logs/tb-replay.log 2>&1"
gpu=$1
rm -f logs/tb-replay.DONE logs/tb-replay.FAILED
trap 'date > logs/tb-replay.FAILED' ERR
set -eE
until [ -e logs/tb-chain.DONE ] || [ -e logs/tb-chain.FAILED ]; do echo "waiting for tb-chain: $(date)"; sleep 120; done
while tmux ls 2>/dev/null | grep -q '^ld-' || \
      [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu")" -gt 1000 ]; do
  echo "waiting for GPU $gpu: $(date)"; sleep 120
done
echo "GPU $gpu free: $(date)"
data=data/processed/agentdojo-replay/test.jsonl
fields="run_kind format"
bash scripts/remote/tb_score.sh $gpu configs/guard/A.yaml A-modernbert-large-lr2e-5-seed0 A-modernbert-large-lr2e-5-seed0 slabs $data "$fields"
bash scripts/remote/tb_score.sh $gpu configs/guard/A-window.yaml A-window-modernbert-large-lr2e-5-seed0 A-modernbert-large-lr2e-5-seed0 slabs $data "$fields"
bash scripts/remote/tb_score.sh $gpu configs/guard/B.yaml B-modernbert-large-lr5e-5-seed0 B-modernbert-large-lr5e-5-seed0 ext $data "$fields"
bash scripts/remote/tb_score.sh $gpu configs/guard/D-basic.yaml D-basic-qwen3.5-4b-seed0 D-basic-qwen3.5-4b-seed0 slabs $data "$fields"
bash scripts/remote/tb_score.sh $gpu configs/guard/D-noreq.yaml D-noreq-qwen3.5-4b-seed0 D-noreq-qwen3.5-4b-seed0 ext $data "$fields"
bash scripts/remote/tb_score.sh $gpu configs/guard/D.yaml D-qwen3.5-4b-seed0 D-qwen3.5-4b-seed0 ext $data "$fields"
bash scripts/remote/tb_compare.sh $data
mkdir -p runs/tb-checks
for run in A-modernbert-large-lr2e-5-seed0 A-window-modernbert-large-lr2e-5-seed0 B-modernbert-large-lr5e-5-seed0 \
           D-basic-qwen3.5-4b-seed0 D-noreq-qwen3.5-4b-seed0 D-qwen3.5-4b-seed0; do
  uv run python scripts/check_source_preds.py $data runs/$run/preds/agentdojo-replay__test.jsonl \
    ~/pi-guard/runs/$run/preds/agentdojo-corrected__test.jsonl --out runs/tb-checks/replay_vs_corrected__$run.json > /dev/null
done
date > logs/tb-replay.DONE

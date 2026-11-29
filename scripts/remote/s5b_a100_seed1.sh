#!/usr/bin/env bash
# Stage 5b step F on a100: seed 1 of D (stage 5 config, seed 1, every evaluated
# adapter kept) on the 3g.40gb MIG slice only. Scoring happens on the GPU PC.
# Run inside ~/pi-guard-a100/repo (scripts/remote/a100.ps1 environment), detached:
#   CUDA_VISIBLE_DEVICES=MIG-36948a5e-d3a5-52cb-acab-a42de646a495 \
#     nohup setsid bash scripts/remote/s5b_a100_seed1.sh > ~/pi-guard-a100/logs/s5b-D-seed1.log 2>&1 &
# Writes ~/pi-guard-a100/logs/s5b-D-seed1.DONE or .FAILED.
set -eE
LOGS=$HOME/pi-guard-a100/logs
RUN=D-qwen3.5-4b-seed1
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to the 40GB slice}"
[ "$CUDA_VISIBLE_DEVICES" = MIG-36948a5e-d3a5-52cb-acab-a42de646a495 ] || { echo "wrong device"; exit 1; }
rm -f $LOGS/s5b-D-seed1.DONE $LOGS/s5b-D-seed1.FAILED
trap 'echo "== $(date -Is) FAILED (line $LINENO)"; touch $LOGS/s5b-D-seed1.FAILED' ERR
echo "== $(date -Is) start, commit $(git rev-parse HEAD), device $CUDA_VISIBLE_DEVICES"
uv run python -m train.decision --config configs/train/D.yaml --seed 1 --run-id $RUN --save-every-eval
touch $LOGS/s5b-D-seed1.DONE
echo "== $(date -Is) done"

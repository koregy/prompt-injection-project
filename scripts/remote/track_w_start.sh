#!/usr/bin/env bash
# Track W launcher: only if the GPU is free now (no compute process on it and
# < 500 MiB in use), start in tmux session `trackw`: the correctness gate, then,
# only if it passed, the sweep of that checkpoint pair. Returns at once.
#   log: logs/track-w-step<step>.log; done marker: logs/track-w-step<step>.DONE
#   gate result: runs/track-w/step<step>/gate/{PASSED|FAILED}
# Usage (inside ~/wt-track-w): bash scripts/remote/track_w_start.sh <gpu> <step>
set -e
gpu=$1; step=$2
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $gpu)
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $gpu)
procs=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "$uuid" || true)
if [ "$procs" -gt 0 ] || [ "$used" -ge 500 ]; then
  echo "GPU $gpu is not free ($procs compute processes, $used MiB used); nothing started"; exit 1
fi
tmux has-session -t trackw 2>/dev/null && { echo "tmux session trackw exists already"; exit 1; }
mkdir -p logs
tmux new-session -d -s trackw "cd $PWD && export PATH=\$HOME/.local/bin:\$PATH UV_NO_PROGRESS=1 HF_HUB_DISABLE_PROGRESS_BARS=1 && \
  { bash scripts/remote/track_w_gate.sh $gpu $step && bash scripts/remote/track_w_sweep.sh $gpu $step; } > logs/track-w-step$step.log 2>&1"
echo "started tmux session trackw (gate, then sweep of step $step on GPU $gpu): $(date)"

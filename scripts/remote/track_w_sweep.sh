#!/usr/bin/env bash
# Track W sweep (plan v12) for one seed 1 checkpoint pair: every alpha of the grid
# through scripts/remote/track_w_score.sh (alpha = 1 first, the reference of the
# paired comparisons), then the reports (CPU) and the table.
# Refuses to start unless the correctness gate passed (scripts/remote/track_w_gate.sh)
# and, at start, the GPU has no compute process and < 500 MiB in use.
# Nothing here chooses alpha or a threshold on an evaluation set.
# Usage (inside ~/wt-track-w, in tmux):
#   bash scripts/remote/track_w_sweep.sh <gpu> <step> > logs/track-w-step<step>.log 2>&1
set -e
gpu=$1; step=$2
out=runs/track-w/step$step
[ -f $out/gate/PASSED ] || { echo "the gate has not passed ($out/gate/PASSED missing)"; exit 1; }
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $gpu)
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $gpu)
procs=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "$uuid" || true)
if [ "$procs" -gt 0 ] || [ "$used" -ge 500 ]; then
  echo "GPU $gpu is not free ($procs compute processes, $used MiB used); not starting"; exit 1
fi
rm -f logs/track-w-step$step.DONE
echo "== track W sweep, step $step, GPU $gpu: $(date)"
for alpha in 1.0 0.0 0.25 0.5 0.65 0.75 0.85; do
  bash scripts/remote/track_w_score.sh $gpu $step $alpha
done
bash scripts/remote/track_w_reports.sh $step
uv run python scripts/track_w_tables.py sweep $out > /dev/null
date > logs/track-w-step$step.DONE
echo "== done: $(date)"

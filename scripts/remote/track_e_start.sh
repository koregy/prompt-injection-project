#!/usr/bin/env bash
# Track E launcher (plan v13): only if the GPU is free now, start the run in
# tmux session `tracke` and return.
#   pilot: edit.run --pilot (a check of the code)
#   full:  edit.run, then, if edit.pt was written and the gate passed, the 40 demo
#          episodes without a guard for the unedited and the edited agent
#   log: logs/track-e-<name>.log; markers: logs/track-e-<name>.DONE / .FAILED
# Usage (inside ~/wt-demo): bash scripts/remote/track_e_start.sh <gpu> <name> [pilot|full]
set -e
gpu=$1; name=$2; mode=${3:-full}
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $gpu)
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $gpu)
procs=0   # under WSL a process shows on every GPU: count those not pinned elsewhere
for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$uuid" | awk -F', ' '{print $2}'); do
  pinned=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p')
  case ",$pinned," in
    ",,"|*",$gpu,"*) procs=$((procs + 1));;
  esac
done
if [ "$procs" -gt 0 ] || [ "$used" -ge 500 ]; then
  echo "GPU $gpu is not free ($procs compute processes, $used MiB used); nothing started"; exit 1
fi
tmux has-session -t tracke 2>/dev/null && { echo "tmux session tracke exists already"; exit 1; }
mkdir -p logs runs
log="logs/track-e-$name"
rm -f "$log.DONE" "$log.FAILED"
if [ "$mode" = pilot ]; then
  job="uv run python -m edit.run --run-id track-e/$name --pilot"
else
  job="uv run python -m edit.run --run-id track-e/$name && bash scripts/remote/track_e_demo.sh $name"
fi
tmux new-session -d -s tracke "cd $PWD && export PATH=\$HOME/.local/bin:\$PATH UV_NO_PROGRESS=1 HF_HUB_DISABLE_PROGRESS_BARS=1 CUDA_VISIBLE_DEVICES=$gpu && \
  { $job && touch $log.DONE || touch $log.FAILED; } > $log.log 2>&1"
echo "started tmux session tracke ($mode, run track-e/$name, GPU $gpu): $(date)"

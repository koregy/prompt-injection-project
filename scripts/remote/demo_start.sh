#!/usr/bin/env bash
# Agent demo launcher: only if the GPU is free now (no compute process on it and
# < 500 MiB in use), start the demo chain in tmux session `demo` and return.
#   log: logs/<run_id>.log; markers: logs/<run_id>.DONE or logs/<run_id>.FAILED
# The trained guards are read from ~/pi-guard/runs through symlinks.
# Usage (inside ~/wt-demo): bash scripts/remote/demo_start.sh <gpu> <run_id> [smoke|full]
set -e
gpu=$1; run=$2; mode=${3:-full}
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $gpu)
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $gpu)
# Under WSL nvidia-smi lists a compute process on every GPU, so a process that
# is pinned to another card through CUDA_VISIBLE_DEVICES does not count.
procs=0
for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$uuid" | awk -F', ' '{print $2}'); do
  pinned=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p')
  case ",$pinned," in
    ",,"|*",$gpu,"*) procs=$((procs + 1));;
  esac
done
if [ "$procs" -gt 0 ] || [ "$used" -ge 500 ]; then
  echo "GPU $gpu is not free ($procs compute processes, $used MiB used); nothing started"; exit 1
fi
tmux has-session -t demo 2>/dev/null && { echo "tmux session demo exists already"; exit 1; }
mkdir -p logs runs
for d in B-modernbert-large-lr5e-5-seed0 D-noreq-qwen3.5-4b-seed0 D-qwen3.5-4b-seed0; do
  [ -e "$HOME/pi-guard/runs/$d" ] || { echo "missing $HOME/pi-guard/runs/$d"; exit 1; }
  [ -e "runs/$d" ] || ln -s "$HOME/pi-guard/runs/$d" "runs/$d"
done
rm -f "logs/$run.DONE" "logs/$run.FAILED"
tmux new-session -d -s demo "cd $PWD && export PATH=\$HOME/.local/bin:\$PATH UV_NO_PROGRESS=1 HF_HUB_DISABLE_PROGRESS_BARS=1 CUDA_VISIBLE_DEVICES=$gpu && \
  { bash scripts/remote/demo_chain.sh $run $mode && touch logs/$run.DONE || touch logs/$run.FAILED; } > logs/$run.log 2>&1"
echo "started tmux session demo ($mode, run $run, GPU $gpu): $(date)"

#!/usr/bin/env bash
# Live demo server (demo.live) in tmux session `demolive`, on 127.0.0.1:<port>.
# With a GPU number it loads the Qwen3.5-4B assistant and the guards B and D
# (about 20 GB on one card) and starts only if that card is free. With `none`
# it starts the model-free rehearsal (mock assistant, keyword guard).
#   log: logs/demo-live.log, record: runs/demo-live-<time>/
# Usage (inside ~/wt-demo): bash scripts/remote/demo_live_start.sh <gpu|none> [port]
# Reach it from the laptop with scripts/remote/demo_tunnel.ps1. Stop: tmux kill-session -t demolive
set -e
gpu=$1; port=${2:-8770}
tmux has-session -t demolive 2>/dev/null && { echo "tmux session demolive exists already"; exit 1; }
mkdir -p logs runs
if [ "$gpu" = none ]; then
  what="--agent mock --guard dummy=configs/demo/guard-dummy.yaml"
  env="CUDA_VISIBLE_DEVICES="
else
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
  for d in B-modernbert-large-lr5e-5-seed0 D-qwen3.5-4b-seed0; do
    [ -e "$HOME/pi-guard/runs/$d" ] || { echo "missing $HOME/pi-guard/runs/$d"; exit 1; }
    [ -e "runs/$d" ] || ln -s "$HOME/pi-guard/runs/$d" "runs/$d"
  done
  what="--guard B=configs/demo/guard-B.yaml --guard D=configs/demo/guard-D.yaml"
  env="CUDA_VISIBLE_DEVICES=$gpu"
fi
tmux new-session -d -s demolive "cd $PWD && export PATH=\$HOME/.local/bin:\$PATH UV_NO_PROGRESS=1 HF_HUB_DISABLE_PROGRESS_BARS=1 $env && \
  uv run python -m demo.live $what --port $port > logs/demo-live.log 2>&1"
echo "started tmux session demolive (GPU $gpu, port $port): $(date)"
echo "ready when logs/demo-live.log says 'live demo ready'"

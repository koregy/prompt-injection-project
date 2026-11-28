#!/usr/bin/env bash
# Stage 6 queue runner (GPU PC). Waits until no tmux session named ld-* or tb-*
# exists (those lanes hold GPU 1), then runs the queue file's commands in order
# on GPU 1 only. One command per line; blank lines and '#' lines are skipped.
# A failed command is logged and the queue goes on. Writes logs/<tag>.done.
#   tmux new-session -d -s s6-q1 "bash scripts/stage6_queue.sh logs/q1.txt s6-q1"
queue=$1
tag=$2
cd "$(dirname "$0")/.." || exit 1
log=logs/$tag.log
echo "[$(date '+%F %T')] waiting for GPU 1" >> "$log"
while tmux ls 2>/dev/null | grep -qE '^(ld|tb)-'; do sleep 120; done
echo "[$(date '+%F %T')] GPU 1 free of ld-*/tb-*: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';')" >> "$log"
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1
while IFS= read -r line; do
  case "$line" in ''|'#'*) continue ;; esac
  echo "[$(date '+%F %T')] start: $line" >> "$log"
  bash -c "$line"
  status=$?
  if [ $status = 0 ]; then
    echo "[$(date '+%F %T')] ok" >> "$log"
  else
    echo "[$(date '+%F %T')] FAILED ($status): $line" >> "$log"
  fi
done < "$queue"
echo "[$(date '+%F %T')] queue done" >> "$log"
touch "logs/$tag.done"

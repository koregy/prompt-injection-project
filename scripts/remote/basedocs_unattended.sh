#!/usr/bin/env bash
# Run a base document generation to completion without supervision.
# Generation is resumable, so a failed attempt is simply started again (up to 4
# attempts). When it ends, runs/<run_id>/DONE or runs/<run_id>/FAILED exists.
# Usage (inside the lane checkout on the GPU PC, usually in tmux):
#   bash scripts/remote/basedocs_unattended.sh <config> <gpu>
# Log: logs/<run_id>.log (appended).
config=$1; gpu=$2
run_id=$(grep -m1 'run_id:' "$config" | awk '{print $2}')
mkdir -p "runs/$run_id" logs
rm -f "runs/$run_id/DONE" "runs/$run_id/FAILED"
for attempt in 1 2 3 4; do
  echo "== attempt $attempt: $(date)" >> "logs/$run_id.log"
  if bash scripts/remote/basedocs.sh "$config" "$gpu" >> "logs/$run_id.log" 2>&1; then
    date > "runs/$run_id/DONE"
    exit 0
  fi
  sleep 30
done
date > "runs/$run_id/FAILED"
exit 1

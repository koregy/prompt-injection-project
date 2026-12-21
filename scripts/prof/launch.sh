#!/usr/bin/env bash
# Start (or start again) the professor follow-up queue on the GPU PC.
#   bash scripts/prof/launch.sh <work folder of the pinned commit>
# Appends the jobs that are not yet in the state's jobs.tsv, then starts one
# worker per GPU in tmux (pf-q0, pf-q1). Safe to run again after the workers
# have ended: finished jobs are skipped. PF_RETRY_FAILED=1 retries failed and
# skipped jobs.
set -euo pipefail
dir=$(cd "$1" && pwd)
state=$HOME/pi-guard/runs/prof-followups/queue
mkdir -p "$state"
cp "$dir/scripts/prof/progress.sh" "$HOME/pi-guard/runs/prof-followups/progress.sh"
touch "$state/jobs.tsv"
python3 "$dir/scripts/prof/make_jobs.py" --dir "$dir" --existing "$state/jobs.tsv" >> "$state/jobs.tsv"
for g in 0 1; do
  if tmux has-session -t "pf-q$g" 2>/dev/null; then echo "pf-q$g is already running"; continue; fi
  tmux new-session -d -s "pf-q$g" \
    "PF_COLLECT_DIR='$dir' PF_RETRY_FAILED='${PF_RETRY_FAILED:-}' bash '$dir/scripts/prof/queue.sh' $g '$state'"
  echo "started pf-q$g"
done
echo "state: $state ($(grep -c . "$state/jobs.tsv") jobs)"

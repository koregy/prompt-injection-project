#!/usr/bin/env bash
# Start (or start again) the professor follow-up queue on the GPU PC.
#   bash scripts/prof/launch.sh <work folder of the pinned commit>
# Writes the job list (a list in an older layout is kept as a .bak file and
# replaced; a current one only gets the jobs it does not have yet), then starts
# one worker per GPU in tmux (pf2-q0, pf2-q1). Workers of an earlier launch
# (pf-q0, pf-q1) are not touched: the new ones wait until those have ended,
# which they do after their running job when the STOP file is there. Safe to
# run again after the workers have ended: finished jobs are skipped.
# PF_RETRY_FAILED=1 retries failed and skipped jobs.
set -euo pipefail
dir=$(cd "$1" && pwd)
state=$HOME/pi-guard/runs/prof-followups/queue
mkdir -p "$state"
cp "$dir/scripts/prof/progress.sh" "$HOME/pi-guard/runs/prof-followups/progress.sh"
if [ -s "$state/jobs.tsv" ] && [ "$(head -n 1 "$state/jobs.tsv" | awk -F'\t' '{print NF}')" = 11 ]; then
  python3 "$dir/scripts/prof/make_jobs.py" --dir "$dir" --existing "$state/jobs.tsv" >> "$state/jobs.tsv"
else
  [ -s "$state/jobs.tsv" ] && cp "$state/jobs.tsv" "$state/jobs.$(date +%m%d-%H%M).tsv.bak"
  python3 "$dir/scripts/prof/make_jobs.py" --dir "$dir" > "$state/jobs.tsv.new"
  mv "$state/jobs.tsv.new" "$state/jobs.tsv"
fi
for g in 0 1; do
  if tmux has-session -t "=pf2-q$g" 2>/dev/null; then echo "pf2-q$g is already running"; continue; fi
  tmux new-session -d -s "pf2-q$g" \
    "while tmux has-session -t =pf-q0 2>/dev/null || tmux has-session -t =pf-q1 2>/dev/null; do sleep 15; done; rm -f '$state/STOP'; PF_COLLECT_DIR='$dir' PF_RETRY_FAILED='${PF_RETRY_FAILED:-}' bash '$dir/scripts/prof/queue.sh' $g '$state'"
  echo "started pf2-q$g"
done
echo "state: $state ($(grep -c . "$state/jobs.tsv") jobs)"

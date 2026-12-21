#!/usr/bin/env bash
# Where the follow-up queue stands (run on the GPU PC, any directory).
#   bash scripts/prof/progress.sh [state dir]
state=${1:-$HOME/pi-guard/runs/prof-followups/queue}
echo "== workers"; for g in 0 1; do
  if [ -e "$state/workers/gpu$g.pid" ] && kill -0 "$(cat "$state/workers/gpu$g.pid")" 2>/dev/null; then
    echo "gpu$g: running, job: $(cat "$state/running/gpu$g" 2>/dev/null || echo '(waiting)')"
  else echo "gpu$g: not running $(cat "$state/worker-gpu$g.done" 2>/dev/null | sed 's/^/(finished /;s/$/)/')"; fi
done
echo "== jobs (in order)"
sort -t$'\t' -k2,2n -s "$state/jobs.tsv" | while IFS=$'\t' read -r id prio cards need need2 est dep donef dir cmd; do
  case "$id" in ''|'#'*) continue ;; esac
  st=pending
  for s in ok failed skipped; do [ -e "$state/status/$id.$s" ] && st="$s: $(cut -d' ' -f4- "$state/status/$id.$s")"; done
  [ -d "$state/claim/$id" ] && st="RUNNING since $(stat -c %y "$state/claim/$id" | cut -d. -f1)"
  printf '%-26s %4s min  %s\n' "$id" "$est" "$st"
done
echo "== GPUs"; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "== last events"; tail -n 8 "$state/events.tsv" 2>/dev/null

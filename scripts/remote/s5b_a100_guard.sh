#!/usr/bin/env bash
# Stage 5b, a100: memory guard for our training process on the shared 3g.40gb slice
# (GPU 0, GI 1). Every 60 s it reads the full nvidia-smi process list and stops OUR
# process (and only ours) if any of these holds:
#   total slice memory >= 35 GB; other users' processes together >= 16 GB;
#   our process > 21 GB; an out-of-memory / CUDA error in our log; three or more
#   foreign processes on the slice at once.
# It never signals another process. It ends when our process is gone.
# Usage: nohup setsid bash scripts/remote/s5b_a100_guard.sh <our pid> <our log> > guard.log 2>&1 &
ours=$1; log=$2
LOGS=$HOME/pi-guard-a100/logs
stop() {
  echo "$(date -Is) STOP: $1"
  echo "$(date -Is) $1" > $LOGS/s5b-guard.STOPPED
  kill -TERM "$ours" 2>/dev/null
  sleep 30
  kill -0 "$ours" 2>/dev/null && kill -KILL "$ours" 2>/dev/null
  exit 0
}
echo "$(date -Is) guard start for pid $ours"
while kill -0 "$ours" 2>/dev/null; do
  smi=$(nvidia-smi 2>&1)
  total=$(echo "$smi" | grep -E '^\|\s+0\s+1\s+0\s+0\s+\|' | grep -oE '[0-9]+MiB /' | head -1 | grep -oE '[0-9]+')
  rows=$(echo "$smi" | grep -E '^\|\s+0\s+1\s+0\s+[0-9]+\s+C')
  mine=0; others=0; nforeign=0
  while read -r line; do
    [ -z "$line" ] && continue
    pid=$(echo "$line" | awk '{print $5}')
    mem=$(echo "$line" | grep -oE '[0-9]+MiB' | tail -1 | grep -oE '[0-9]+')
    if [ "$pid" = "$ours" ]; then mine=$mem; else others=$((others + mem)); nforeign=$((nforeign + 1)); fi
  done <<< "$rows"
  echo "$(date -Is) total ${total:-?} MiB, ours $mine MiB, others $others MiB in $nforeign processes"
  [ -n "$total" ] && [ "$total" -ge 35840 ] && stop "slice total $total MiB >= 35 GB"
  [ "$others" -ge 16384 ] && stop "other users $others MiB >= 16 GB"
  [ "$mine" -gt 21504 ] && stop "our process $mine MiB > 21 GB"
  [ "$nforeign" -ge 3 ] && stop "$nforeign foreign processes on the slice"
  grep -qiE 'out of memory|OutOfMemoryError|CUDA error' "$log" && stop "out-of-memory or CUDA error in $log"
  sleep 60
done
echo "$(date -Is) our process $ours is gone; guard ends"

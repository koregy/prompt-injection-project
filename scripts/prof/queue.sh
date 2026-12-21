#!/usr/bin/env bash
# Queue worker of the professor follow-up experiments: one per GPU, both read
# the same job list and each takes the next job that fits on its card.
#   tmux new-session -d -s pf-q1 "bash scripts/prof/queue.sh 1 <state dir>"
#
# <state dir>/jobs.tsv, one job per line, TAB-separated, no empty fields ("-"):
#   id  prio  cards  need_mib  need2_mib  est_min  dep  done  dir  lane  command
#   prio     lower runs first (ties: file order)
#   lane     0 or 1: the card this job is planned for, "-": either. Among the
#            jobs with prio below PF_BAND (50) a worker takes those of its own
#            lane and of no lane first, in order, and the other lane's waiting
#            jobs when none of its own can start. From PF_BAND on the order is
#            by prio alone (own lane first among equals).
#   cards    1, or 2 for a job that needs both cards (CUDA device 0 = this
#            worker's card with need_mib free, device 1 = the other with need2_mib)
#   dep      id of a job that must have finished ok ("-": none); the job is
#            skipped when its dependency failed or was skipped. Or file:<path>
#            (relative to dir, or absolute): the job is not there until the file
#            exists, and is skipped when the workers run out of other jobs.
#   done     a result file (relative to dir, "-": none): the job counts as done
#            when it exists, so the queue can be started again safely
#   dir      the folder the command runs in: the work/ folder of a pinned commit
#            (scripts/prof/setup_checkout.sh), never ~/pi-guard
# The list is read again on every pass, so lines can be appended while it runs.
#
# Rules (the machine is shared):
# - A job starts only when its card has need_mib free. Other people's processes
#   and tmux sessions are never touched. When the card already holds someone
#   else's memory, the job is capped to what was free minus 1 GiB
#   (PF_GPU_CAP_MIB, scripts/prof/capped.py).
# - A job that no worker could start for PF_WAIT_LIMIT seconds (6 h) while no
#   worker was busy is skipped and recorded. A worker that waits does not hold
#   the job: the other worker may take it.
# - A job that needs both cards holds the line: while it waits, no job behind
#   it in the order is started, so that both cards come free for it.
# - After every job the collector rewrites runs/prof-followups/summary.md (in
#   the background, one at a time).
# - A failed job is recorded and the queue goes on. A job gets 4 x est_min + 2 h
#   before it is stopped.
# State: status/<id>.ok|failed|skipped, claim/<id>/, running/gpu<g>,
# wait/<id>.gpu<g>, log/<id>.log, log/worker-gpu<g>.log, events.tsv.
# PF_RETRY_FAILED=1 at start clears earlier failed and skipped marks.
set -u
gpu=$1
state=$(cd "$2" && pwd)
other=$((1 - gpu))
jobs=$state/jobs.tsv
WAIT_LIMIT=${PF_WAIT_LIMIT:-21600}
POLL=${PF_POLL:-60}
export PATH="$HOME/.local/bin:$PATH" HF_HUB_OFFLINE=1 UV_NO_PROGRESS=1 HF_HUB_DISABLE_PROGRESS_BARS=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "$state"/{status,claim,running,wait,log,workers,locks}
qlog=$state/log/worker-gpu$gpu.log

say() { echo "[$(date '+%F %T')] gpu$gpu: $*" >> "$qlog"; }
event() { printf '%s\tgpu%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$gpu" "$1" "$2" "${3:-}" >> "$state/events.tsv"; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' \r'; }
used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' \r'; }
status_of() {
  local s
  for s in ok failed skipped; do [ -e "$state/status/$1.$s" ] && { echo "$s"; return; }; done
  echo none
}
mark() { echo "$(date '+%F %T') gpu$gpu $3" > "$state/status/$1.$2"; say "$1: $2 ($3)"; event "$2" "$1" "$3"; }
other_alive() { local p; p=$(cat "$state/workers/gpu$other.pid" 2>/dev/null) && [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }
other_busy() { [ -e "$state/running/gpu$other" ]; }
lock() {
  local tries=0
  until mkdir "$state/locks/select" 2>/dev/null; do
    sleep 1; tries=$((tries + 1))
    if [ $tries -ge 300 ]; then rmdir "$state/locks/select" 2>/dev/null; tries=0; fi  # a lock left by a dead worker
  done
}
unlock() { rmdir "$state/locks/select" 2>/dev/null; }

echo $$ > "$state/workers/gpu$gpu.pid"
rm -f "$state/worker-gpu$gpu.done"
# Leftovers of an earlier, dead worker: claims whose owner is gone, this card's running mark.
for d in "$state"/claim/*/; do
  [ -d "$d" ] || continue
  p=$(cat "$d/pid" 2>/dev/null || true)
  if [ -z "$p" ] || ! kill -0 "$p" 2>/dev/null; then rm -rf "$d"; fi
done
if [ -e "$state/running/gpu$gpu" ] && ! other_alive; then rm -f "$state/running/gpu$gpu"; fi
rm -f "$state"/wait/*.gpu$gpu
if [ "${PF_RETRY_FAILED:-}" = 1 ]; then rm -f "$state"/status/*.failed "$state"/status/*.skipped; fi
say "worker started (pid $$, wait limit ${WAIT_LIMIT}s, jobs $jobs)"

run_job() {  # id cards est dir free_now command
  local id=$1 cards=$2 est=$3 dir=$4 free_now=$5 cmd=$6 used rc start secs limit
  export CUDA_VISIBLE_DEVICES=$gpu
  [ "$cards" = 2 ] && export CUDA_VISIBLE_DEVICES=$gpu,$other
  unset PF_GPU_CAP_MIB
  used=$(used_mib "$gpu")
  if [ "$cards" = 1 ] && [ "${used:-0}" -gt 1000 ]; then export PF_GPU_CAP_MIB=$((free_now - 1024)); fi
  limit=$((est * 4 + 120))
  start=$(date +%s)
  say "$id: start (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, cap ${PF_GPU_CAP_MIB:-none}, limit ${limit} min, dir $dir)"
  event start "$id" "$dir"
  {
    echo "===== $(date '+%F %T') gpu$gpu $id"
    echo "+ cd $dir && $cmd"
  } >> "$state/log/$id.log"
  (
    cd "$dir" || exit 97
    # A work folder made by setup_checkout.sh: git commands report the pinned clone.
    if [ -f .pf-pinned ]; then export GIT_DIR="$(cat .pf-pinned)/.git" GIT_WORK_TREE="$(cat .pf-pinned)"; fi
    timeout --signal=TERM --kill-after=120 "${limit}m" bash -c "$cmd"
  ) >> "$state/log/$id.log" 2>&1
  rc=$?
  secs=$(( $(date +%s) - start ))
  if [ $rc = 0 ]; then mark "$id" ok "${secs}s"
  elif [ $rc = 124 ] || [ $rc = 137 ]; then mark "$id" failed "stopped after ${limit} min (exit $rc), log/$id.log"
  else mark "$id" failed "exit $rc after ${secs}s, log/$id.log"; fi
  rm -f "$state/running/gpu$gpu"
  [ "$cards" = 2 ] && rm -f "$state/running/gpu$other"
  rm -rf "$state/claim/$id"
  collect_bg
}

collect() {
  [ -n "${PF_COLLECT_DIR:-}" ] && [ -d "$PF_COLLECT_DIR" ] || return 0
  (
    flock 9
    cd "$PF_COLLECT_DIR" || exit 0
    if [ -f .pf-pinned ]; then export GIT_DIR="$(cat .pf-pinned)/.git" GIT_WORK_TREE="$(cat .pf-pinned)"; fi
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m scripts.prof.collect || echo "collector failed $(date)"
  ) 9> "$state/locks/collect.lock" >> "$state/log/collect.log" 2>&1
}
collect_bg() { collect & }

# The job list in the order this worker looks at it. Jobs with prio below
# PF_BAND (those planned to end before the deadline): own lane and no lane
# first, then the other lane's waiting jobs. From PF_BAND on: by prio, own lane
# first among equals.
BAND=${PF_BAND:-50}
candidates() {
  awk -F'\t' -v g="$gpu" -v band="$BAND" '$1 !~ /^#/ && NF >= 11 {
      own = ($10 == g || $10 == "-") ? 0 : 1
      key = ($2 < band) ? own * 10000 + $2 : 100000 + $2 * 10 + own
      printf "%d\t%s\n", key, $0 }' "$jobs" | sort -t$'\t' -k1,1n -s | cut -f2-
}

echo $$ > "$state/workers/gpu$gpu.pid"
rm -f "$state/worker-gpu$gpu.done"
# Leftovers of an earlier, dead worker: claims whose owner is gone, this card's running mark.
for d in "$state"/claim/*/; do
  [ -d "$d" ] || continue
  p=$(cat "$d/pid" 2>/dev/null || true)
  if [ -z "$p" ] || ! kill -0 "$p" 2>/dev/null; then rm -rf "$d"; fi
done
if [ -e "$state/running/gpu$gpu" ] && ! other_alive; then rm -f "$state/running/gpu$gpu"; fi
rm -f "$state"/wait/*.gpu$gpu
if [ "${PF_RETRY_FAILED:-}" = 1 ]; then rm -f "$state"/status/*.failed "$state"/status/*.skipped; fi
say "worker started (pid $$, wait limit ${WAIT_LIMIT}s, jobs $jobs)"

run_job() {  # id cards est dir free_now command
  local id=$1 cards=$2 est=$3 dir=$4 free_now=$5 cmd=$6 used rc start secs limit
  export CUDA_VISIBLE_DEVICES=$gpu
  [ "$cards" = 2 ] && export CUDA_VISIBLE_DEVICES=$gpu,$other
  unset PF_GPU_CAP_MIB
  used=$(used_mib "$gpu")
  if [ "$cards" = 1 ] && [ "${used:-0}" -gt 1000 ]; then export PF_GPU_CAP_MIB=$((free_now - 1024)); fi
  limit=$((est * 4 + 120))
  start=$(date +%s)
  say "$id: start (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, cap ${PF_GPU_CAP_MIB:-none}, limit ${limit} min, dir $dir)"
  event start "$id" "$dir"
  {
    echo "===== $(date '+%F %T') gpu$gpu $id"
    echo "+ cd $dir && $cmd"
  } >> "$state/log/$id.log"
  (
    cd "$dir" || exit 97
    # A work folder made by setup_checkout.sh: git commands report the pinned clone.
    if [ -f .pf-pinned ]; then export GIT_DIR="$(cat .pf-pinned)/.git" GIT_WORK_TREE="$(cat .pf-pinned)"; fi
    timeout --signal=TERM --kill-after=120 "${limit}m" bash -c "$cmd"
  ) >> "$state/log/$id.log" 2>&1
  rc=$?
  secs=$(( $(date +%s) - start ))
  if [ $rc = 0 ]; then mark "$id" ok "${secs}s"
  elif [ $rc = 124 ] || [ $rc = 137 ]; then mark "$id" failed "stopped after ${limit} min (exit $rc), log/$id.log"
  else mark "$id" failed "exit $rc after ${secs}s, log/$id.log"; fi
  rm -f "$state/running/gpu$gpu"
  [ "$cards" = 2 ] && rm -f "$state/running/gpu$other"
  rm -rf "$state/claim/$id"
  collect_bg
}

collect() {
  [ -n "${PF_COLLECT_DIR:-}" ] && [ -d "$PF_COLLECT_DIR" ] || return 0
  (
    flock 9
    cd "$PF_COLLECT_DIR" || exit 0
    if [ -f .pf-pinned ]; then export GIT_DIR="$(cat .pf-pinned)/.git" GIT_WORK_TREE="$(cat .pf-pinned)"; fi
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m scripts.prof.collect || echo "collector failed $(date)"
  ) 9> "$state/locks/collect.lock" >> "$state/log/collect.log" 2>&1
}
collect_bg() { collect & }

# The job list in the order this worker looks at it: own lane and no lane first, then the other lane.
candidates() {
  sort -t$'\t' -k2,2n -s "$jobs" | awk -F'\t' -v g="$gpu" '$1 !~ /^#/ && NF >= 11 && ($10 == g || $10 == "-")'
  sort -t$'\t' -k2,2n -s "$jobs" | awk -F'\t' -v g="$gpu" '$1 !~ /^#/ && NF >= 11 && !($10 == g || $10 == "-")'
}

while :; do
  if [ -e "$state/STOP" ]; then say "STOP file found, leaving"; break; fi
  # The other worker runs a two-card job on this card: wait.
  if [ -e "$state/running/gpu$gpu" ]; then sleep "$POLL"; continue; fi
  pending=0; gated=""; picked=""; barrier=0
  lock
  now=$(date +%s); f=$(free_mib "$gpu"); fo=$(free_mib "$other"); f=${f:-0}; fo=${fo:-0}
  while IFS=$'\t' read -r id prio cards need need2 est dep donef dir lane cmd; do
    [ -n "$id" ] || continue
    [ "$(status_of "$id")" = none ] || continue
    [ -d "$state/claim/$id" ] && continue
    if [ "$donef" != - ] && [ -e "$dir/$donef" ]; then mark "$id" ok "result already there: $donef"; continue; fi
    case "$dep" in
      -) ;;
      file:*)
        need_file=${dep#file:}
        case "$need_file" in /*) ;; *) need_file=$dir/$need_file ;; esac
        if [ ! -e "$need_file" ]; then gated="$gated $id"; continue; fi ;;
      *)
        case "$(status_of "$dep")" in
          failed|skipped) mark "$id" skipped "dependency $dep did not finish"; continue ;;
          none) pending=$((pending + 1)); continue ;;
        esac ;;
    esac
    pending=$((pending + 1))
    [ $barrier = 1 ] && continue   # a two-card job ahead of this one is waiting for both cards
    fits=0
    if [ "$cards" = 1 ]; then
      [ "$f" -ge "$need" ] && fits=1
    elif ! other_busy && [ "$f" -ge "$need" ] && [ "$fo" -ge "$need2" ]; then
      fits=1
    fi
    if [ $fits = 1 ]; then
      if mkdir "$state/claim/$id" 2>/dev/null; then
        echo $$ > "$state/claim/$id/pid"
        echo "$id" > "$state/running/gpu$gpu"
        [ "$cards" = 2 ] && echo "$id" > "$state/running/gpu$other"
        picked=$id; p_cards=$cards; p_est=$est; p_dir=$dir; p_cmd=$cmd
        break
      fi
      continue
    fi
    [ "$cards" = 2 ] && barrier=1
    w=$state/wait/$id.gpu$gpu
    [ -e "$w" ] || echo "$now" > "$w"
    waited=$((now - $(cat "$w")))
    if [ "$waited" -ge "$WAIT_LIMIT" ] && ! other_busy; then
      give_up=0
      if ! other_alive; then give_up=1
      else
        ow=$state/wait/$id.gpu$other
        [ -e "$ow" ] && [ $((now - $(cat "$ow"))) -ge "$WAIT_LIMIT" ] && give_up=1
      fi
      if [ $give_up = 1 ]; then
        mark "$id" skipped "no GPU memory for ${WAIT_LIMIT}s: needs $need MiB (cards $cards, second $need2), free gpu$gpu=$f gpu$other=$fo"
        pending=$((pending - 1)); barrier=0
      fi
    fi
  done < <(candidates)
  # Only jobs that wait for a file are left and nobody is working: they are given up.
  if [ -z "$picked" ] && [ "$pending" = 0 ] && [ -n "$gated" ] && ! other_busy; then
    for id in $gated; do mark "$id" skipped "the file it waits for never arrived (see jobs.tsv, dep column)"; done
  fi
  unlock
  if [ -n "$picked" ]; then
    rm -f "$state"/wait/*.gpu$gpu
    run_job "$picked" "$p_cards" "$p_est" "$p_dir" "$f" "$p_cmd"
    continue
  fi
  [ "$pending" = 0 ] && break
  sleep "$POLL"
done

say "no job left for this worker; running the collector"
wait
collect
rm -f "$state/workers/gpu$gpu.pid"
date '+%F %T' > "$state/worker-gpu$gpu.done"
say "worker done"

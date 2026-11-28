#!/usr/bin/env bash
# Stage 5b: start jobs on GPUs as they become free, in the order given.
# A GPU is free when the lanes that hold it are gone (GPU 0: no tmux session
# cv-*; GPU 1: no session ld-*, tb-* or s6-*), no job of this lane holds it
# (logs/s5b-gpu<N>.busy) and it has less than 2 GB in use. Each job runs in its
# own tmux session s5b-<name> as `bash <script> <gpu>`, logs to
# logs/s5b-<name>.log and releases the GPU when it ends.
# Extra arguments after the GPU index follow the script, separated by commas.
# Usage (run inside tmux): bash scripts/remote/s5b_dispatch.sh name=script[,arg...] [name=script ...]
cd "$(dirname "$0")/../.."
log=logs/s5b-dispatch.log
free_gpu() {
  local sessions; sessions=$(tmux ls 2>/dev/null | cut -d: -f1)
  case $1 in
    0) echo "$sessions" | grep -q '^cv-' && return 1 ;;
    1) echo "$sessions" | grep -qE '^(ld|tb|s6)-' && return 1 ;;
  esac
  [ -e "logs/s5b-gpu$1.busy" ] && return 1
  local used; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1") || return 1
  [ "$used" -lt 2000 ]
}
for job in "$@"; do
  name=${job%%=*}; script=${job#*=}
  echo "$(date) waiting for a GPU: $name ($script)" >> $log
  while true; do
    for gpu in 0 1; do
      if free_gpu $gpu; then
        date > "logs/s5b-gpu$gpu.busy"
        tmux new-session -d -s "s5b-$name" \
          "cd $PWD && bash ${script%%,*} $gpu $(echo "$script" | cut -s -d, -f2- | tr , ' ') > logs/s5b-$name.log 2>&1; echo exit \$? >> logs/s5b-$name.log; rm -f logs/s5b-gpu$gpu.busy"
        echo "$(date) started $name on GPU $gpu" >> $log
        continue 3
      fi
    done
    sleep 60
  done
done
echo "$(date) all jobs started" >> $log

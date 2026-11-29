#!/usr/bin/env bash
# Stage 7: latency of every condition in one session, on one GPU, with both
# GPUs idle. scripts/benchmark_cost.py with the stage 1b/6 settings (batch 1;
# 50 / 200 / 1,000 / 4,000 content tokens; throughput at batch 1/4/16/64, C and
# the reason judge at batch 1 only, the reason judge on 32 contents), plus more
# warm-up and repetitions. The whole list runs twice, the second time in
# reverse order (pass1/, pass2/), so a repeated measurement of the same
# condition shows the session's own spread.
# Waits until both GPUs hold < 600 MB and no s5b-* tmux session is alive.
# Usage (inside ~/wt-stage7 on the GPU PC): bash scripts/remote/s7_cost.sh <gpu> [names...]
set -u
gpu=$1; shift
out=runs/s7-cost
mkdir -p $out/pass1 $out/pass2 logs

# Weights live in ~/pi-guard/runs; link only the weight files.
for f in A-modernbert-large-lr2e-5-seed0/model B-modernbert-large-lr5e-5-seed0/model \
         D-basic-qwen3.5-4b-seed0/adapter D-noreq-qwen3.5-4b-seed0/adapter D-qwen3.5-4b-seed0/adapter \
         Q-head-qwen3.5-4b-seed0/adapter Q-head-qwen3.5-4b-seed0/head.pt \
         Q-head-prompt-qwen3.5-4b-seed0/adapter Q-head-prompt-qwen3.5-4b-seed0/head.pt; do
  mkdir -p runs/$(dirname $f)
  [ -e runs/$f ] || ln -s ~/pi-guard/runs/$f runs/$f
done

ALL="A:A.yaml A-window:A-window.yaml B:B.yaml Horizon:public-horizon-base.yaml D-basic:D-basic.yaml \
D-noreq:D-noreq.yaml D:D.yaml Q-head:Q-head.yaml Q-head-prompt:Q-head-prompt.yaml Ja:judge-D-prompt.yaml \
C:C.yaml Jb:judge-D-prompt-reason.yaml"
if [ $# -gt 0 ]; then
  sel=""; for pair in $ALL; do [[ " $* " == *" ${pair%%:*} "* ]] && sel="$sel $pair"; done; ALL=$sel
fi
REV=$(for pair in $ALL; do echo $pair; done | tac | tr '\n' ' ')

DEADLINE=${DEADLINE:-17:30}  # give up waiting after this time of day
idle() {
  while true; do
    if [ "$(date +%H:%M)" \> "$DEADLINE" ]; then echo "not idle by $DEADLINE; stopping $(date)"; date > logs/s7-cost.GAVEUP; exit 3; fi
    busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 600' | wc -l)
    s5b=$(tmux ls 2>/dev/null | grep -c '^s5b-' || true)
    [ "$busy" -eq 0 ] && [ "$s5b" -eq 0 ] && return 0
    echo "waiting: $busy busy GPU(s), $s5b s5b session(s) $(date)"; sleep 600
  done
}
state() { { date; nvidia-smi; tmux ls; } > "$1" 2>&1; }

measure() {  # pass dir, name, config
  local dir=$1 name=$2 config=configs/guard/$3 extra="--warmup 10 --reps 60"
  case $name in
    C) extra="$extra --batch-sizes 1" ;;
    Jb) extra="--warmup 2 --reps 12 --batch-sizes 1 --throughput-contents 32" ;;
  esac
  echo "== $dir $name $(date)"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  CUDA_VISIBLE_DEVICES=$gpu uv run python scripts/benchmark_cost.py measure --config $config --name $name \
    --text-file data/processed/basedocs/eval.jsonl --token-file data/processed/s-labs/validation.jsonl \
    $extra --out $dir/$name.json > logs/s7-cost-$(basename $dir)-$name.log 2>&1 || echo "FAILED $name"
}

rm -f logs/s7-cost.DONE
idle
state $out/gpu-state-start.txt
for pair in $ALL; do measure $out/pass1 ${pair%%:*} ${pair##*:}; done
state $out/gpu-state-middle.txt
for pair in $REV; do measure $out/pass2 ${pair%%:*} ${pair##*:}; done
state $out/gpu-state-end.txt
date > logs/s7-cost.DONE

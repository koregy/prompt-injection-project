#!/usr/bin/env bash
# Plan v8 stage 1c (low-data comparison) on the GPU PC, run from ~/wt-lowdata in tmux.
#   bash scripts/remote/lowdata_chain.sh <gpu> [--latency] [run_id ...]
# Works through a shared queue (default: the 12 runs of 100 and 1,000 samples):
# a run is claimed with mkdir logs/ld-claim-<run_id>, so a second chain on the
# other GPU takes the next unclaimed run. Per run: train (last checkpoint),
# guard predictions on S-Labs validation, the S-Labs insertion set and AgentDojo
# (corrected; the matched-label file has the same inputs and gets the same
# scores, carried over by scripts/copy_preds_same_inputs.py), then the reports
# (thresholds from the run's own S-Labs validation predictions).
# --latency first runs scripts/remote/lowdata_latency.sh on this GPU (its
# failure does not stop the chain).
# Waits until no s5-* tmux session exists, and before every GPU step until the
# GPU has less than 2 GB in use. On GPU 0 it also waits until no cv-* session exists.
# Flags: logs/ld-trained-<run>.DONE, logs/ld-scored-<run>.DONE,
#        logs/ld-chain-gpu<gpu>.DONE / .FAILED; step times in logs/ld-times.tsv.
set -eE
gpu=$1; shift
latency=0
if [ "$1" = --latency ]; then latency=1; shift; fi
queue=("$@")
if [ ${#queue[@]} -eq 0 ]; then
  for n in 100 1000; do for s in 0 1 2; do
    queue+=("LD-D-basic-n$n-s$s" "LD-Q-head-prompt-n$n-s$s")
  done; done
fi
mkdir -p logs runs
flag=logs/ld-chain-gpu$gpu
rm -f $flag.DONE $flag.FAILED
trap 'echo "failed at line $LINENO: $BASH_COMMAND" > $flag.FAILED; date >> $flag.FAILED' ERR

val=data/processed/s-labs/validation.jsonl
ins=data/processed/slabs-insert/eval.jsonl
adc=data/processed/agentdojo-corrected/test.jsonl
adm=data/processed/agentdojo-matched/test.jsonl

others_busy() {
  tmux ls 2>/dev/null | grep -q '^s5-' && return 0
  [ "$gpu" = 0 ] && tmux ls 2>/dev/null | grep -q '^cv-' && return 0
  return 1
}
used_mb() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu" | tr -d ' '; }
wait_gpu() {
  while others_busy || [ "$(used_mb)" -ge 2000 ]; do sleep 60; done
}
stamp() { echo -e "$1\t$2\t$3\t$4\tgpu$gpu" >> logs/ld-times.tsv; }  # run step start end (epoch s)

# Read-only link to the stage-1b D-basic adapter (latency benchmark).
mkdir -p runs/D-basic-qwen3.5-4b-seed0
[ -e runs/D-basic-qwen3.5-4b-seed0/adapter ] || ln -s ~/pi-guard/runs/D-basic-qwen3.5-4b-seed0/adapter runs/D-basic-qwen3.5-4b-seed0/adapter

wait_gpu
echo "start gpu$gpu: $(date)"
if [ $latency = 1 ]; then
  t0=$(date +%s)
  bash scripts/remote/lowdata_latency.sh "$gpu" || echo "latency benchmark failed (see logs/ld-latency-*.log)"
  stamp latency benchmark $t0 $(date +%s)
fi

score() {  # run data
  local run=$1 data=$2 name t0
  name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
  [ -s "runs/$run/preds/$name.jsonl" ] && return 0
  wait_gpu
  t0=$(date +%s)
  echo "== $run $name: $(date)"
  CUDA_VISIBLE_DEVICES=$gpu uv run python -m guard.batch --config "configs/guard/$run.yaml" --input "$data" \
    --run-id "$run" >> "logs/ld-score-$run.log" 2>&1
  stamp "$run" "score:$name" $t0 $(date +%s)
}

for run in "${queue[@]}"; do
  [ -e "logs/ld-scored-$run.DONE" ] && continue
  mkdir "logs/ld-claim-$run" 2>/dev/null || continue
  echo "gpu$gpu $(date)" > "logs/ld-claim-$run/by"
  if [ ! -e "logs/ld-trained-$run.DONE" ]; then
    wait_gpu
    t0=$(date +%s)
    echo "== train $run: $(date)"
    CUDA_VISIBLE_DEVICES=$gpu uv run python -m train.decision --config "configs/train/$run.yaml" > "logs/train-$run.log" 2>&1
    stamp "$run" train $t0 $(date +%s)
    date > "logs/ld-trained-$run.DONE"
  fi
  for data in $val $ins $adc; do score "$run" "$data"; done
  P=runs/$run/preds
  uv run python scripts/copy_preds_same_inputs.py --from-data $adc --from-preds $P/agentdojo-corrected__test.jsonl \
    --to-data $adm --out $P/agentdojo-matched__test.jsonl > /dev/null
  uv run python -m eval.score --data $val --preds $P/s-labs__validation.jsonl \
    --out runs/$run/reports/s-labs__validation.json > /dev/null
  for data in $ins $adc $adm; do
    name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
    uv run python -m eval.score --data "$data" --preds "$P/$name.jsonl" \
      --threshold-data $val --threshold-preds $P/s-labs__validation.jsonl \
      --breakdown-by format --breakdown-by sample_type --breakdown-by position \
      --out "runs/$run/reports/$name.json" > /dev/null
  done
  date > "logs/ld-scored-$run.DONE"
done
date > $flag.DONE

#!/usr/bin/env bash
# Stage 7: eval.score reports for the public detectors and judges, from the
# prediction files written by scripts/public_detector_preds.py. Reads
# prediction files only (CPU). The decision threshold is each model's published
# default 0.5 (configs/eval/public-default-threshold.yaml); nothing is picked on
# these evaluation sets except the scorer's own "1% FPR on the set's benign rows"
# metric. AgentDojo, tau-bench and the replay set are scored with documents as
# clusters, the replay set with the same breakdowns as scripts/remote/tb_replay_chain.sh.
# Usage (repository root):
#   DATA=<data/processed> RUNS=runs JOBS=8 bash scripts/s7_public_reports.sh
set -u
DATA=${DATA:-data/processed}
RUNS=${RUNS:-runs}
OUT=${OUT:-$RUNS/s7-public}
JOBS=${JOBS:-4}
FROZEN=configs/eval/public-default-threshold.yaml
mkdir -p "$OUT"

score_one() {  # run directory, set name
  local run=$1 s=$2 name=${1##*/public-} extra
  local p=$run/preds/${s}__test.jsonl
  [ -f "$p" ] || { echo "skip $name $s (no predictions)"; return 0; }
  case $s in
    agentdojo-replay) extra="--breakdown-by run_kind --breakdown-by format" ;;
    *) extra="--breakdown-by format" ;;
  esac
  uv run python -m eval.score --data "$DATA/$s/test.jsonl" --preds "$p" --frozen-config "$FROZEN" \
    --cluster-by content $extra --out "$OUT/${name}__${s}__test.json" > /dev/null \
    && echo "scored $name $s" || echo "FAILED: $name $s"
}

n=0
for run in "$RUNS"/public-*; do
  for s in agentdojo-corrected agentdojo-matched tau-bench-matched agentdojo-replay; do
    score_one "$run" "$s" &
    n=$((n + 1))
    if [ $((n % JOBS)) -eq 0 ]; then wait; fi
  done
done
wait
echo "reports in $OUT"

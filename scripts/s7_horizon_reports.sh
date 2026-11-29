#!/usr/bin/env bash
# Stage 7: eval.score reports for Horizon guard-base run through our guard
# (run public-horizon-base-direct, scripts/remote/s7_horizon.sh), and paired
# comparisons with D, D-noreq and B. Reads prediction files only (CPU).
#
# Horizon's thresholds: the published default 0.5 (frozen,
# configs/eval/public-default-threshold.yaml) is the primary one; the max-F1
# and 1%-FPR thresholds transferred from its own S-Labs validation scores are
# the secondary ones (same mechanism as the S-Labs-only conditions). Nothing
# is chosen on an evaluation set except eval.score's own "1% FPR on the set"
# metric. D, D-noreq and B keep their own primary source, the combined
# validation set (stage 5). In the paired comparisons Horizon's 0.5 is set
# against the other side's max-F1 threshold (frozen=max_f1), and Horizon's
# S-Labs-validation thresholds against the other side's of the same name.
# Never scores S-Labs test.
# Usage (repository root):
#   DATA=<data/processed> HRUN=runs/public-horizon-base-direct ORUNS=<runs with D, D-noreq, B> \
#     JOBS=6 bash scripts/s7_horizon_reports.sh
set -u
DATA=${DATA:-data/processed}
HRUN=${HRUN:-runs/public-horizon-base-direct}
ORUNS=${ORUNS:-runs}
OUT=${OUT:-runs/s7-horizon}
JOBS=${JOBS:-4}
FROZEN=configs/eval/public-default-threshold.yaml
exclude=configs/eval/contrast-draft-exclude.txt
slv=$DATA/s-labs/validation.jsonl
ext=$DATA/extended/validation.jsonl
mkdir -p "$OUT"

other_run() {
  case $1 in
    D) echo "$ORUNS/D-qwen3.5-4b-seed0" ;;
    Dn) echo "$ORUNS/D-noreq-qwen3.5-4b-seed0" ;;
    B) echo "$ORUNS/B-modernbert-large-lr5e-5-seed0" ;;
  esac
}
data_of() {  # <set>__<split> -> data file (the insertion set with its host-kind copy)
  case $1 in
    slabs-insert__eval) echo "$DATA/slabs-insert/eval.hostkind.jsonl" ;;
    *) echo "$DATA/${1%%__*}/${1##*__}.jsonl" ;;
  esac
}
extra_args() {
  case $1 in
    agentdojo-replay__test) echo "--cluster-by content --breakdown-by run_kind --breakdown-by format" ;;
    agentdojo-*|tau-bench-*) echo "--cluster-by content --breakdown-by format" ;;
    slabs-insert__eval) echo "--breakdown-by host_kind --breakdown-by sample_type --breakdown-by format --breakdown-by position" ;;
    contrast-eval__draft) echo "--breakdown-by format --exclude-ids $exclude" ;;
    *) echo "--breakdown-by format" ;;
  esac
}
score() { uv run python -m eval.score "$@" > /dev/null && echo "ok ${*: -1}" || echo "FAILED: eval.score $*"; }

EVAL_SETS="agentdojo-corrected__test agentdojo-matched__test agentdojo-replay__test tau-bench-matched__test slabs-insert__eval contrast-eval__draft contrast-eval__human"
H=$HRUN/preds

# Validation sets on themselves (self max F1) and at 0.5.
score --data "$slv" --preds "$H/s-labs__validation.jsonl" --frozen-config "$FROZEN" --out "$OUT/H__s-labs__validation.json"
score --data "$ext" --preds "$H/extended__validation.jsonl" --frozen-config "$FROZEN" \
  --breakdown-by sample_type --breakdown-by format --out "$OUT/H__extended__validation.json"

n=0
for s in $EVAL_SETS; do
  score --data "$(data_of $s)" --preds "$H/$s.jsonl" --frozen-config "$FROZEN" \
    --threshold-data "$slv" --threshold-preds "$H/s-labs__validation.jsonl" \
    $(extra_args $s) --out "$OUT/H__$s.json" &
  n=$((n + 1)); [ $((n % JOBS)) -eq 0 ] && wait
done
wait

# Paired comparisons (Horizon minus the other condition).
for c in D Dn B; do
  R=$(other_run $c)/preds
  score --data "$slv" --preds "$H/s-labs__validation.jsonl" --compare-preds "$R/s-labs__validation.jsonl" \
    --out "$OUT/H_vs_${c}__s-labs__validation.json" &
  for s in $EVAL_SETS; do
    case $s in
      agentdojo-*|tau-bench-*) opts="--cluster-by content" ;;
      contrast-eval__draft) opts="--exclude-ids $exclude" ;;
      *) opts="" ;;
    esac
    score --data "$(data_of $s)" --preds "$H/$s.jsonl" --frozen-config "$FROZEN" \
      --threshold-data "$slv" --threshold-preds "$H/s-labs__validation.jsonl" \
      --compare-preds "$R/$s.jsonl" --compare-threshold-data "$ext" --compare-threshold-preds "$R/extended__validation.jsonl" \
      --compare-threshold-map frozen=max_f1 $opts --out "$OUT/H_vs_${c}__$s.json" &
    n=$((n + 1)); [ $((n % JOBS)) -eq 0 ] && wait
  done
done
wait
echo "reports in $OUT"

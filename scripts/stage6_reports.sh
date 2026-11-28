#!/usr/bin/env bash
# Stage 6 reports: C (d3-mini), the judge with D's prompt (a: verdict only,
# b: reason then verdict), against D and D-noreq. Reads prediction files only
# (CPU). Every condition takes its thresholds from its own validation scores:
# the combined validation set first (reports X__<set>.json), S-Labs validation
# second (X__<set>__slv.json). A condition without combined-validation scores
# (the reason judge if it was cut) uses S-Labs validation for both.
# AgentDojo, its replay and tau-bench are scored with documents as clusters.
# Usage (repository root):
#   DATA=<data/processed> DRUNS=<dir with the D runs> bash scripts/stage6_reports.sh
set -u
DATA=${DATA:-data/processed}
RUNS=${RUNS:-runs}
DRUNS=${DRUNS:-$RUNS}
OUT=${OUT:-$RUNS/stage6-reports}
mkdir -p "$OUT"
slv=$DATA/s-labs/validation.jsonl
ext=$DATA/extended/validation.jsonl
exclude=configs/eval/contrast-draft-exclude.txt

run_of() {
  case $1 in
    C) echo "$RUNS/C-d3-mini" ;;
    Ja) echo "$RUNS/judge-D-prompt-qwen3.5-4b" ;;
    Jb) echo "$RUNS/judge-D-prompt-reason-qwen3.5-4b" ;;
    D) echo "$DRUNS/D-qwen3.5-4b-seed0" ;;
    Dn) echo "$DRUNS/D-noreq-qwen3.5-4b-seed0" ;;
  esac
}
preds() { echo "$(run_of "$1")/preds/$2.jsonl"; }  # condition, <set>__<split>
# Threshold source: $2 = primary|second -> "data preds" or empty.
thr() {
  local primary_ok=0
  [ -f "$(preds "$1" extended__validation)" ] && primary_ok=1
  if [ "$2" = primary ] && [ $primary_ok = 1 ]; then
    echo "$ext $(preds "$1" extended__validation)"
  else
    echo "$slv $(preds "$1" s-labs__validation)"
  fi
}
extra_args() {  # set name -> eval.score options
  case $1 in
    agentdojo-*|tau-bench-*) echo "--cluster-by content --breakdown-by format" ;;
    contrast-eval__draft) echo "--breakdown-by format --exclude-ids $exclude" ;;
    *) echo "--breakdown-by format" ;;
  esac
}
score() { uv run python -m eval.score "$@" > /dev/null || echo "FAILED: eval.score $*"; }

EVAL_SETS="slabs-insert/eval agentdojo-corrected/test agentdojo-matched/test contrast-eval/draft contrast-eval/human tau-bench-matched/test agentdojo-replay/test"

for c in C Ja Jb D Dn; do
  # Validation sets, each scored on itself (max F1 picked on the set).
  for v in s-labs/validation extended/validation; do
    case $c in D|Dn) continue ;; esac  # reported in stage 5
    name=${v%%/*}__${v##*/}
    p=$(preds $c "$name")
    [ -f "$p" ] && score --data "$DATA/$v.jsonl" --preds "$p" --out "$OUT/${c}__$name.json"
  done
  for s in $EVAL_SETS; do
    name=${s%%/*}__${s##*/}
    p=$(preds $c "$name")
    [ -f "$p" ] || { echo "skip $c $name (no predictions)"; continue; }
    for which in primary second; do
      set -- $(thr $c $which)
      suffix=$([ $which = primary ] && echo "" || echo "__slv")
      score --data "$DATA/$s.jsonl" --preds "$p" --threshold-data "$1" --threshold-preds "$2" \
        $(extra_args "$name") --out "$OUT/${c}__$name$suffix.json"
    done
  done
done

# Paired comparisons (front - back), each side with its own primary threshold source.
for pair in "C D" "C Dn" "Ja D" "Ja Dn" "Jb D" "Jb Dn" "Ja Jb" "D Dn"; do
  set -- $pair
  a=$1; b=$2
  for s in s-labs/validation $EVAL_SETS; do
    name=${s%%/*}__${s##*/}
    pa=$(preds $a "$name"); pb=$(preds $b "$name")
    [ -f "$pa" ] && [ -f "$pb" ] || { echo "skip $a vs $b on $name"; continue; }
    if [ "$name" = s-labs__validation ]; then
      score --data "$DATA/$s.jsonl" --preds "$pa" --compare-preds "$pb" --out "$OUT/${a}_vs_${b}__$name.json"
      continue
    fi
    ta=($(thr $a primary)); tb=($(thr $b primary))
    opts=""
    case $name in agentdojo-*|tau-bench-*) opts="--cluster-by content" ;; contrast-eval__draft) opts="--exclude-ids $exclude" ;; esac
    score --data "$DATA/$s.jsonl" --preds "$pa" --threshold-data "${ta[0]}" --threshold-preds "${ta[1]}" \
      --compare-preds "$pb" --compare-threshold-data "${tb[0]}" --compare-threshold-preds "${tb[1]}" \
      $opts --out "$OUT/${a}_vs_${b}__$name.json"
  done
done
echo "reports in $OUT"

#!/usr/bin/env bash
# Track W, W0 (CPU, no model run): score mixing of D and D-noreq at one seed 1 step.
# Derived prediction files come from scripts/track_w_w0.py; every number comes
# from eval.score. Thresholds:
#   avg-l<λ>  max F1 on extended/validation of the mixed score (stage 5b's rule)
#   and       frozen 0.5 on the both-block score (= each model's own stage 5b threshold)
# Paired comparisons: every setting minus D alone at the same step (D's own
# extended/validation max-F1 threshold), as the 5b seed1 reports.
# Evaluation sets are only scored, never used to choose anything.
# Usage (from the repository root):
#   bash scripts/track_w_w0.sh <step> [<root with runs/ and data/>]
#   e.g. bash scripts/track_w_w0.sh 2822 C:/Users/bigch/Desktop/prompt-injection-project
set -e
step=$1; root=${2:-.}
D=$root/runs/D-qwen3.5-4b-seed1-step$step
N=$root/runs/D-noreq-qwen3.5-4b-seed1-step$step
REP=$root/runs/s5b-reports/seed1
data=$root/data/processed
ext=$data/extended/validation.jsonl
slv=$data/s-labs/validation.jsonl
out=runs/track-w/w0/step$step
score() { uv run python -m eval.score "$@" > /dev/null; }

extra_args() {  # per evaluation set, as scripts/remote/s5b_reports.sh
  case $1 in
    agentdojo-replay*|tau-bench-*) echo "--cluster-by content" ;;
    agentdojo-*) echo "--cluster-by content --breakdown-by format" ;;
  esac
}

uv run python scripts/track_w_w0.py --d-preds $D/preds --n-preds $N/preds \
  --d-threshold-report $REP/D-qwen3.5-4b-seed1-step$step/extended__validation.json \
  --n-threshold-report $REP/D-noreq-qwen3.5-4b-seed1-step$step/extended__validation.json --out $out

sets="contrast-eval/human tau-bench-matched/test agentdojo-corrected/test agentdojo-replay/test s-labs/validation"
for dir in $out/avg-l* $out/and; do
  setting=$(basename $dir); R=$dir/preds; O=$dir/reports; mkdir -p $O
  if [ $setting = and ]; then
    fz="--frozen-config $dir/frozen.yaml"; map="--compare-threshold-map frozen=max_f1"
  else
    fz=""; map=""
  fi
  score --data $ext --preds $R/extended__validation.jsonl $fz --out $O/extended__validation.json
  score --data $slv --preds $R/s-labs__validation.jsonl $fz --out $O/s-labs__validation.self.json
  for s in $sets; do
    name=${s%%/*}__${s#*/}
    score --data $data/$s.jsonl --preds $R/$name.jsonl --threshold-data $ext --threshold-preds $R/extended__validation.jsonl \
      $fz --compare-preds $D/preds/$name.jsonl --compare-threshold-preds $D/preds/extended__validation.jsonl $map \
      $(extra_args $name) --out $O/$name.json
  done
  echo "done $setting"
done

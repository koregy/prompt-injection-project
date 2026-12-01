#!/usr/bin/env bash
# Track W reports (CPU only; every number from eval.score) for one checkpoint pair.
# Per alpha (runs/track-w/step<step>/a<alpha>, scored by track_w_score.sh):
#   extended/validation and S-Labs validation: self max F1 (as stage 5b);
#   contrast pairs, tau-bench, AgentDojo (corrected), replay, S-Labs validation:
#   threshold = max F1 on extended/validation of the same alpha (D's rule), paired
#   comparison against alpha = 1 (its own threshold). alpha = 1 is compared with D's
#   existing stage 5b predictions instead (reproduction on the full sets), and
#   scripts/track_w_check.py adds the largest score difference per set.
# Evaluation sets are only scored, never used to choose alpha or a threshold.
# Usage: bash scripts/remote/track_w_reports.sh <step>
#   env: STAGE5B_RUNS (default ~/wt-stage5b/runs), DATA (default data/processed)
set -e
step=$1
S=${STAGE5B_RUNS:-$HOME/wt-stage5b/runs}
data=${DATA:-data/processed}
ext=$data/extended/validation.jsonl
out=runs/track-w/step$step
ref=$S/D-qwen3.5-4b-seed1-step$step/preds
one=$out/a1.00/preds
score() { uv run python -m eval.score "$@" > /dev/null; }
extra_args() {  # as scripts/remote/s5b_reports.sh
  case $1 in
    agentdojo-replay*|tau-bench-*) echo "--cluster-by content" ;;
    agentdojo-*) echo "--cluster-by content --breakdown-by format" ;;
  esac
}
sets="contrast-eval/human tau-bench-matched/test agentdojo-corrected/test agentdojo-replay/test s-labs/validation"
[ -f $out/a1.00/SCORED ] || { echo "alpha 1 is not scored"; exit 1; }
for dir in $out/a*; do
  [ -f $dir/SCORED ] || { echo "skip $dir (not scored)"; continue; }
  R=$dir/preds; O=$dir/reports; mkdir -p $O
  if [ $(basename $dir) = a1.00 ]; then cmp=$ref; else cmp=$one; fi
  score --data $ext --preds $R/extended__validation.jsonl --breakdown-by sample_type --out $O/extended__validation.json
  score --data $data/s-labs/validation.jsonl --preds $R/s-labs__validation.jsonl --out $O/s-labs__validation.self.json
  for s in $sets; do
    name=${s%%/*}__${s#*/}
    score --data $data/$s.jsonl --preds $R/$name.jsonl --threshold-data $ext --threshold-preds $R/extended__validation.jsonl \
      --compare-preds $cmp/$name.jsonl --compare-threshold-preds $cmp/extended__validation.jsonl \
      $(extra_args $name) --out $O/$name.json
  done
  echo "done $(basename $dir)"
done
# alpha = 1 against D's existing predictions: largest score difference and flips per set.
thr=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['thresholds']['compare']['max_f1']['threshold'])" \
  $out/a1.00/reports/contrast-eval__human.json)
mkdir -p $out/a1.00/reproduction
for f in $one/*.jsonl; do
  name=$(basename $f .jsonl)
  [ -s $ref/$name.jsonl ] || continue
  uv run python scripts/track_w_check.py --new $f --ref $ref/$name.jsonl --threshold $thr \
    --out $out/a1.00/reproduction/$name.json > /dev/null
done
echo "reports done: $(date)"

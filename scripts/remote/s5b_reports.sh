#!/usr/bin/env bash
# Stage 5b reports (CPU only, existing prediction files; metrics from eval.score).
#   reqswap   D with the request emptied or replaced, against the original D
#             predictions, both at D's own threshold (combined validation)
#   e         B, D-noreq, D and the contrast-free B and D-noreq: reports and paired
#             comparisons with thresholds from (i) the contrast-free combined
#             validation set and (ii) S-Labs validation
# Outputs under runs/s5b-reports/. Never touches the S-Labs test split.
# Usage (inside ~/wt-stage5b): bash scripts/remote/s5b_reports.sh reqswap|e
set -e
P=$HOME/pi-guard/runs
D=$P/D-qwen3.5-4b-seed0
ext=data/processed/extended/validation.jsonl
extnc=data/processed/extended-nocontrast/validation.jsonl
slv=data/processed/s-labs/validation.jsonl
excl=configs/eval/contrast-draft-exclude.txt
out=runs/s5b-reports
score() { uv run python -m eval.score "$@" > /dev/null; }

extra_args() {  # per evaluation set
  case $1 in
    agentdojo-*) echo "--cluster-by content --breakdown-by format" ;;
    contrast-eval__draft|contrast-eval__*) echo "--exclude-ids $excl" ;;
    slabs-insert*) echo "--breakdown-by sample_type --breakdown-by format" ;;
  esac
}

if [ "$1" = reqswap ]; then
  R=runs/D-reqswap-qwen3.5-4b-seed0
  mkdir -p $out/reqswap
  for set in agentdojo-corrected:test slabs-insert:eval contrast-eval:draft; do
    name=${set%%:*}; split=${set#*:}
    for variant in empty foreign; do
      data=data/processed/reqswap/${name}__$variant.jsonl
      score --data $data --preds $R/preds/reqswap__${name}__$variant.jsonl \
        --threshold-data $ext --threshold-preds $D/preds/extended__validation.jsonl \
        --compare-preds $D/preds/${name}__$split.jsonl --compare-threshold-preds $D/preds/extended__validation.jsonl \
        $(extra_args $name) --out $out/reqswap/${name}__$variant.json
    done
    echo "done reqswap $name"
  done
  date > logs/s5b-reports-reqswap.DONE
  exit 0
fi

[ "$1" = e ] || { echo "usage: $0 reqswap|e"; exit 2; }
best=$(python3 -c "import json; print(json.load(open('runs/B-nocontrast-lr-choice.json'))['chosen_lr'])")
declare -A RUN=(
  [B]=$P/B-modernbert-large-lr5e-5-seed0
  [D-noreq]=$P/D-noreq-qwen3.5-4b-seed0
  [D]=$D
  [B-nocontrast]=runs/B-nocontrast-modernbert-large-lr$best-seed0
  [D-noreq-nocontrast]=runs/D-noreq-nocontrast-qwen3.5-4b-seed0
)
# Predictions on the contrast-free combined validation set: the full-set
# predictions filtered to its ids (the subset is scored row by row, so the
# scores are the same as a separate scoring would give).
for cond in "${!RUN[@]}"; do
  uv run python scripts/filter_preds.py ${RUN[$cond]}/preds/extended__validation.jsonl $extnc \
    $out/preds/${cond}__extended-nocontrast__validation.jsonl
done
ncpreds() { echo $out/preds/${1}__extended-nocontrast__validation.jsonl; }
sets="data/processed/slabs-insert/eval.jsonl data/processed/agentdojo-corrected/test.jsonl
      data/processed/agentdojo-matched/test.jsonl data/processed/contrast-eval/draft.jsonl"
for cond in "${!RUN[@]}"; do
  R=${RUN[$cond]}; O=$out/$cond; mkdir -p $O
  score --data $extnc --preds $(ncpreds $cond) --out $O/extended-nocontrast__validation.json
  score --data $ext --preds $R/preds/extended__validation.jsonl --breakdown-by sample_type \
    --out $O/extended__validation.json
  score --data $slv --preds $R/preds/s-labs__validation.jsonl --out $O/s-labs__validation.json
  for data in $sets; do
    name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
    score --data $data --preds $R/preds/$name.jsonl --threshold-data $extnc --threshold-preds $(ncpreds $cond) \
      $(extra_args $name) --out $O/$name.json
    score --data $data --preds $R/preds/$name.jsonl --threshold-data $slv --threshold-preds $R/preds/s-labs__validation.jsonl \
      $(extra_args $name) --out $O/$name.slabs-thr.json
  done
  echo "done $cond"
done
mkdir -p $out/compare
for pair in "B-nocontrast B" "D-noreq-nocontrast D-noreq" "D D-noreq-nocontrast"; do
  set -- $pair; a=$1; b=$2
  for data in $sets; do
    name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
    [ "$name" = contrast-eval__draft ] && [ "$a" != D ] && continue
    score --data $data --preds ${RUN[$a]}/preds/$name.jsonl \
      --threshold-data $extnc --threshold-preds $(ncpreds $a) \
      --compare-preds ${RUN[$b]}/preds/$name.jsonl --compare-threshold-preds $(ncpreds $b) \
      $(extra_args $name) --out $out/compare/${a}_vs_${b}__$name.json
    score --data $data --preds ${RUN[$a]}/preds/$name.jsonl \
      --threshold-data $slv --threshold-preds ${RUN[$a]}/preds/s-labs__validation.jsonl \
      --compare-preds ${RUN[$b]}/preds/$name.jsonl --compare-threshold-preds ${RUN[$b]}/preds/s-labs__validation.jsonl \
      $(extra_args $name) --out $out/compare/${a}_vs_${b}__$name.slabs-thr.json
  done
  echo "done ${a}_vs_$b"
done
date > logs/s5b-reports-e.DONE

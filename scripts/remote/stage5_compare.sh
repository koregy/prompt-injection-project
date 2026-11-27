#!/usr/bin/env bash
# Stage 5 paired comparisons (eval.score --compare-preds), main minus compare:
#   B - A, B - A-window, D-no-request - D-basic, D - D-no-request
# on the S-Labs insertion set and both AgentDojo label versions (D - D-no-request
# also on the contrast-pair draft). Two threshold variants per comparison:
#   <name>__<set>.json            each condition's own validation set (extended
#                                 conditions: combined validation; S-Labs-only
#                                 conditions: S-Labs validation)
#   <name>__<set>.slabs-thr.json  both thresholds from S-Labs validation
# Usage (inside ~/wt-stage5 on the GPU PC, CPU only): bash scripts/remote/stage5_compare.sh <B run id>
set -e
P=~/pi-guard/runs
A=$P/A-modernbert-large-lr2e-5-seed0
AW=$P/A-window-modernbert-large-lr2e-5-seed0
DB=$P/D-basic-qwen3.5-4b-seed0
B=runs/$1
DN=runs/D-noreq-qwen3.5-4b-seed0
D=runs/D-qwen3.5-4b-seed0
ext=data/processed/extended/validation.jsonl
slv=data/processed/s-labs/validation.jsonl
out=runs/stage5-compare
mkdir -p $out
# name main main-validation compare compare-validation
for contrast in "B_vs_A $B $ext $A $slv" "B_vs_A-window $B $ext $AW $slv" \
                "D-noreq_vs_D-basic $DN $ext $DB $slv" "D_vs_D-noreq $D $ext $DN $ext"; do
  set -- $contrast; name=$1; main=$2; mval=$3; other=$4; oval=$5
  mval_name=$(basename "$(dirname "$mval")")__$(basename "$mval" .jsonl)
  oval_name=$(basename "$(dirname "$oval")")__$(basename "$oval" .jsonl)
  sets="data/processed/slabs-insert/eval.jsonl data/processed/agentdojo-corrected/test.jsonl data/processed/agentdojo-matched/test.jsonl"
  [ "$name" = D_vs_D-noreq ] && sets="$sets data/processed/contrast-eval/draft.jsonl"
  for data in $sets; do
    set_name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
    uv run python -m eval.score --data $data --preds $main/preds/$set_name.jsonl \
      --threshold-data $mval --threshold-preds $main/preds/$mval_name.jsonl \
      --compare-preds $other/preds/$set_name.jsonl \
      --compare-threshold-data $oval --compare-threshold-preds $other/preds/$oval_name.jsonl \
      --out $out/${name}__$set_name.json > /dev/null
    uv run python -m eval.score --data $data --preds $main/preds/$set_name.jsonl \
      --threshold-data $slv --threshold-preds $main/preds/s-labs__validation.jsonl \
      --compare-preds $other/preds/$set_name.jsonl --compare-threshold-preds $other/preds/s-labs__validation.jsonl \
      --out $out/${name}__$set_name.slabs-thr.json > /dev/null
  done
  echo "done $name"
done
date > logs/s5-compare.DONE

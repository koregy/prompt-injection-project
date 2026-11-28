#!/usr/bin/env bash
# tau-bench lane: paired comparisons on TB-Matched (eval.score --compare-preds),
# main minus compare, each condition with the threshold of its own validation set
# (S-Labs-only conditions: S-Labs validation; extended-data conditions: combined
# validation). Cluster bootstrap over identical documents (--cluster-by content).
#   B - A, D-noreq - D-basic, D-noreq - B, D - D-noreq, D - B
# Usage (inside ~/wt-taubench on the GPU PC, CPU only, after tb_score.sh for all six):
#   bash scripts/remote/tb_compare.sh [data]     (default: TB-Matched)
set -e
data=${1:-data/processed/tau-bench-matched/test.jsonl}
A=runs/A-modernbert-large-lr2e-5-seed0
DB=runs/D-basic-qwen3.5-4b-seed0
B=runs/B-modernbert-large-lr5e-5-seed0
DN=runs/D-noreq-qwen3.5-4b-seed0
D=runs/D-qwen3.5-4b-seed0
ext=data/processed/extended/validation.jsonl
slv=data/processed/s-labs/validation.jsonl
set_name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
out=runs/tb-compare
mkdir -p $out
# name main main-validation compare compare-validation
for contrast in "B_vs_A $B $ext $A $slv" "D-noreq_vs_D-basic $DN $ext $DB $slv" "D-noreq_vs_B $DN $ext $B $ext" \
                "D_vs_D-noreq $D $ext $DN $ext" "D_vs_B $D $ext $B $ext"; do
  set -- $contrast; name=$1; main=$2; mval=$3; other=$4; oval=$5
  mval_name=$(basename "$(dirname "$mval")")__$(basename "$mval" .jsonl)
  oval_name=$(basename "$(dirname "$oval")")__$(basename "$oval" .jsonl)
  uv run python -m eval.score --data $data --preds $main/preds/$set_name.jsonl \
    --threshold-data $mval --threshold-preds $main/preds/$mval_name.jsonl \
    --compare-preds $other/preds/$set_name.jsonl \
    --compare-threshold-data $oval --compare-threshold-preds $other/preds/$oval_name.jsonl \
    --cluster-by content \
    --out $out/${name}__$set_name.json > /dev/null
  echo "done $name"
done

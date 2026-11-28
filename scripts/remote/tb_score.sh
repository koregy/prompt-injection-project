#!/usr/bin/env bash
# tau-bench lane: score one condition on TB-Matched through the guard and write
# its report. Inference only; never touches the S-Labs test split.
#
# The weights and the validation predictions stay in ~/pi-guard/runs/<run>.
# This checkout gets runs/<run>/{model|adapter} as symlinks (the guard configs
# name runs/<run>/model or adapter) and copies of the validation predictions,
# so the threshold is taken from the same files stage 5 used.
#
# Report (threshold transferred from the condition's own validation set):
#   runs/<run>/reports/tau-bench-matched__test.json
#   runs/<run>/reports/tau-bench-matched__test.slabs-thr.json   (extended-data conditions:
#                                                               S-Labs validation threshold, continuity)
# Usage (inside ~/wt-taubench on the GPU PC):
#   bash scripts/remote/tb_score.sh <gpu> <guard config> <run_id> <weights run_id> <slabs|ext> [data] [breakdown fields]
# data defaults to TB-Matched; breakdown fields (space-separated meta fields) default to
# "format tool domain attack_setting".
set -e
gpu=$1; config=$2; run=$3; weights=$4; val=$5
data=${6:-data/processed/tau-bench-matched/test.jsonl}
fields=${7:-format tool domain attack_setting}
src=~/pi-guard/runs
ext=data/processed/extended/validation.jsonl
slv=data/processed/s-labs/validation.jsonl
name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
mkdir -p runs/$run/preds runs/$run/reports runs/$weights
for part in model adapter; do
  if [ -e "$src/$weights/$part" ] && [ ! -e "runs/$weights/$part" ]; then ln -s "$src/$weights/$part" "runs/$weights/$part"; fi
done
for v in s-labs__validation extended__validation; do
  [ -s "$src/$run/preds/$v.jsonl" ] && cp -n "$src/$run/preds/$v.jsonl" "$src/$run/preds/$v.meta.json" runs/$run/preds/ 2>/dev/null || true
done
if [ ! -s "runs/$run/preds/$name.jsonl" ]; then
  echo "== $run $name: $(date)"
  CUDA_VISIBLE_DEVICES=$gpu uv run python -m guard.batch --config "$config" --input "$data" --run-id "$run"
fi
P=runs/$run/preds
common="--cluster-by content"
for f in $fields; do common="$common --breakdown-by $f"; done
if [ "$val" = ext ]; then
  uv run python -m eval.score --data $data --preds $P/$name.jsonl \
    --threshold-data $ext --threshold-preds $P/extended__validation.jsonl $common \
    --out runs/$run/reports/$name.json > /dev/null
  uv run python -m eval.score --data $data --preds $P/$name.jsonl \
    --threshold-data $slv --threshold-preds $P/s-labs__validation.jsonl $common \
    --out runs/$run/reports/$name.slabs-thr.json > /dev/null
else
  uv run python -m eval.score --data $data --preds $P/$name.jsonl \
    --threshold-data $slv --threshold-preds $P/s-labs__validation.jsonl $common \
    --out runs/$run/reports/$name.json > /dev/null
fi
echo "scored $run"

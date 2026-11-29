#!/usr/bin/env bash
# Stage 5b, GPU job: the hand-written contrast pairs (contrast-eval/human.jsonl,
# evaluation only) scored by the stage 5 runs B, D-noreq and D, and through D with
# the request emptied or replaced. Predictions go to this checkout's
# runs/<stage 5 run id>/preds (the stage 5 prediction files are copied next to them,
# so the reports read one folder per condition), then the reports (CPU).
# Usage: bash scripts/remote/s5b_chain_human.sh <gpu>
set -e
gpu=$1
P=$HOME/pi-guard/runs
human=data/processed/contrast-eval/human.jsonl
rm -f logs/s5b-human.DONE
uv run python -m dataprep.reqswap $human --name contrast-human
for pair in "B-modernbert-large-lr5e-5-seed0 B model" "D-noreq-qwen3.5-4b-seed0 D-noreq adapter" \
            "D-qwen3.5-4b-seed0 D adapter"; do
  set -- $pair; run=$1; cond=$2; kind=$3
  mkdir -p runs/$run/preds
  cp -n $P/$run/preds/*.jsonl $P/$run/preds/*.meta.json runs/$run/preds/
  bash scripts/remote/s5b_score.sh $gpu configs/guard/$cond.yaml $P/$run/$kind $run $human
done
bash scripts/remote/s5b_score.sh $gpu configs/guard/D.yaml $P/D-qwen3.5-4b-seed0/adapter D-reqswap-qwen3.5-4b-seed0 \
  data/processed/reqswap/contrast-human__empty.jsonl data/processed/reqswap/contrast-human__foreign.jsonl
bash scripts/remote/s5b_reports.sh human
date > logs/s5b-human.DONE

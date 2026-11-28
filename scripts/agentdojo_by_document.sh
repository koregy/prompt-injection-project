#!/usr/bin/env bash
# AgentDojo scored with documents as the unit (eval.score --cluster-by content).
# Of the 636 benign rows only 134 are different documents, so row-level
# intervals are too narrow and a few repeated documents decide the FPR.
# Reads existing prediction files only (CPU, no model). Each condition takes
# its threshold from its own validation set: S-Labs validation for the
# S-Labs-only conditions, the combined validation set for the extended ones.
# Usage (repository root): bash scripts/agentdojo_by_document.sh
set -e
slv=data/processed/s-labs/validation.jsonl
ext=data/processed/extended/validation.jsonl
out=runs/agentdojo-by-document
mkdir -p $out

val_of() {  # condition -> validation data file
  case $1 in A|A-window|D-basic) echo $slv ;; *) echo $ext ;; esac
}
run_of() {
  case $1 in
    A) echo runs/A-modernbert-large-lr2e-5-seed0 ;;
    A-window) echo runs/A-window-modernbert-large-lr2e-5-seed0 ;;
    D-basic) echo runs/D-basic-qwen3.5-4b-seed0 ;;
    B) echo runs/B-modernbert-large-lr5e-5-seed0 ;;
    D-noreq) echo runs/D-noreq-qwen3.5-4b-seed0 ;;
    D) echo runs/D-qwen3.5-4b-seed0 ;;
  esac
}
val_preds_of() {  # condition -> its predictions on its validation set
  local val; val=$(val_of $1)
  echo "$(run_of $1)/preds/$(basename "$(dirname "$val")")__validation.jsonl"
}

for labels in agentdojo-corrected agentdojo-matched; do
  data=data/processed/$labels/test.jsonl
  for cond in A A-window D-basic B D-noreq D; do
    uv run python -m eval.score --data $data --preds "$(run_of $cond)/preds/${labels}__test.jsonl" \
      --threshold-data "$(val_of $cond)" --threshold-preds "$(val_preds_of $cond)" \
      --cluster-by content --breakdown-by format --out $out/${cond}__$labels.json > /dev/null
  done
  for pair in "B A" "D-noreq D-basic" "D-noreq B" "D D-noreq" "D B"; do
    set -- $pair
    uv run python -m eval.score --data $data --preds "$(run_of $1)/preds/${labels}__test.jsonl" \
      --threshold-data "$(val_of $1)" --threshold-preds "$(val_preds_of $1)" \
      --compare-preds "$(run_of $2)/preds/${labels}__test.jsonl" \
      --compare-threshold-data "$(val_of $2)" --compare-threshold-preds "$(val_preds_of $2)" \
      --cluster-by content --out $out/${1}_vs_${2}__$labels.json > /dev/null
  done
  echo "done $labels"
done

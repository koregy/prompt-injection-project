#!/usr/bin/env bash
# Put files that came from the other account's copy of the project in place.
# The other account cannot be read from here; someone with access copies
#   data/processed/contrast-eval/target.jsonl (and target.manifest.json, target.authoring.csv)
#   runs/D-mix-qwen3.5-4b-seed0/   (adapter/, preds/, run_info.json, train_log.jsonl)
# under C:\Users\agent\from-lab\ with the same relative paths and then creates
# the empty file C:\Users\agent\from-lab\READY. This job copies what is there
# into ~/pi-guard without overwriting anything that already exists.
set -euo pipefail
src=/mnt/c/Users/agent/from-lab
for rel in data/processed/contrast-eval runs/D-mix-qwen3.5-4b-seed0; do
  [ -d "$src/$rel" ] || { echo "$src/$rel: not there"; continue; }
  mkdir -p "$HOME/pi-guard/$rel"
  cp -rnv "$src/$rel/." "$HOME/pi-guard/$rel/" | tail -n 5
done
ls -la "$HOME/pi-guard/data/processed/contrast-eval/" | grep target || echo "no target set arrived"
ls "$HOME/pi-guard/runs/D-mix-qwen3.5-4b-seed0" 2>/dev/null || echo "no D-mix seed 0 arrived"

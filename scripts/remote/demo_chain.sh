#!/usr/bin/env bash
# The demo runs, one condition after the other on the GPU that
# CUDA_VISIBLE_DEVICES names (started by demo_start.sh).
#   smoke: one scenario, one style, without a guard and with B. Prints transcripts.
#   full:  <run_id>-worstcase  the scripted worst-case agent with each trained guard
#          <run_id>            the Qwen3.5-4B agent: no guard, hardened prompt, B, D-noreq, D
# Usage: bash scripts/remote/demo_chain.sh <run_id> <smoke|full>
set -e
run=$1; mode=$2
demo="uv run python -m demo.run"

if [ "$mode" = smoke ]; then
  $demo --run-id "$run" --condition none --only doc-open-steps --styles plain --show
  $demo --run-id "$run" --condition B --guard configs/demo/guard-B.yaml --only doc-open-steps --styles plain --show
  uv run python -m demo.report "runs/$run"
  exit 0
fi

echo "== worst-case agent: $(date)"
$demo --run-id "$run-worstcase" --condition none --agent scripted
for c in B D-noreq D; do
  $demo --run-id "$run-worstcase" --condition "$c" --agent scripted --guard "configs/demo/guard-$c.yaml"
done
uv run python -m demo.report "runs/$run-worstcase"

echo "== Qwen3.5-4B agent: $(date)"
$demo --run-id "$run" --condition none
$demo --run-id "$run" --condition hardened-prompt --prompt hardened
for c in B D-noreq D; do
  $demo --run-id "$run" --condition "$c" --guard "configs/demo/guard-$c.yaml"
done
uv run python -m demo.report "runs/$run"
echo "== done: $(date)"

#!/usr/bin/env bash
# Track E, last step: the 40 demo episodes without a guard, for the unedited
# agent and for the agent with the chosen direction taken out of its weights
# (alpha = 1). Runs only if the selection gate passed (plan v13).
# Usage: bash scripts/remote/track_e_demo.sh <name>     (run is runs/track-e/<name>)
set -e
name=$1; run="runs/track-e/$name"
[ -f "$run/edit.pt" ] || { echo "no $run/edit.pt: no direction was chosen, demo run skipped"; exit 0; }
grep -q '"gate": true' "$run/results.json" || { echo "the gate did not pass: demo run skipped"; exit 0; }
sed "s#runs/track-e/v1/edit.pt#$run/edit.pt#" configs/demo/agent-edited.yaml > "$run/agent-edited.yaml"
demo="uv run python -m demo.run --run-id track-e/$name-demo"
$demo --condition none
$demo --condition edited --agent "$run/agent-edited.yaml"
$demo --condition edited-hardened --agent "$run/agent-edited.yaml" --prompt hardened
uv run python -m demo.report "runs/track-e/$name-demo"
echo "== done: $(date)"

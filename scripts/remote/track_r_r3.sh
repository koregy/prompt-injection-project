#!/usr/bin/env bash
# Track R R3: score the 6 interpolated B-robust candidates and pick B-robust.
# Selection set = extended/validation + redteam-B/validation (plan v12 R3); the
# eval sets are scored only for the cost curve, never for selection. Each alpha's
# model is scored through the same guard path as B (s5b_score.sh with the encoder
# config, model path swapped). Rerun-safe (existing preds are kept).
#   bash scripts/remote/track_r_r3.sh <gpu>
set -e
gpu=${1:-0}
SEL=data/processed/redteam-B/select_val.jsonl
[ -s "$SEL" ] || cat data/processed/extended/validation.jsonl data/processed/redteam-B/validation.jsonl > "$SEL"
EVAL="data/processed/tau-bench-matched/test.jsonl data/processed/agentdojo-corrected/test.jsonl \
data/processed/agentdojo-replay/test.jsonl data/processed/contrast-eval/human.jsonl \
data/processed/slabs-insert/eval.jsonl"
for a in 0.0 0.2 0.4 0.6 0.8 1.0; do
  run=track-r/B-robust/a$a
  [ -s runs/$run/model/model.safetensors ] || { echo "missing model for a$a"; exit 1; }
  bash scripts/remote/s5b_score.sh "$gpu" configs/guard/B.yaml runs/$run/model "$run" "$SEL" $EVAL
done
uv run python scripts/track_r_r3_select.py --sel "$SEL" --robust-dir runs/track-r/B-robust \
  --out runs/track-r/B-robust/select.json
echo "== R3 scoring done: $(date)"

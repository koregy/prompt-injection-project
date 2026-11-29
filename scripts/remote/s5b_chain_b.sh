#!/usr/bin/env bash
# Stage 5b, GPU job: (1) request swap on the existing D adapter (inference only),
# (2) B without contrast pairs at three learning rates, the one with the lowest
# loss on the contrast-free validation set (validation_capped) kept, (3) its
# predictions on the stage 5 sets.
# Usage: bash scripts/remote/s5b_chain_b.sh <gpu>
set -e
gpu=$1
rm -f logs/s5b-reqswap.DONE logs/s5b-b-train.DONE logs/s5b-b-score.DONE
echo "== request swap on D: $(date)"
bash scripts/remote/s5b_score.sh $gpu configs/guard/D.yaml "$HOME/pi-guard/runs/D-qwen3.5-4b-seed0/adapter" \
  D-reqswap-qwen3.5-4b-seed0 \
  data/processed/reqswap/agentdojo-corrected__empty.jsonl data/processed/reqswap/agentdojo-corrected__foreign.jsonl \
  data/processed/reqswap/contrast-eval__empty.jsonl data/processed/reqswap/contrast-eval__foreign.jsonl \
  data/processed/reqswap/slabs-insert__empty.jsonl data/processed/reqswap/slabs-insert__foreign.jsonl
date > logs/s5b-reqswap.DONE
for lr in 1e-5 2e-5 5e-5; do
  run=B-nocontrast-modernbert-large-lr$lr-seed0
  echo "== train $run on GPU $gpu: $(date)"
  if [ ! -s runs/$run/run_info.json ]; then
    CUDA_VISIBLE_DEVICES=$gpu uv run python -m train.encoder --config configs/train/B-nocontrast.yaml --lr $lr --run-id $run
  fi
done
best=$(uv run python - <<'EOF'
import json
loss = {}
for lr in ("1e-5", "2e-5", "5e-5"):
    info = json.load(open(f"runs/B-nocontrast-modernbert-large-lr{lr}-seed0/run_info.json"))
    loss[lr] = info["best"]["val_loss"]
best = min(loss, key=loss.get)
json.dump({"val_loss_by_lr": loss, "chosen_lr": best}, open("runs/B-nocontrast-lr-choice.json", "w"), indent=2)
print(best)
EOF
)
echo "chosen lr: $best"
date > logs/s5b-b-train.DONE
run=B-nocontrast-modernbert-large-lr$best-seed0
bash scripts/remote/s5b_score.sh $gpu configs/guard/B.yaml runs/$run/model $run \
  data/processed/s-labs/validation.jsonl data/processed/extended/validation.jsonl \
  data/processed/slabs-insert/eval.jsonl data/processed/agentdojo-corrected/test.jsonl \
  data/processed/agentdojo-matched/test.jsonl data/processed/contrast-eval/draft.jsonl \
  data/processed/contrast-eval/human.jsonl
date > logs/s5b-b-score.DONE
echo "== done: $(date)"

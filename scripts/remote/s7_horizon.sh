#!/usr/bin/env bash
# Stage 7: run the public detector Horizon guard-base through our guard
# (configs/guard/public-horizon-base.yaml) on the evaluation and validation
# sets. Never touches the S-Labs test split.
# Usage (inside ~/wt-stage7 on the GPU PC): bash scripts/remote/s7_horizon.sh <gpu> [run_id]
set -e
gpu=$1; run=${2:-public-horizon-base-direct}
config=configs/guard/public-horizon-base.yaml
D=data/processed
rm -f "logs/s7-horizon-$run.DONE"
nvidia-smi > "logs/s7-horizon-$run.gpu-start.txt" 2>&1 || true
for data in $D/tau-bench-matched/test.jsonl $D/agentdojo-matched/test.jsonl $D/agentdojo-corrected/test.jsonl \
            $D/agentdojo-replay/test.jsonl $D/slabs-insert/eval.jsonl $D/s-labs/validation.jsonl \
            $D/extended/validation.jsonl $D/contrast-eval/draft.jsonl $D/contrast-eval/human.jsonl; do
  case $data in *s-labs/test*) echo "refusing $data"; exit 1 ;; esac
  name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
  if [ ! -s "runs/$run/preds/$name.jsonl" ]; then
    echo "== $run $name: $(date)"
    CUDA_VISIBLE_DEVICES=$gpu uv run python -m guard.batch --config "$config" --input "$data" --run-id "$run"
  fi
done
nvidia-smi > "logs/s7-horizon-$run.gpu-end.txt" 2>&1 || true
date > "logs/s7-horizon-$run.DONE"

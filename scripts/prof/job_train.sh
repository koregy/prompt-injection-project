#!/usr/bin/env bash
# One training job of the professor follow-up queue: train a seed with the
# seed-0 config (only --seed and --run-id change), then the scoring chain
# (scripts/prof/chain.py) and, for request-reading conditions, the tau-bench
# fixed-request control. Every step is skipped when its result exists.
#   bash scripts/prof/job_train.sh <kind> <seed>
# kinds: B, B-adv2, D, D-noreq, D-mix, Q-head-nocontrast, A-decision-nocontrast
# PF_SMOKE=1: a few rows, one epoch, run folders prefixed pfsmoke-.
set -euo pipefail
kind=$1; seed=$2
PY=${PY:-.venv/bin/python}
pre=""; limit=""
if [ "${PF_SMOKE:-}" = 1 ]; then pre="pfsmoke-"; limit="--limit-train 48 --limit-val 48 --epochs 1"; fi

train() {  # module config run [extra args]
  local module=$1 config=$2 run=$3; shift 3
  if [ -s "runs/$run/run_info.json" ]; then echo "== $run: trained already"; return 0; fi
  echo "== train $run: $(date)"
  $PY -m scripts.prof.capped "$module" --config "$config" --seed "$seed" --run-id "$run" $limit "$@"
}

case $kind in
  B)
    run=${pre}B-modernbert-large-lr5e-5-seed$seed
    train train.encoder configs/train/B.yaml "$run" ;;
  B-adv2)   # the same B seed 0 and the same training-side attacks; only the seed of the continued training changes
    run=${pre}B-adv2-modernbert-large-lr1e-5-seed$seed
    train train.encoder configs/train/B-adv2.yaml "$run" ;;
  D)
    run=${pre}D-qwen3.5-4b-seed$seed
    train train.decision configs/train/D.yaml "$run" --save-every-eval ;;
  D-noreq)
    run=${pre}D-noreq-qwen3.5-4b-seed$seed
    train train.decision configs/train/D-noreq.yaml "$run" --save-every-eval ;;
  D-mix)
    run=${pre}D-mix-qwen3.5-4b-seed$seed
    if [ ! -s data/processed/extended-mix/train.jsonl ]; then
      echo "== build data/processed/extended-mix (scripts/request_mix_set.py, seed 0): $(date)"
      $PY -I scripts/request_mix_set.py
    fi
    sha256sum data/processed/extended-mix/train.jsonl
    train train.decision configs/train/D-mix.yaml "$run" --save-every-eval ;;
  Q-head-nocontrast)
    run=${pre}Q-head-nocontrast-qwen3.5-4b-seed$seed
    train train.decision configs/train/Q-head-nocontrast.yaml "$run" ;;
  A-decision-nocontrast)
    lrs="1e-5 2e-5 5e-5"; [ -n "$pre" ] && lrs="5e-5"
    for lr in $lrs; do
      train train.encoder configs/train/A-decision-nocontrast.yaml \
        "${pre}A-decision-nocontrast-modernbert-large-lr$lr-seed$seed" --lr "$lr"
    done
    choice=runs/${pre}A-decision-nocontrast-lr-choice-seed$seed.json
    lr=$($PY - "$pre" "$seed" "$choice" $lrs <<'PYEOF'
import json, sys
pre, seed, out, *lrs = sys.argv[1:]
loss = {lr: json.load(open(f"runs/{pre}A-decision-nocontrast-modernbert-large-lr{lr}-seed{seed}/run_info.json"))["best"]["val_loss"]
        for lr in lrs}
best = min(loss, key=loss.get)
json.dump({"val_loss_by_lr": loss, "chosen_lr": best, "rule": "lowest validation loss, as B-nocontrast"},
          open(out, "w"), indent=2)
print(best)
PYEOF
)
    echo "chosen lr: $lr"
    run=${pre}A-decision-nocontrast-modernbert-large-lr$lr-seed$seed ;;
  *) echo "unknown kind $kind"; exit 2 ;;
esac

echo "== chain $run: $(date)"
$PY -m scripts.prof.chain --kind "$kind" --run "$run"
case $kind in
  D|D-mix)
    echo "== tau-bench fixed request, $run: $(date)"
    $PY -m scripts.prof.fixed_request --kind "$kind" --run "$run" ;;
esac
echo "== done $run: $(date)"

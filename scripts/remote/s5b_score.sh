#!/usr/bin/env bash
# Stage 5b: score data files through the guard with given weights (predictions only;
# reports come from s5b_reports.sh). The guard config is a stage 5 config with the
# model (encoder) or adapter (decision) path replaced; the copy is kept as
# runs/<run_id>/guard.yaml and recorded in every prediction's meta file.
# Existing prediction files are kept (rerun-safe).
# Usage: bash scripts/remote/s5b_score.sh <gpu> <base guard config> <weights path> <run_id> <data file>...
set -e
gpu=$1; base=$2; weights=$3; run=$4; shift 4
mkdir -p "runs/$run"
cfg=runs/$run/guard.yaml
uv run python - "$base" "$weights" "$cfg" <<'EOF'
import sys, yaml
base, weights, out = sys.argv[1:]
config = yaml.safe_load(open(base, encoding="utf-8"))
key = "adapter" if config["backend"]["type"] == "decision" else "model"
config["backend"]["settings"][key] = weights
with open(out, "w", encoding="utf-8") as handle:
    handle.write(f"# {base} with backend.settings.{key} = {weights} (scripts/remote/s5b_score.sh)\n")
    yaml.safe_dump(config, handle, sort_keys=False)
EOF
for data in "$@"; do
  name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
  if [ ! -s "runs/$run/preds/$name.jsonl" ]; then
    echo "== $run $name: $(date)"
    CUDA_VISIBLE_DEVICES=$gpu uv run python -m guard.batch --config "$cfg" --input "$data" --run-id "$run"
  fi
done

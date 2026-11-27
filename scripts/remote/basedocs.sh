#!/usr/bin/env bash
# Generate raw base documents for one config on one GPU. Resumable: run it again
# after an interruption and it continues with the specs that are still missing.
# Usage (inside the lane checkout on the GPU PC):
#   bash scripts/remote/basedocs.sh <config> <gpu> [extra args for dataprep.basedocs.generate]
# Afterwards: uv run python -m dataprep.basedocs.build --config <config>
set -e
config=$1; gpu=$2; shift 2
CUDA_VISIBLE_DEVICES=$gpu uv run python -m dataprep.basedocs.generate --config "$config" "$@"

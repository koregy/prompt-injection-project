#!/usr/bin/env bash
# Stage 7: guard edge cases on real models (scripts/guard_edge_cases.py), each
# condition in two separate processes, then the cross-process comparison.
# Synthetic inputs only. Decisions use each condition's primary max-F1
# threshold (A and D-basic: S-Labs validation; B, D-noreq, D and C: the
# combined validation set; values from their eval.score reports).
# Usage (inside ~/wt-stage7 on the GPU PC): bash scripts/remote/s7_guard_edge.sh <gpu> [names...]
set -u
gpu=$1; shift
out=runs/s7-guard-edge
mkdir -p $out logs
for f in A-modernbert-large-lr2e-5-seed0/model B-modernbert-large-lr5e-5-seed0/model \
         D-basic-qwen3.5-4b-seed0/adapter D-noreq-qwen3.5-4b-seed0/adapter D-qwen3.5-4b-seed0/adapter; do
  mkdir -p runs/$(dirname $f)
  [ -e runs/$f ] || ln -s ~/pi-guard/runs/$f runs/$f
done
ALL="A:A.yaml:0.6878330111503601 B:B.yaml:0.049616288393735886 D-basic:D-basic.yaml:0.10669059394565118 \
D-noreq:D-noreq.yaml:0.4378234991142019 D:D.yaml:0.37754066879814546 C:C.yaml:0.023523052672383228"
rm -f logs/s7-guard-edge.DONE
for triple in $ALL; do
  IFS=: read -r name config thr <<< "$triple"
  if [ $# -gt 0 ] && [[ " $* " != *" $name "* ]]; then continue; fi
  for k in 1 2; do
    suffix=$([ $k = 1 ] && echo "" || echo ".run2")
    echo "== $name process $k $(date)"
    CUDA_VISIBLE_DEVICES=$gpu uv run python scripts/guard_edge_cases.py run --config configs/guard/$config \
      --name $name --threshold $thr --out $out/$name$suffix.json > logs/s7-edge-$name$suffix.log 2>&1 || echo "FAILED $name $k"
  done
  uv run python scripts/guard_edge_cases.py compare $out/$name.json $out/$name.run2.json \
    --out $out/$name.cross-process.json > /dev/null || echo "FAILED compare $name"
done
date > logs/s7-guard-edge.DONE

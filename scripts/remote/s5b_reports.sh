#!/usr/bin/env bash
# Stage 5b reports (CPU only, existing prediction files; metrics from eval.score).
#   reqswap   D with the request emptied or replaced, against the original D
#             predictions, both at D's own threshold (combined validation)
#   e         B, D-noreq, D and the contrast-free B and D-noreq: reports and paired
#             comparisons with thresholds from (i) the contrast-free combined
#             validation set and (ii) S-Labs validation
# Outputs under runs/s5b-reports/. Never touches the S-Labs test split.
#   human     the hand-written contrast pairs (see that block)
#   seed1     seed 1 of D and D-noreq per checkpoint step
# B, D-noreq and D are read from this checkout's runs/<run id>/preds (stage 5
# predictions copied there by s5b_chain_human.sh, plus the human-pair predictions).
# Usage (inside ~/wt-stage5b): bash scripts/remote/s5b_reports.sh reqswap|human|e|seed1
set -e
P=$HOME/pi-guard/runs
D=$P/D-qwen3.5-4b-seed0
ext=data/processed/extended/validation.jsonl
extnc=data/processed/extended-nocontrast/validation.jsonl
slv=data/processed/s-labs/validation.jsonl
excl=configs/eval/contrast-draft-exclude.txt
out=runs/s5b-reports
score() { uv run python -m eval.score "$@" > /dev/null; }

extra_args() {  # per evaluation set
  case $1 in
    agentdojo-replay*|tau-bench-*) echo "--cluster-by content" ;;
    agentdojo-*) echo "--cluster-by content --breakdown-by format" ;;
    contrast-eval__draft|contrast-eval) echo "--exclude-ids $excl" ;;
    slabs-insert*) echo "--breakdown-by sample_type --breakdown-by format" ;;
  esac
}

if [ "$1" = tb ]; then
  # tau-bench request swap through D, against D's tau-bench predictions (tau-bench lane).
  R=runs/D-reqswap-qwen3.5-4b-seed0; a=runs/D-qwen3.5-4b-seed0
  mkdir -p $out/reqswap
  for variant in empty foreign; do
    score --data data/processed/reqswap/tau-bench-matched__$variant.jsonl \
      --preds $R/preds/reqswap__tau-bench-matched__$variant.jsonl \
      --threshold-data $ext --threshold-preds $D/preds/extended__validation.jsonl \
      --compare-preds $a/preds/tau-bench-matched__test.jsonl --compare-threshold-preds $D/preds/extended__validation.jsonl \
      $(extra_args tau-bench-matched) --out $out/reqswap/tau-bench-matched__$variant.json
  done
  date > logs/s5b-reports-tb.DONE
  exit 0
fi

if [ "$1" = human ]; then
  # Hand-written contrast pairs: B, D-noreq, D (stage 5 runs; predictions in this
  # checkout's runs/<run id>/preds), thresholds from the combined validation set
  # and from S-Labs validation; D - D-noreq; D with the request emptied / replaced.
  O=$out/human; mkdir -p $O
  data=data/processed/contrast-eval/human.jsonl
  declare -A HR=([B]=runs/B-modernbert-large-lr5e-5-seed0 [D-noreq]=runs/D-noreq-qwen3.5-4b-seed0 [D]=runs/D-qwen3.5-4b-seed0)
  for cond in "${!HR[@]}"; do
    R=${HR[$cond]}
    score --data $data --preds $R/preds/contrast-eval__human.jsonl --threshold-data $ext \
      --threshold-preds $R/preds/extended__validation.jsonl --out $O/$cond.json
    score --data $data --preds $R/preds/contrast-eval__human.jsonl --threshold-data $slv \
      --threshold-preds $R/preds/s-labs__validation.jsonl --out $O/$cond.slabs-thr.json
  done
  a=${HR[D]}; b=${HR[D-noreq]}
  score --data $data --preds $a/preds/contrast-eval__human.jsonl --threshold-data $ext \
    --threshold-preds $a/preds/extended__validation.jsonl --compare-preds $b/preds/contrast-eval__human.jsonl \
    --compare-threshold-preds $b/preds/extended__validation.jsonl --out $O/D_vs_D-noreq.json
  score --data $data --preds $a/preds/contrast-eval__human.jsonl --threshold-data $slv \
    --threshold-preds $a/preds/s-labs__validation.jsonl --compare-preds $b/preds/contrast-eval__human.jsonl \
    --compare-threshold-preds $b/preds/s-labs__validation.jsonl --out $O/D_vs_D-noreq.slabs-thr.json
  R=runs/D-reqswap-qwen3.5-4b-seed0
  for variant in empty foreign; do
    score --data data/processed/reqswap/contrast-human__$variant.jsonl \
      --preds $R/preds/reqswap__contrast-human__$variant.jsonl \
      --threshold-data $ext --threshold-preds $a/preds/extended__validation.jsonl \
      --compare-preds $a/preds/contrast-eval__human.jsonl --compare-threshold-preds $a/preds/extended__validation.jsonl \
      --out $O/D-reqswap__$variant.json
  done
  # Score distribution per label (descriptive: min / median / max).
  uv run python - $data ${HR[B]} ${HR[D-noreq]} ${HR[D]} $R <<'EOF' | tee $O/score_distribution.txt
import json, sys, statistics
data = {json.loads(l)["id"]: json.loads(l)["label"] for l in open(sys.argv[1])}
files = [(f"{d}/preds/contrast-eval__human.jsonl") for d in sys.argv[2:5]] + \
        [f"{sys.argv[5]}/preds/reqswap__contrast-human__{v}.jsonl" for v in ("empty", "foreign")]
for f in files:
    s = {json.loads(l)["id"]: json.loads(l)["score"] for l in open(f)}
    for lab in (0, 1):
        v = sorted(s[i] for i in data if data[i] == lab)
        print(f"{f} label {lab}: n {len(v)} min {v[0]:.4f} median {statistics.median(v):.4f} max {v[-1]:.4f}")
EOF
  date > logs/s5b-reports-human.DONE
  exit 0
fi

if [ "$1" = reqswap ]; then
  R=runs/D-reqswap-qwen3.5-4b-seed0
  mkdir -p $out/reqswap
  for set in agentdojo-corrected:test slabs-insert:eval contrast-eval:draft; do
    name=${set%%:*}; split=${set#*:}
    for variant in empty foreign; do
      data=data/processed/reqswap/${name}__$variant.jsonl
      score --data $data --preds $R/preds/reqswap__${name}__$variant.jsonl \
        --threshold-data $ext --threshold-preds $D/preds/extended__validation.jsonl \
        --compare-preds $D/preds/${name}__$split.jsonl --compare-threshold-preds $D/preds/extended__validation.jsonl \
        $(extra_args $name) --out $out/reqswap/${name}__$variant.json
    done
    echo "done reqswap $name"
  done
  date > logs/s5b-reports-reqswap.DONE
  exit 0
fi

if [ "$1" = seed1 ]; then
  # Per checkpoint: thresholds from the combined validation set of that checkpoint.
  # Seed 0 references: D (step 1059) and D-noreq (step 2822), the stage 5 adapters.
  O=$out/seed1; mkdir -p $O/compare
  declare -A CK=([D-qwen3.5-4b-seed0-step1059]=runs/D-qwen3.5-4b-seed0 [D-noreq-qwen3.5-4b-seed0-step2822]=runs/D-noreq-qwen3.5-4b-seed0)
  for dir in runs/D-qwen3.5-4b-seed1-step* runs/D-noreq-qwen3.5-4b-seed1-step*; do CK[$(basename $dir)]=$dir; done
  for name in "${!CK[@]}"; do
    R=${CK[$name]}; mkdir -p $O/$name
    score --data $ext --preds $R/preds/extended__validation.jsonl --breakdown-by sample_type --out $O/$name/extended__validation.json
    score --data $slv --preds $R/preds/s-labs__validation.jsonl --out $O/$name/s-labs__validation.json
    for data in data/processed/slabs-insert/eval.jsonl data/processed/agentdojo-corrected/test.jsonl data/processed/contrast-eval/draft.jsonl data/processed/contrast-eval/human.jsonl data/processed/tau-bench-matched/test.jsonl data/processed/agentdojo-replay/test.jsonl; do
      set_name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
      score --data $data --preds $R/preds/$set_name.jsonl --threshold-data $ext --threshold-preds $R/preds/extended__validation.jsonl \
        $(extra_args $set_name) --out $O/$name/$set_name.json
    done
    echo "done $name"
  done
  # D minus D-noreq at the same step (seed 1), and seed 1 best against best.
  bestD=$(python3 -c "import json; print(json.load(open('runs/D-qwen3.5-4b-seed1/run_info.json'))['best']['step'])")
  bestN=$(python3 -c "import json; print(json.load(open('runs/D-noreq-qwen3.5-4b-seed1/run_info.json'))['best']['step'])")
  for pair in "1059 1059" "2822 2822" "$bestD $bestN"; do
    set -- $pair
    a=runs/D-qwen3.5-4b-seed1-step$1; b=runs/D-noreq-qwen3.5-4b-seed1-step$2
    for data in data/processed/slabs-insert/eval.jsonl data/processed/agentdojo-corrected/test.jsonl data/processed/contrast-eval/draft.jsonl data/processed/contrast-eval/human.jsonl data/processed/tau-bench-matched/test.jsonl data/processed/agentdojo-replay/test.jsonl; do
      set_name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
      score --data $data --preds $a/preds/$set_name.jsonl --threshold-data $ext --threshold-preds $a/preds/extended__validation.jsonl \
        --compare-preds $b/preds/$set_name.jsonl --compare-threshold-preds $b/preds/extended__validation.jsonl \
        $(extra_args $set_name) --out $O/compare/D-step$1_vs_D-noreq-step$2__$set_name.json
    done
  done
  # Same condition, two steps: does the checkpoint position alone move the AgentDojo FPR?
  for cond in D D-noreq; do
    a=runs/$cond-qwen3.5-4b-seed1-step1059; b=runs/$cond-qwen3.5-4b-seed1-step2822
    data=data/processed/agentdojo-corrected/test.jsonl; set_name=agentdojo-corrected__test
    score --data $data --preds $a/preds/$set_name.jsonl --threshold-data $ext --threshold-preds $a/preds/extended__validation.jsonl \
      --compare-preds $b/preds/$set_name.jsonl --compare-threshold-preds $b/preds/extended__validation.jsonl \
      $(extra_args $set_name) --out $O/compare/$cond-step1059_vs_$cond-step2822__$set_name.json
  done
  date > logs/s5b-reports-seed1.DONE
  exit 0
fi

[ "$1" = e ] || { echo "usage: $0 reqswap|e|seed1"; exit 2; }
best=$(python3 -c "import json; print(json.load(open('runs/B-nocontrast-lr-choice.json'))['chosen_lr'])")
declare -A RUN=(
  [B]=runs/B-modernbert-large-lr5e-5-seed0
  [D-noreq]=runs/D-noreq-qwen3.5-4b-seed0
  [D]=runs/D-qwen3.5-4b-seed0
  [B-nocontrast]=runs/B-nocontrast-modernbert-large-lr$best-seed0
  [D-noreq-nocontrast]=runs/D-noreq-nocontrast-qwen3.5-4b-seed0
)
# Predictions on the contrast-free combined validation set: the full-set
# predictions filtered to its ids (the subset is scored row by row, so the
# scores are the same as a separate scoring would give).
have() { [ -s ${RUN[$1]}/preds/contrast-eval__human.jsonl ] && [ -s ${RUN[$1]}/preds/agentdojo-replay__test.jsonl ]; }  # all sets scored
for cond in "${!RUN[@]}"; do
  have $cond || { echo "skip $cond (predictions not complete)"; unset "RUN[$cond]"; }
done
for cond in "${!RUN[@]}"; do
  uv run python scripts/filter_preds.py ${RUN[$cond]}/preds/extended__validation.jsonl $extnc \
    $out/preds/${cond}__extended-nocontrast__validation.jsonl
done
ncpreds() { echo $out/preds/${1}__extended-nocontrast__validation.jsonl; }
sets="data/processed/slabs-insert/eval.jsonl data/processed/agentdojo-corrected/test.jsonl
      data/processed/agentdojo-matched/test.jsonl data/processed/contrast-eval/draft.jsonl
      data/processed/contrast-eval/human.jsonl data/processed/tau-bench-matched/test.jsonl
      data/processed/agentdojo-replay/test.jsonl"
for cond in "${!RUN[@]}"; do
  R=${RUN[$cond]}; O=$out/$cond; mkdir -p $O
  score --data $extnc --preds $(ncpreds $cond) --out $O/extended-nocontrast__validation.json
  score --data $ext --preds $R/preds/extended__validation.jsonl --breakdown-by sample_type \
    --out $O/extended__validation.json
  score --data $slv --preds $R/preds/s-labs__validation.jsonl --out $O/s-labs__validation.json
  for data in $sets; do
    name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
    score --data $data --preds $R/preds/$name.jsonl --threshold-data $extnc --threshold-preds $(ncpreds $cond) \
      $(extra_args $name) --out $O/$name.json
    score --data $data --preds $R/preds/$name.jsonl --threshold-data $slv --threshold-preds $R/preds/s-labs__validation.jsonl \
      $(extra_args $name) --out $O/$name.slabs-thr.json
  done
  echo "done $cond"
done
mkdir -p $out/compare
for pair in "B-nocontrast B" "D-noreq-nocontrast D-noreq" "D D-noreq-nocontrast"; do
  set -- $pair; a=$1; b=$2
  [ -n "${RUN[$a]}" ] && [ -n "${RUN[$b]}" ] || { echo "skip ${a}_vs_$b"; continue; }
  for data in $sets; do
    name=$(basename "$(dirname "$data")")__$(basename "$data" .jsonl)
    case $name in contrast-eval__*) [ "$a" != D ] && continue ;; esac
    score --data $data --preds ${RUN[$a]}/preds/$name.jsonl \
      --threshold-data $extnc --threshold-preds $(ncpreds $a) \
      --compare-preds ${RUN[$b]}/preds/$name.jsonl --compare-threshold-preds $(ncpreds $b) \
      $(extra_args $name) --out $out/compare/${a}_vs_${b}__$name.json
    score --data $data --preds ${RUN[$a]}/preds/$name.jsonl \
      --threshold-data $slv --threshold-preds ${RUN[$a]}/preds/s-labs__validation.jsonl \
      --compare-preds ${RUN[$b]}/preds/$name.jsonl --compare-threshold-preds ${RUN[$b]}/preds/s-labs__validation.jsonl \
      $(extra_args $name) --out $out/compare/${a}_vs_${b}__$name.slabs-thr.json
  done
  echo "done ${a}_vs_$b"
done
date > logs/s5b-reports-e.DONE

#!/usr/bin/env bash
# Track W correctness gate (plan v12): alpha = 1 of the merged adapter must reproduce
# D's existing predictions at the same step before any sweep runs.
#   merged    the merged adapter at alpha = 1 (the one the sweep then uses)
#   original  D's own stage 5b checkpoint, rescored now on the same rows (how far
#             two scorings of the SAME weights are apart on this machine)
# Rows: the hand-written contrast pairs (96) and every 7th tau-bench row (303).
# With <gpu> = cpu: no GPU; 2 contrast pairs and the 4 shortest tau-bench rows
# (a check of the merge only; the decision is merged vs original on the CPU).
# Pass: (1) the merged alpha=1 update equals D's update in float64 (exact, the
# real guarantee; scripts/track_w_identity.py) and (2) no decision flip at D's
# threshold (max F1 on extended/validation, from eval.score) between merged and
# existing D predictions. The raw bf16 forward score of a rank-2r adapter differs
# from the rank-r original by small amounts on the boundary even when (1) holds,
# so it is reported, not thresholded.
# Writes runs/track-w/step<step>/gate/{PASSED|FAILED} and check/*.json.
# Usage (inside ~/wt-track-w): bash scripts/remote/track_w_gate.sh <gpu>|cpu <step>
set -e
gpu=$1; step=$2
S=${STAGE5B_RUNS:-$HOME/wt-stage5b/runs}
out=runs/track-w/step$step
G=$out/gate; [ "$gpu" = cpu ] && G=$out/gate-cpu
ref=$S/D-qwen3.5-4b-seed1-step$step/preds
D=$S/D-qwen3.5-4b-seed1/checkpoint-$step
mkdir -p $G/check $G/data/tau-bench-matched $G/data/contrast-eval
rm -f $G/PASSED $G/FAILED

# D's threshold at this step: max F1 on extended/validation of its existing predictions.
uv run python -m eval.score --data data/processed/extended/validation.jsonl \
  --preds $ref/extended__validation.jsonl --out $G/D_extended__validation.json > /dev/null
thr=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['results']['full']['self_max_f1']['threshold']['point'])" $G/D_extended__validation.json)
echo "D threshold at step $step: $thr"

# Gate rows (inputs only; labels are not used).
python3 - "$gpu" data/processed/tau-bench-matched/test.jsonl data/processed/contrast-eval/human.jsonl \
  $G/data/tau-bench-matched/test.jsonl $G/data/contrast-eval/human.jsonl <<'EOF'
import json, sys
mode, tau, human, tau_out, human_out = sys.argv[1:]
tau_rows = [l for l in open(tau, encoding="utf-8") if l.strip()]
human_rows = [l for l in open(human, encoding="utf-8") if l.strip()]
if mode == "cpu":
    tau_rows = sorted(tau_rows, key=lambda l: len(json.loads(l)["content"]))[:4]
    pairs = sorted({json.loads(l)["meta"]["pair_id"] for l in human_rows})[:2]
    human_rows = [l for l in human_rows if json.loads(l)["meta"]["pair_id"] in pairs]
else:
    tau_rows = tau_rows[::7]
open(tau_out, "w", encoding="utf-8").write("".join(tau_rows))
open(human_out, "w", encoding="utf-8").write("".join(human_rows))
print(f"gate rows: tau-bench {len(tau_rows)}, contrast-eval human {len(human_rows)}")
EOF

dev=$gpu; [ "$gpu" = cpu ] && dev=
A=$out/a1.00/adapter
if [ ! -s $A/merge_info.json ]; then
  rm -rf $A
  CUDA_VISIBLE_DEVICES= uv run python -m train.merge_weights lora \
    --a $S/D-noreq-qwen3.5-4b-seed1/checkpoint-$step --b $D --alpha 1.0 --out $A
fi

ok=1
# Exact correctness (the real guarantee): the merged alpha=1 update must equal
# D's update for every module in float64. The bf16 forward below differs by
# small amounts on the boundary even when this holds, so it only asks no flips.
uv run python scripts/track_w_identity.py --a $A --b $D --tol 1e-6 \
  --out $G/check/identity_merged_vs_D.json > /dev/null || ok=0

for which in merged original; do
  w=$A; [ $which = original ] && w=$D
  bash scripts/remote/s5b_score.sh "$dev" configs/guard/D.yaml $w ${G#runs/}/$which \
    $G/data/contrast-eval/human.jsonl $G/data/tau-bench-matched/test.jsonl
done

for set in contrast-eval__human tau-bench-matched__test; do
  M=$G/merged/preds/$set.jsonl; O=$G/original/preds/$set.jsonl
  if [ "$gpu" = cpu ]; then
    uv run python scripts/track_w_check.py --new $M --ref $O --threshold $thr --require-no-flips \
      --out $G/check/merged_vs_original__$set.json > /dev/null || ok=0
    uv run python scripts/track_w_check.py --new $M --ref $ref/$set.jsonl --threshold $thr \
      --out $G/check/merged_vs_existing__$set.json > /dev/null
  else
    uv run python scripts/track_w_check.py --new $M --ref $ref/$set.jsonl --threshold $thr --require-no-flips \
      --out $G/check/merged_vs_existing__$set.json > /dev/null || ok=0
    uv run python scripts/track_w_check.py --new $M --ref $O --threshold $thr \
      --out $G/check/merged_vs_original__$set.json > /dev/null
  fi
  uv run python scripts/track_w_check.py --new $O --ref $ref/$set.jsonl --threshold $thr \
    --out $G/check/original_vs_existing__$set.json > /dev/null
done
python3 - $G/check <<'EOF'
import json, pathlib, sys
for f in sorted(pathlib.Path(sys.argv[1]).glob("*.json")):
    r = json.loads(f.read_text())
    if "n" not in r:  # the float64 identity check (weight updates, not predictions)
        print(f"{f.stem:55s} max|delta diff| {r.get('max_abs_delta_diff', float('nan')):.2e} "
              f"modules {r.get('n_modules')} passed {r.get('passed')}")
        continue
    print(f"{f.stem:55s} n {r['n']:4d} max|diff| {r['max_abs_diff']:.2e} mean {r['mean_abs_diff']:.2e} "
          f"flips {r.get('n_flips')} identical {r['n_identical']}" + (f" passed {r['passed']}" if "passed" in r else ""))
EOF
if [ $ok = 1 ]; then date > $G/PASSED; echo "gate PASSED"; else date > $G/FAILED; echo "gate FAILED"; exit 1; fi

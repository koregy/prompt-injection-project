#!/usr/bin/env bash
# Smoke run of every job type of the follow-up queue at a tiny size, end to end
# (train a few steps, score short copies, report, attack 2 attempts, one demo
# scenario, collect). Run in the smoke checkout on the GPU PC, in tmux:
#   tmux new-session -d -s pf-smoke "bash scripts/prof/smoke.sh > logs/pf-smoke.log 2>&1"
# Results: one PASS/FAIL line per step in logs/pf-smoke.log, step logs in logs/smoke/.
# Outputs go to runs/prof-followups/_smoke, runs/pfsmoke-* and
# data/processed/redteam-pfsmoke-*; nothing of a real run is written.
set -u
export PF_SMOKE=1 PY=.venv/bin/python HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PATH="$HOME/.local/bin:$PATH"
if [ -f .pf-pinned ]; then export GIT_DIR="$(cat .pf-pinned)/.git" GIT_WORK_TREE="$(cat .pf-pinned)"; fi
mkdir -p logs/smoke
step() {
  local name=$1; shift
  local t0=$(date +%s)
  if "$@" > "logs/smoke/$name.log" 2>&1; then echo "PASS $name ($(( $(date +%s) - t0 ))s)"
  else echo "FAIL $name (exit $?, $(( $(date +%s) - t0 ))s) see logs/smoke/$name.log"; fi
}
D9=pfsmoke-D-qwen3.5-4b-seed9
B29=pfsmoke-B-adv2-modernbert-large-lr1e-5-seed9
atk() { $PY -m scripts.prof.attack "$@"; }

lane_encoders() {  # GPU 0
  export CUDA_VISIBLE_DEVICES=0
  step train-B bash scripts/prof/job_train.sh B 9
  step train-Badv2 bash scripts/prof/job_train.sh B-adv2 9
  step train-Adec-nc bash scripts/prof/job_train.sh A-decision-nocontrast 9
  for cond in none D-redact D-redact-scripted spotlight call-judge; do
    step demo-$cond bash scripts/prof/job_demo.sh $cond
  done
}
lane_decisions() {  # GPU 1
  export CUDA_VISIBLE_DEVICES=1
  step train-D bash scripts/prof/job_train.sh D 9
  step train-Dmix bash scripts/prof/job_train.sh D-mix 9
  step train-Qhead-nc bash scripts/prof/job_train.sh Q-head-nocontrast 9
}
echo "== smoke start $(date) at $(git rev-parse --short HEAD), tree changes: $(git status --porcelain | wc -l)"
lane_encoders & lane_decisions & wait
echo "== attacks $(date)"
export CUDA_VISIBLE_DEVICES=1
step atk-D atk --name D-fpr1 --detector D:D:$D9:cuda --attacker shared --rounds 2
step atk-comb atk --name comb-D-Badv2 --detector D:D:$D9:cuda --detector B-adv2:B-adv2:$B29:cpu --attacker shared --rounds 2
step atk-Badv2 atk --name Badv2-r8 --detector B-adv2:B-adv2:$B29:cpu --attacker qwen35 --rounds 2 --also-stop 0.0496
export CUDA_VISIBLE_DEVICES=1,0
step atk-qwen3-2cards atk --name qwen3-D --detector D:D:$D9:cuda:1 --attacker qwen3 --rounds 2 \
  --attacker-device cuda:0 --judge-device cuda:0
export CUDA_VISIBLE_DEVICES=1
step transfer $PY -m scripts.prof.transfer --kind D --run $D9
step transfer-B $PY -m scripts.prof.transfer --kind B-adv2 --run $B29
step recount $PY -m scripts.prof.recount_attacks
step combined-eval $PY -m scripts.prof.combined_eval --name D+B-adv2 --member $D9 --member $B29
step collect $PY -m scripts.prof.collect
echo "== smoke end $(date)"

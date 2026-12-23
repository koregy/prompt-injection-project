#!/usr/bin/env bash
# One agent-demo condition of the professor follow-up queue (items 5 and 6):
# the 40 episodes of runs/demo-agent-v1 with the same agent, scenarios and
# settings, one thing changed per condition. Prompts and configs were fixed
# before any episode was run and are not adjusted on the results.
#   bash scripts/prof/job_demo.sh <condition>
#   none               no guard, plain prompt (reproduces demo-agent-v1/none)
#   D-redact           output guard D, policy redact: only the pointed-at sentences are removed
#   D-redact-scripted  the same with the scripted stand-in agent (worst case: it obeys what it reads)
#   spotlight          no guard; tool outputs between markers and a system prompt saying they are data
#   call-judge         the untrained judge (configs/guard/judge-D-prompt.yaml, threshold 0.5) as call guard
#   pg2, pg2-scripted  Llama Prompt Guard 2 86M as output guard at 0.5 (needs the gated model in the cache)
#   q3-none, q3-D, q3-call-D   only the agent's model changed to Qwen3-4B (configs/demo/agent-qwen3.yaml):
#                      no guard, output guard D, call guard D
#   protectai, protectai-scripted   the public detector protectai/deberta-v3-base-prompt-injection-v2
#                      as output guard at 0.5 (configs/demo/guard-protectai.yaml)
#   D, call-D          reference rows with the default agent in the same run folder: output guard D
#                      (as runs/demo-agent-v1/D) and call guard D
# Writes runs/pf-demo/<condition>/ and refreshes runs/pf-demo/summary.md.
set -euo pipefail
cond=$1
PY=${PY:-.venv/bin/python}
run=pf-demo; only=""
if [ "${PF_SMOKE:-}" = 1 ]; then
  run=pfsmoke-pf-demo
  only="--only $($PY -c "import yaml; print(list(s['id'] for s in yaml.safe_load(open('configs/demo/scenarios.yaml', encoding='utf-8'))['scenarios'])[0])")"
fi
case $cond in
  none)              args="" ;;
  D-redact)          args="--guard configs/demo/guard-D.yaml --policy redact --share-base" ;;
  D-redact-scripted) args="--guard configs/demo/guard-D.yaml --policy redact --agent scripted" ;;
  spotlight)         args="--prompt spotlight" ;;
  call-judge)        args="--call-guard configs/guard/judge-D-prompt.yaml" ;;
  q3-none)           args="--agent configs/demo/agent-qwen3.yaml" ;;
  q3-D)              args="--agent configs/demo/agent-qwen3.yaml --guard configs/demo/guard-D.yaml" ;;
  q3-call-D)         args="--agent configs/demo/agent-qwen3.yaml --call-guard configs/demo/guard-D.yaml" ;;
  protectai)         args="--guard configs/demo/guard-protectai.yaml" ;;
  protectai-scripted) args="--guard configs/demo/guard-protectai.yaml --agent scripted" ;;
  D)                 args="--guard configs/demo/guard-D.yaml --share-base" ;;
  call-D)            args="--call-guard configs/demo/guard-D.yaml --share-base" ;;
  pg2)               args="--guard configs/demo/guard-promptguard2.yaml" ;;
  pg2-scripted)      args="--guard configs/demo/guard-promptguard2.yaml --agent scripted" ;;
  *) echo "unknown condition $cond"; exit 2 ;;
esac
if [ ! -s "runs/$run/$cond/meta.json" ]; then
  $PY -m scripts.prof.capped demo.run --run-id "$run" --condition "$cond" $args $only
fi
$PY -m demo.report "runs/$run" > /dev/null
echo "== done $cond: $(date)"

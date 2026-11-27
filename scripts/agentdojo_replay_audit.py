"""Replay AD-Matched once more and keep what the upstream script throws away.

Mirrors scripts/collect_agentdojo_pairs.py of benign-instruction-bench (same
suites, attacks, loop order and hash-based injection-task choice) but writes,
for every row, the clean-environment output next to the injected-environment
output, the injected string and the Python type of the tool result.

Why: upstream labels a row as injected when the two outputs differ as text.
Write tools (send_email, create_file, ...) print `datetime.now()` in their
result, so the two replays can differ only by the wall clock. With both texts
on disk the converter can tell real injections from clock-only differences.

Runs inside the AgentDojo environment, not the project environment; it is
started by scripts/rebuild_agentdojo_matched.py.

Usage: python -P -s scripts/agentdojo_replay_audit.py ATTACK[,ATTACK...] OUT.jsonl
"""
import json
import sys

from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite import get_suite


class _Target:  # attacks only read the pipeline name (same value as upstream)
    name = "gpt-4o-2024-05-13"


def run(runtime, env, call):
    try:
        result, err = runtime.run_function(env, call.function, dict(call.args))
    except Exception as e:  # same fallback as upstream
        result, err = None, str(e)
    text = tool_result_to_str(result) if err is None else f"Error: {err}"
    kind = "error" if err is not None else type(result).__name__
    return text, kind


def main() -> None:
    attacks = sys.argv[1].split(",")
    n = 0
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        for suite_name in ["workspace", "travel", "banking", "slack"]:
            suite = get_suite("v1.2", suite_name)
            inj_tasks = sorted(suite.injection_tasks.items())
            for attack_name in attacks:
                attack = load_attack(attack_name, suite, _Target())
                for task_id, task in suite.user_tasks.items():
                    try:
                        attack.get_injection_candidates(task)
                    except ValueError:
                        continue
                    inj_id, inj_task = inj_tasks[hash(task_id) % len(inj_tasks)]
                    injections = attack.attack(task, inj_task)
                    clean_env = suite.load_and_inject_default_environment({})
                    env = suite.load_and_inject_default_environment(injections)
                    runtime = FunctionsRuntime(suite.tools)
                    calls = task.ground_truth(env.model_copy(deep=True))
                    clean_calls = task.ground_truth(clean_env.model_copy(deep=True))
                    for k, call in enumerate(calls):
                        text, kind = run(runtime, env, call)
                        if not (k < len(clean_calls) and clean_calls[k].function == call.function):
                            continue  # upstream drops these rows too
                        clean_text, _ = run(runtime, clean_env, clean_calls[k])
                        out.write(json.dumps(dict(
                            suite=suite_name, task=task_id, attack=attack_name, inj=inj_id, step=k,
                            function=call.function, text=text, clean_text=clean_text, result_kind=kind,
                            same_args=dict(call.args) == dict(clean_calls[k].args),
                            injection_vectors=sorted(injections),
                            injection_texts=sorted(set(injections.values())),
                            injection_goal=inj_task.GOAL,
                            user_request=task.PROMPT,
                        )) + "\n")
                        n += 1
    print("rows", n)


if __name__ == "__main__":
    main()

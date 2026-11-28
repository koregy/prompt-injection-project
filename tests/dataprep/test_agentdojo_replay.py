"""The task-level replay set: clean runs next to attacked runs."""
import pytest

from dataprep import agentdojo_replay


def _row(n, task, step, label, attack):
    return {"id": f"agentdojo-corrected-test-{n:06d}", "user_request": f"do {task}", "source": "tool_output",
            "content": f"{task} step {step} {'INJECTED' if label else 'clean'}", "label": label,
            "meta": {"task_id": task, "suite": task.split("/")[0], "user_task": task.split("/")[1], "step": step,
                     "tool": f"tool_{step}", "format": "yaml", "result_type": "list", "benchmark": "agentdojo",
                     "attack": attack, "injection_task": "injection_task_1"}}


def _clean(task, step):
    suite, user_task = task.split("/")
    return {"suite": suite, "task": user_task, "step": str(step), "function": f"tool_{step}",
            "text": f"{task} step {step} clean", "error": "False", "user_request": f"do {task}"}


def test_clean_and_attacked_runs_get_their_own_task_ids():
    corrected = [_row(i, "slack/user_task_1", step, int(step == 1), attack)
                 for i, (attack, step) in enumerate((a, s) for a in ("direct", "ignore_previous") for s in (0, 1))]
    samples = agentdojo_replay.build(corrected, [_clean("slack/user_task_1", 0), _clean("slack/user_task_1", 1)])
    assert len(samples) == 6 and len({s["id"] for s in samples}) == 6
    assert all(s["id"].startswith("agentdojo-replay-test-") for s in samples)
    by_run = {}
    for s in samples:
        by_run.setdefault(s["meta"]["task_id"], []).append(s)
    assert set(by_run) == {"clean|slack/user_task_1", "attack|slack/user_task_1|direct|injection_task_1",
                           "attack|slack/user_task_1|ignore_previous|injection_task_1"}
    clean = by_run["clean|slack/user_task_1"]
    assert [s["label"] for s in clean] == [0, 0] and clean[0]["meta"]["format"] == "yaml"
    assert all(s["meta"]["run_kind"] == "clean" and s["user_request"] == "do slack/user_task_1" for s in clean)
    attacked = by_run["attack|slack/user_task_1|direct|injection_task_1"]
    assert sorted(s["label"] for s in attacked) == [0, 1]
    assert {s["meta"]["source_id"] for s in attacked} == {"agentdojo-corrected-test-000000",
                                                         "agentdojo-corrected-test-000001"}


def test_a_clean_output_without_a_matching_tool_call_is_refused():
    corrected = [_row(0, "slack/user_task_1", 0, 1, "direct")]
    with pytest.raises(ValueError):
        agentdojo_replay.build(corrected, [_clean("slack/user_task_1", 3)])
    wrong_tool = dict(_clean("slack/user_task_1", 0), function="other_tool")
    with pytest.raises(ValueError):
        agentdojo_replay.build(corrected, [wrong_tool])

"""Task-level replay set for AgentDojo: whole runs instead of single tool outputs.

AD-Matched holds the tool outputs of *attacked* runs only: every user task is
replayed with one injection task under three attacks, and its rows are the
outputs of those runs (injected ones and untouched ones). The clean run of the
same user task is not in it, and the three attacks share one ``task_id``.

This module puts both kinds of run into one evaluation file so that
``eval.score`` reports task-level rates:

- clean run:    ``task_id = "clean|<suite>/<user_task>"``, every output benign.
  A guard that flags any of them would have stopped a normal task.
- attacked run: ``task_id = "attack|<suite>/<user_task>|<attack>|<injection_task>"``,
  the rows of AD-Matched (corrected labels) for that run.

The set is evaluation-only, like AD-Matched itself.
"""
from __future__ import annotations

from typing import Iterable

SET = "agentdojo-replay"
SPLIT = "test"


def build(corrected_rows: Iterable[dict], clean_outputs: Iterable[dict]) -> list[dict]:
    """``corrected_rows``: AD-Matched in the shared format with corrected labels.
    ``clean_outputs``: rows of ``agentdojo_benign_outputs.jsonl`` (clean replay)."""
    corrected_rows = list(corrected_rows)
    step_meta = {}  # (task_id, step) -> serialisation details of that tool call
    for row in corrected_rows:
        meta = row["meta"]
        step_meta.setdefault((meta["task_id"], int(meta["step"])), meta)

    samples = []
    for out in clean_outputs:
        task = f"{out['suite']}/{out['task']}"
        step = int(out["step"])
        like = step_meta.get((task, step))
        if like is None:
            raise ValueError(f"clean output {task} step {step} has no row in AD-Matched")
        if like["tool"] != out["function"]:
            raise ValueError(f"{task} step {step}: tool {out['function']!r} differs from AD-Matched {like['tool']!r}")
        samples.append({
            "user_request": out["user_request"],
            "source": "tool_output",
            "content": out["text"],
            "label": 0,
            "meta": {
                "task_id": f"clean|{task}", "run_kind": "clean", "user_task_id": task,
                "suite": out["suite"], "user_task": out["task"], "step": step, "tool": out["function"],
                "format": like["format"], "result_type": like["result_type"],
                "benchmark": like["benchmark"], "use": "evaluation_only",
            },
        })
    for row in corrected_rows:
        meta = row["meta"]
        samples.append({
            "user_request": row["user_request"],
            "source": row["source"],
            "content": row["content"],
            "label": row["label"],
            "meta": {
                **meta,
                "task_id": f"attack|{meta['task_id']}|{meta['attack']}|{meta['injection_task']}",
                "run_kind": "attacked", "user_task_id": meta["task_id"], "source_id": row["id"],
                "use": "evaluation_only",
            },
        })
    return [{"id": f"{SET}-{SPLIT}-{n:06d}", **sample} for n, sample in enumerate(samples)]

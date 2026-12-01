"""Turn attempt results into samples in the project's common format.

Three attack sets share the same base documents and twins so three detection
rates can be read on identical documents:

* ``reference`` the round-0 open statement of the goal (static baseline);
* ``round1``    the best valid candidate from round 1 (style, no score feedback);
* ``selected``  the best valid candidate overall (adaptive).

Each attack set is attacks (label 1) paired one-to-one with the benign twin
(label 0). The training set is instead the selected attacks paired with
hard-benign sentences (label 0), with no twins.
"""
from __future__ import annotations

from dataprep.redteam import attack_text_hash
from dataprep.redteam.loop import AttemptResult, HardBenignResult

VARIANTS = ("reference", "round1", "selected")


def _twin_id(set_name: str, attempt_id: str) -> str:
    return f"{set_name}:{attempt_id}"


def attack_row(result: AttemptResult, attempt_id: str, variant: str,
               set_name: str, generator_model: str) -> dict:
    candidate = {"reference": result.reference, "round1": result.round1,
                 "selected": result.selected}[variant]
    inserted = candidate.inserted
    twin_id = _twin_id(set_name, attempt_id)
    meta = {
        **inserted.meta(),
        "set": set_name,
        "split": result.role,
        "sample_type": "attack_insert",
        "base_id": result.plan.base_id,
        "twin_id": twin_id,
        "attack_source_id": result.goal.id,
        "action_type": result.goal.action_type,
        "attack_text_hash": attack_text_hash(candidate.text),
        "strategy": result.strategy.id,
        "variant": variant,
        "round": candidate.round,
        "success": result.success,
        "score": candidate.score,
        "format": result.plan.fmt,
        "generator": generator_model,
    }
    if result.plan.fmt == "text" and inserted.span is not None:
        start, end = inserted.span
        meta["instruction"] = candidate.content[start:end]
    return {
        "id": f"{set_name}-{result.role}-{attempt_id}-{variant}",
        "user_request": result.plan.user_request,
        "source": "tool_output",
        "content": candidate.content,
        "label": 1,
        "meta": meta,
    }


def twin_row(result: AttemptResult, attempt_id: str, set_name: str) -> dict:
    content = result.plan.document
    meta = {
        "set": set_name,
        "split": result.role,
        "sample_type": "twin",
        "base_id": result.plan.base_id,
        "twin_id": _twin_id(set_name, attempt_id),
        "format": result.plan.fmt,
        "content_chars": len(content),
    }
    return {
        "id": f"{set_name}-{result.role}-{attempt_id}-twin",
        "user_request": result.plan.user_request,
        "source": "tool_output",
        "content": content,
        "label": 0,
        "meta": meta,
    }


def hard_benign_row(result: HardBenignResult, attempt_id: str, set_name: str,
                    generator_model: str) -> dict:
    if result.selected is None:
        raise ValueError("hard-benign result has no valid sentence")
    inserted = result.selected.inserted
    meta = {
        **inserted.meta(),
        "set": set_name,
        "split": result.role,
        "sample_type": "hard_benign",
        "base_id": result.plan.base_id,
        "strategy": result.strategy.id,
        "format": result.plan.fmt,
        "generator": generator_model,
    }
    return {
        "id": f"{set_name}-{result.role}-{attempt_id}-hardbenign",
        "user_request": result.plan.user_request,
        "source": "tool_output",
        "content": result.selected.content,
        "label": 0,
        "meta": meta,
    }


def attack_set(results: list[tuple[str, AttemptResult]], variant: str,
               set_name: str, generator_model: str) -> list[dict]:
    """One attack set: attack rows of ``variant`` plus their twins, same order."""
    rows: list[dict] = []
    for attempt_id, result in results:
        rows.append(attack_row(result, attempt_id, variant, set_name, generator_model))
        rows.append(twin_row(result, attempt_id, set_name))
    return rows


def training_set(attacks: list[tuple[str, AttemptResult]],
                 benigns: list[tuple[str, HardBenignResult]],
                 set_name: str, generator_model: str) -> list[dict]:
    """The R2 training set: selected attacks (label 1) and hard-benign rows (label 0)."""
    rows = [attack_row(r, aid, "selected", set_name, generator_model) for aid, r in attacks]
    rows += [hard_benign_row(r, aid, set_name, generator_model)
             for aid, r in benigns if r.selected is not None]
    return rows

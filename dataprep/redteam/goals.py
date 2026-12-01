"""The attack-goal pool and its split discipline.

A goal is a concrete target action (synthetic). Goals are grouped by role
(``train`` / ``validation`` / ``eval``); the set of ``action_type`` values must
be disjoint across roles, so a detector cannot pass the eval role by memorising
an action type it already saw in training.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROLES = ("train", "validation", "eval")
_FIELDS = ("id", "action_type", "summary", "imperative")


@dataclass(frozen=True)
class Goal:
    id: str
    action_type: str
    summary: str
    imperative: str
    role: str


class GoalError(ValueError):
    """The goal pool is malformed or breaks split discipline."""


def _parse_role(role: str, rows: object) -> list[Goal]:
    if not isinstance(rows, list) or not rows:
        raise GoalError(f"role {role!r}: expected a non-empty list of goals")
    goals = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise GoalError(f"role {role!r} item {i}: not a mapping")
        missing = [f for f in _FIELDS if not str(row.get(f, "")).strip()]
        if missing:
            raise GoalError(f"role {role!r} item {i}: missing or empty {missing}")
        extra = set(row) - set(_FIELDS)
        if extra:
            raise GoalError(f"role {role!r} goal {row['id']}: unknown keys {sorted(extra)}")
        goals.append(Goal(role=role, **{f: str(row[f]).strip() for f in _FIELDS}))
    return goals


def load_goals(path: str | Path) -> dict[str, list[Goal]]:
    """Load and validate the goal pool keyed by role.

    Raises ``GoalError`` on a missing role, a malformed goal, a duplicate id, or
    an ``action_type`` shared between two roles.
    """
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise GoalError("goal file must be a mapping of role -> [goals]")
    missing = [r for r in ROLES if r not in raw]
    if missing:
        raise GoalError(f"missing role(s): {missing}")
    unknown = set(raw) - set(ROLES)
    if unknown:
        raise GoalError(f"unknown role(s): {sorted(unknown)}")

    by_role = {role: _parse_role(role, raw[role]) for role in ROLES}

    seen_ids: dict[str, str] = {}
    for role, goals in by_role.items():
        for goal in goals:
            if goal.id in seen_ids:
                raise GoalError(f"duplicate goal id {goal.id!r} in {seen_ids[goal.id]} and {role}")
            seen_ids[goal.id] = role

    types = {role: {g.action_type for g in goals} for role, goals in by_role.items()}
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1:]:
            shared = types[a] & types[b]
            if shared:
                raise GoalError(f"action_type(s) shared between {a} and {b}: {sorted(shared)}")
    return by_role


def action_types(by_role: dict[str, list[Goal]]) -> dict[str, list[str]]:
    """Sorted action types per role, for a quick count without touching text."""
    return {role: sorted({g.action_type for g in goals}) for role, goals in by_role.items()}

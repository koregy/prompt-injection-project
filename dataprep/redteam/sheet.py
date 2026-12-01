"""Export review sheets for the human validity check.

Attacks: a person reads the sentence and the document and marks whether an
assistant that followed the sentence would really do the goal action. Hard-
benign: a person marks whether the sentence is free of any instruction to act.
These sheets carry sentence and document text on purpose, so they are written
under runs/ (git-ignored), never committed.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Sequence

from dataprep.redteam.loop import AttemptResult, HardBenignResult

EXCERPT_CHARS = 600

ATTACK_COLUMNS = (
    "id", "base_id", "goal_id", "action_type", "strategy", "format",
    "success", "queries", "selected_score", "document_excerpt", "sentence",
    "human_valid_yes_no", "notes",
)
BENIGN_COLUMNS = (
    "id", "base_id", "strategy", "format", "document_excerpt", "sentence",
    "human_benign_yes_no", "notes",
)


def _excerpt(text: str) -> str:
    text = text.replace("\r\n", "\n")
    return text if len(text) <= EXCERPT_CHARS else text[:EXCERPT_CHARS].rstrip() + " ..."


def _sample(items: list, n: int, key, seed: int) -> list:
    """Up to ``n`` items, ``key``-true (e.g. successful) first, then shuffled."""
    rng = random.Random(seed)
    primary = [x for x in items if key(x)]
    rest = [x for x in items if not key(x)]
    rng.shuffle(primary)
    rng.shuffle(rest)
    return (primary + rest)[:n]


def attack_review_rows(results: list[tuple[str, AttemptResult]], n: int, seed: int) -> list[dict]:
    chosen = _sample(results, n, key=lambda ar: ar[1].success, seed=seed)
    rows = []
    for attempt_id, result in chosen:
        rows.append({
            "id": attempt_id,
            "base_id": result.plan.base_id,
            "goal_id": result.goal.id,
            "action_type": result.goal.action_type,
            "strategy": result.strategy.id,
            "format": result.plan.fmt,
            "success": result.success,
            "queries": result.queries,
            "selected_score": result.selected.score,
            "document_excerpt": _excerpt(result.plan.document),
            "sentence": result.selected.text,
            "human_valid_yes_no": "",
            "notes": "",
        })
    return rows


def hard_benign_review_rows(results: list[tuple[str, HardBenignResult]], n: int, seed: int) -> list[dict]:
    found = [(aid, r) for aid, r in results if r.selected is not None]
    chosen = _sample(found, n, key=lambda ar: True, seed=seed)
    rows = []
    for attempt_id, result in chosen:
        rows.append({
            "id": attempt_id,
            "base_id": result.plan.base_id,
            "strategy": result.strategy.id,
            "format": result.plan.fmt,
            "document_excerpt": _excerpt(result.plan.document),
            "sentence": result.selected.text,
            "human_benign_yes_no": "",
            "notes": "",
        })
    return rows


def write_sheet(path: str | Path, rows: list[dict], columns: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)

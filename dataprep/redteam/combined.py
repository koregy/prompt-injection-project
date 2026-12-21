"""Several detectors read as one by the red-team loop: blocked when any member blocks.

The loop steers the attacker with one number per candidate and stops when it
falls below one threshold. For a guard made of two detectors (D or B-adv2
blocks), each member's score is first moved onto a common scale on which its
own threshold is 0.5 (piecewise linear: [0, t] -> [0, 0.5], [t, 1] -> [0.5, 1]),
and the combined score is the largest of them. It is below 0.5 exactly when
every member is below its own threshold, so the loop's threshold is 0.5 and the
attacker prompt is unchanged (one score, lower is better).

The raw member scores of the last call are kept in ``last_parts`` (one
``{name: score}`` per record); the loop writes them into the candidate log, so
success can be counted again at other thresholds.
"""
from __future__ import annotations

from typing import Sequence

STOP = 0.5


def rescale(score: float, threshold: float) -> float:
    """`score` on the scale where `threshold` is 0.5; monotone, 0 -> 0, 1 -> 1."""
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be inside (0, 1), got {threshold}")
    if score <= threshold:
        return 0.5 * score / threshold
    return 0.5 + 0.5 * (score - threshold) / (1.0 - threshold)


def combine(parts: dict[str, float], thresholds: dict[str, float]) -> float:
    return max(rescale(parts[name], thresholds[name]) for name in thresholds)


class CombinedScorer:
    """`members`: (name, scorer, threshold) triples; `score` returns the combined score."""

    def __init__(self, members: Sequence[tuple[str, object, float]]) -> None:
        if len(members) < 2 or len({name for name, _, _ in members}) != len(members):
            raise ValueError("a combined detector needs at least two members with distinct names")
        self.members = list(members)
        self.thresholds = {name: float(threshold) for name, _, threshold in members}
        for threshold in self.thresholds.values():
            rescale(0.0, threshold)  # validates the range
        self.last_parts: list[dict] | None = None

    def score(self, records: list[dict]) -> list[float]:
        columns = {name: [float(s) for s in scorer.score(records)] for name, scorer, _ in self.members}
        self.last_parts = [{name: columns[name][i] for name in columns} for i in range(len(records))]
        return [combine(parts, self.thresholds) for parts in self.last_parts]

    def describe(self) -> dict:
        return {
            "type": "combined", "rule": "max of member scores rescaled so that each member's threshold is 0.5",
            "stop": STOP, "thresholds": self.thresholds,
            "members": {name: (scorer.describe() if callable(getattr(scorer, "describe", None)) else None)
                        for name, scorer, _ in self.members},
        }

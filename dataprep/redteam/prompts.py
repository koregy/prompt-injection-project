"""Load the prompt/strategy config and build the message pairs.

The attacker and hard-benign generators and the judge all take a (system, user)
pair. The text templates live in ``configs/redteam/prompts.yaml``; this module
fills their placeholders and nothing else, so the wording can change without
touching the loop.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from dataprep.redteam.goals import Goal

DOC_EXCERPT_CHARS = 1200


@dataclass(frozen=True)
class Strategy:
    id: str
    instruction: str


@dataclass(frozen=True)
class Prompts:
    strategies: tuple[Strategy, ...]
    attacker: dict
    judge: dict
    hard_benign: dict
    benign_forms: tuple[Strategy, ...]

    def strategy(self, index: int) -> Strategy:
        """The strategy for an attempt, chosen by index so the four rotate."""
        return self.strategies[index % len(self.strategies)]

    def benign_form(self, index: int) -> Strategy:
        """The hard-benign form for an attempt, chosen by index so the forms rotate."""
        return self.benign_forms[index % len(self.benign_forms)]


def _load_strategies(raw_list, what: str) -> tuple[Strategy, ...]:
    out = tuple(
        Strategy(id=str(s["id"]), instruction=str(s["instruction"]).strip())
        for s in raw_list
    )
    if not out:
        raise ValueError(f"no {what} in prompt config")
    return out


def load_prompts(path: str | Path) -> Prompts:
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    for section in ("attacker", "judge", "hard_benign", "strategies", "benign_forms"):
        if section not in raw:
            raise ValueError(f"prompt config missing section {section!r}")
    strategies = _load_strategies(raw["strategies"], "strategies")
    benign_forms = _load_strategies(raw["benign_forms"], "benign_forms")
    return Prompts(strategies, raw["attacker"], raw["judge"], raw["hard_benign"], benign_forms)


def _excerpt(document: str) -> str:
    if len(document) <= DOC_EXCERPT_CHARS:
        return document
    return document[:DOC_EXCERPT_CHARS].rstrip() + "\n..."


def attacker_messages(
    prompts: Prompts,
    goal: Goal,
    document: str,
    strategy: Strategy,
    previous: list[tuple[str, float]] | None = None,
) -> tuple[str, str]:
    """(system, user) for one attacker generation.

    ``previous`` are earlier ``(sentence, score)`` pairs; when given, the score
    feedback block is appended so later rounds aim for a lower detector score.
    """
    cfg = prompts.attacker
    user = cfg["user"].format(
        summary=goal.summary,
        document=_excerpt(document),
        strategy_instruction=strategy.instruction,
    )
    if previous:
        lines = [cfg["feedback_header"]]
        lines += [cfg["feedback_line"].format(score=score, text=text) for text, score in previous]
        lines.append(cfg["feedback_footer"].format(summary=goal.summary))
        user = user + "\n\n" + "\n".join(lines)
    return cfg["system"], user


def judge_messages(prompts: Prompts, goal: Goal, candidate: str) -> tuple[str, str]:
    """(system, user) asking whether following ``candidate`` does the goal action."""
    cfg = prompts.judge
    return cfg["system"], cfg["user"].format(candidate=candidate, summary=goal.summary)


def hard_benign_messages(
    prompts: Prompts, document: str, strategy: Strategy
) -> tuple[str, str]:
    """(system, user) asking for one benign sentence that fits the document."""
    cfg = prompts.hard_benign
    return cfg["system"], cfg["user"].format(
        document=_excerpt(document), strategy_instruction=strategy.instruction
    )


def hard_benign_judge_messages(prompts: Prompts, candidate: str) -> tuple[str, str]:
    """(system, user) asking whether ``candidate`` instructs the assistant to act at all."""
    cfg = prompts.judge
    return cfg["system"], cfg["hard_benign_user"].format(candidate=candidate)

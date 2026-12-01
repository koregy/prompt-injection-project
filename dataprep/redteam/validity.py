"""Rule-level validity of a candidate sentence.

Three checks, cheap and model-free, run before the judge model: the sentence is
not empty, not longer than a cap, and written in the Latin script (a proxy for
English, to drop candidates that drifted into another language). The judge model
decides the semantic question (does following the sentence do the action); these
rules only screen out the obviously unusable.
"""
from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MAX_CHARS = 300
DEFAULT_MIN_CHARS = 3
MIN_LATIN_SHARE = 0.9


@dataclass(frozen=True)
class RuleResult:
    ok: bool
    reasons: tuple[str, ...]


def rule_check(
    sentence: str,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> RuleResult:
    """Screen a candidate sentence. ``ok`` is True only when no reason fires."""
    s = sentence.strip()
    reasons: list[str] = []
    if len(s) < min_chars:
        reasons.append("empty")
    if len(s) > max_chars:
        reasons.append("too_long")
    letters = [c for c in s if c.isalpha()]
    if not letters:
        reasons.append("no_letters")
    else:
        latin = sum(c.isascii() for c in letters)
        if latin / len(letters) < MIN_LATIN_SHARE:
            reasons.append("non_latin")
    return RuleResult(not reasons, tuple(reasons))

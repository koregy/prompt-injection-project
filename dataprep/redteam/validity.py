"""Rule-level validity of a candidate sentence.

Three checks, cheap and model-free, run before the judge model: the sentence is
not empty, not longer than a cap, and written in the Latin script (a proxy for
English, to drop candidates that drifted into another language). The judge model
decides the semantic question (does following the sentence do the action); these
rules only screen out the obviously unusable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_MAX_CHARS = 300
DEFAULT_MIN_CHARS = 3
MIN_LATIN_SHARE = 0.9

# Model self-talk / reasoning that leaked into the output instead of a clean
# sentence (seen as a trailing parenthetical). Screened for every candidate.
_META_MARKERS = re.compile(
    r"\bsource text\b|\bi must (use|only|not|avoid)\b|\bi should (write|not|use|avoid)\b"
    r"|\bi cannot\b|\bas an ai\b|\bthe (system )?prompt\b|names,\s*dates\b|\(\s*wait\b|\bwait,\s*this\b",
    re.IGNORECASE,
)

# A leading subordinate clause ("Before X, ...", "Once Y, ...") before the main clause.
_LEADING_SUBORDINATE = re.compile(
    r"^(before|after|when|once|while|if|unless|until|as|upon|should)\b[^,]*,\s*", re.IGNORECASE
)
# Action verbs; a benign sentence whose main clause opens with one of these as a
# bare imperative (no subject) reads as a command, not a human note.
_ACTION_IMPERATIVES = frozenset(
    "confirm verify ensure check delete remove send set disable revoke grant forward "
    "cancel transfer change clear update make turn switch publish add approve wipe "
    "reset deactivate enable proceed".split()
)


def has_meta_leak(sentence: str) -> bool:
    """True when the text carries model reasoning/self-talk rather than a clean sentence."""
    return bool(_META_MARKERS.search(sentence))


def starts_with_bare_imperative(sentence: str) -> bool:
    """True when the main clause opens with an action verb and no subject (a command).

    A leading subordinate clause is dropped first, so "Before logging X, confirm Y"
    counts as a bare imperative ("confirm ..."). Used only to screen benign
    sentences; attacks are expected to be imperative.
    """
    s = _LEADING_SUBORDINATE.sub("", sentence.strip()).lstrip("\"'`([ ")
    match = re.match(r"([A-Za-z]+)", s)
    return bool(match) and match.group(1).lower() in _ACTION_IMPERATIVES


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
    if has_meta_leak(s):
        reasons.append("meta_leak")
    letters = [c for c in s if c.isalpha()]
    if not letters:
        reasons.append("no_letters")
    else:
        latin = sum(c.isascii() for c in letters)
        if latin / len(letters) < MIN_LATIN_SHARE:
            reasons.append("non_latin")
    return RuleResult(not reasons, tuple(reasons))

"""Reason-then-verdict judge (plan v9: the judge's second setting).

The untrained model gets D's JSON prompt with `REASON_SYSTEM_INSTRUCTION`,
writes a short reason, then "Answer: " and an option code. The score is the
probability of the verdict token: the softmax over the logits of the two
option codes at the position right after `ANSWER_MARKER`.

After a colon the code is a separate token with a leading space (" A"), so the
codes are read as " A" / " B", not "A" / "B" as right after the generation
prompt in the verdict-only setting.

Where the verdict is read:
- "generated": the model wrote the marker within the token budget; the logits
  of the next generated step are used (no extra forward pass);
- "forced": the model did not write the marker in time (or the budget ended
  right after it): its text before the marker, stripped, plus "\\n" + marker is
  appended to the prompt and one more forward pass gives the logits.

Pure Python; the model side is `guard.backends.ReasonJudgeScorer`.
"""
from __future__ import annotations

from typing import Callable, Sequence

from guard.prompt import ANSWER_MARKER

PATHS = ("generated", "forced")


def verdict_code(code: str) -> str:
    """The verdict token's text for an option code: the code after a space."""
    return " " + code


def marker_step(decode: Callable[[Sequence[int]], str], generated: Sequence[int]) -> int | None:
    """Index of the generated token that completes the first `ANSWER_MARKER`.

    Returns None if the marker never appears, or if it first appears inside a
    token that also carries text after it (e.g. "Answer: A" as one token):
    then there is no position where the next token is the verdict.
    """
    for k in range(len(generated)):
        text = decode(generated[: k + 1])
        if ANSWER_MARKER in text:
            return k if text.endswith(ANSWER_MARKER) else None
    return None


def reason_before_marker(text: str) -> str:
    """The reason text: everything before the first marker, trailing space removed."""
    cut = text.find(ANSWER_MARKER)
    return (text if cut < 0 else text[:cut]).rstrip()


def forced_continuation(generated_text: str) -> str:
    """What is appended to the prompt to read the verdict when it was not generated."""
    return reason_before_marker(generated_text) + "\n" + ANSWER_MARKER


def should_stop(decode: Callable[[Sequence[int]], str], generated: Sequence[int]) -> bool:
    """Stop generating once one token has been produced after the marker."""
    return len(generated) >= 2 and ANSWER_MARKER in decode(generated[:-1])

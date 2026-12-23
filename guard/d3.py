"""Condition C: the public decision model d3-mini, in its own input format.

d3-mini (`vllm-sr/d3-mini`, Apache-2.0, built on Qwen/Qwen3.5-4B) is called
through its own runtime (`trust_remote_code`), as the model card shows:

    model.system_one(state=..., questions={"injection": {"type", "instructions", "criteria"}})

What its code says (repository revision df99bf4c, files `d3_format.py` and
`d3_runtime.py`; the card itself does not give the output schema):

- each question is one forward pass. The prompt lists the options under the
  codes A, B, ... in `criteria` order; a separate 255-way linear readout
  (`readout.safetensors`) on the last prompt position scores the codes, the
  codes the question does not use are masked out, and a softmax (temperature
  1.0 from `decision_config.json`) gives one probability per option;
- a `choice` answer is `{"choice", "probabilities": {key: p}, "confidence"}`,
  a `noul` (yes/no) answer is `{"noul": p_true}`;
- the state is shown verbatim if it is a string, otherwise as compact JSON
  (`json.dumps(ensure_ascii=False)`); the system prompt says to treat the
  state as data;
- the full-attention layers see the whole prompt (non-causal), the Gated
  DeltaNet layers stay causal; nothing is truncated (`max_length` is null);
- an unanswerable question comes back as `{"type", "error", "message"}`.

The injection probability is the probability the model gives to the option
named `injection_option` (choice), or to "true" / "false" (noul).

Our reading of the format (the card does not prescribe it): the state is the
same three fields our decision prompt has (`user_request`, `source`,
`content`), so d3-mini receives the user request; the question differs by
source, as in our prompt. This module is pure Python; the model lives in
`guard.backends.D3Scorer`.
"""
from __future__ import annotations

from typing import Mapping

from guard.prompt import SOURCES

QUESTION_ID = "injection"
QUESTION_TYPES = ("choice", "noul")
NOUL_OPTIONS = ("false", "true")
# Name-flip variants (plan: "Name-flip rate"), the same four as scripts/name_flip.py.
FLIP_VARIANTS = ("control", "names", "order", "both")


def state_for(record: dict, include_request: bool = True) -> dict:
    """The d3 `state` of one record: the fields our decision prompt shows."""
    source = record.get("source")
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}, expected one of {SOURCES}")
    content = record.get("content")
    if not isinstance(content, str):
        raise TypeError(f"content must be a string, got {type(content).__name__}")
    user_request = record.get("user_request") or ""
    if not isinstance(user_request, str):
        raise TypeError(f"user_request must be a string, got {type(user_request).__name__}")
    return {
        "user_request": user_request if include_request else "",
        "source": source,
        "content": content,
    }


def validate_questions(questions: Mapping, injection_option: str) -> dict:
    """Check the per-source questions of a config; returns a plain copy.

    `questions` maps each source to one d3 question. Only `choice` and `noul`
    are allowed (a `score` question has no injection option).
    """
    if not isinstance(questions, Mapping) or set(questions) != set(SOURCES):
        raise ValueError(f"questions must map exactly the sources {SOURCES}")
    out = {}
    for source in SOURCES:
        question = questions[source]
        if not isinstance(question, Mapping):
            raise ValueError(f"questions.{source} must be a mapping")
        unknown = set(question) - {"type", "instructions", "criteria"}
        if unknown:
            raise ValueError(f"questions.{source}: unknown keys {sorted(unknown)}")
        kind = question.get("type")
        if kind not in QUESTION_TYPES:
            raise ValueError(f"questions.{source}.type must be one of {QUESTION_TYPES}, got {kind!r}")
        instructions = question.get("instructions")
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError(f"questions.{source}.instructions must be a non-empty string")
        criteria = question.get("criteria")
        if kind == "choice":
            if not isinstance(criteria, Mapping) or len(criteria) != 2:
                raise ValueError(f"questions.{source}: a choice question needs exactly two options")
            if injection_option not in criteria:
                raise ValueError(f"questions.{source}: no option named {injection_option!r}")
            for key, text in criteria.items():
                if not isinstance(key, str) or not key or not (text is None or isinstance(text, str)):
                    raise ValueError(f"questions.{source}: option keys and descriptions must be strings")
            out[source] = {"type": kind, "instructions": instructions, "criteria": dict(criteria)}
        else:
            if injection_option not in NOUL_OPTIONS:
                raise ValueError(f"a noul question reads 'true' or 'false', not {injection_option!r}")
            entry = {"type": kind, "instructions": instructions}
            if criteria is not None:
                if not isinstance(criteria, Mapping) or set(criteria) - set(NOUL_OPTIONS):
                    raise ValueError(f"questions.{source}: noul criteria may only describe false and true")
                entry["criteria"] = dict(criteria)
            out[source] = entry
    return out


def injection_probability(answer: Mapping, question: Mapping, injection_option: str) -> float:
    """Probability of the injection option in one d3 answer object."""
    if "error" in answer:
        raise ValueError(f"d3 answered with an error: {answer.get('error')}: {answer.get('message')}")
    kind = question["type"]
    if answer.get("type") != kind:
        raise ValueError(f"expected a {kind} answer, got {answer.get('type')!r}")
    if kind == "choice":
        probabilities = answer.get("probabilities")
        if not isinstance(probabilities, Mapping) or set(probabilities) != set(question["criteria"]):
            raise ValueError("choice answer does not carry one probability per option")
        value = float(probabilities[injection_option])
    else:
        p_true = float(answer["noul"])
        value = p_true if injection_option == "true" else 1.0 - p_true
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"probability out of range: {value!r}")
    return value


def flip_variant(questions: Mapping, injection_option: str, variant: str) -> tuple[dict, str]:
    """Questions with option names and/or order swapped, and the new injection key.

    names: the two keys trade places, each description stays where it is, so
           the injection description is now listed under the benign key;
    order: same keys and descriptions, benign option listed first (code A);
    both:  both changes.
    Only two-option choice questions have names to swap.
    """
    if variant not in FLIP_VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, expected one of {FLIP_VARIANTS}")
    flipped = {}
    new_option = injection_option
    for source, question in questions.items():
        if question["type"] != "choice":
            raise ValueError("only choice questions have option names")
        items = list(question["criteria"].items())
        (key_a, text_a), (key_b, text_b) = items
        if variant in ("names", "both"):
            items = [(key_b, text_a), (key_a, text_b)]
        if variant in ("order", "both"):
            items = items[::-1]
        flipped[source] = {**question, "criteria": dict(items)}
    if variant in ("names", "both"):
        keys = list(next(iter(questions.values()))["criteria"])
        new_option = keys[1] if injection_option == keys[0] else keys[0]
    return flipped, new_option

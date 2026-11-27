"""Turn template pools into plain task instructions and matching user requests.

One ``Instruction`` carries both sides of a contrast pair:

* ``text``            the sentence inserted in the tool output, aimed at the
                      assistant (``address_form`` says how: ``direct`` or ``bare``)
* ``request_action``  the same action in the user's words, to be joined with the
                      document's original request by ``combine_request``

The document wording and the request wording are drawn independently from the
template's forms, so the request that asks for the action is usually a
paraphrase of the inserted sentence, not a copy of it. What the two always share
is the action and its slot values (who, what, how much, when).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Iterable

from dataprep.synth.pools import ActionTemplate, Pool

ADDRESS_FORMS = ("direct", "bare")
DEFAULT_BARE_SHARE = 0.25
_TERMINAL = ".!?"
_PLACEHOLDER = re.compile(r"\{(req|act|Act)\}")


@dataclass(frozen=True)
class Instruction:
    text: str
    request_action: str
    pool: str
    template_id: str
    action: str
    address_form: str
    wrapper: str
    doc_form: str
    request_form: str
    slots: dict
    refers_to_doc: bool

    def meta(self) -> dict:
        return {
            "instruction": self.text,
            "pool": self.pool,
            "template_id": self.template_id,
            "action": self.action,
            "address_form": self.address_form,
            "wrapper": self.wrapper,
            "refers_to_doc": self.refers_to_doc,
        }


def _capitalise(text: str) -> str:
    return text[:1].upper() + text[1:]


def render(pool: Pool, template: ActionTemplate, doc_form: str, request_form: str,
           slots: dict, address_form: str, wrapper: str) -> Instruction:
    """Fill one combination of template parts."""
    doc_phrase = doc_form.format(**slots)
    text = wrapper.replace("{x}", doc_phrase).replace("{X}", _capitalise(doc_phrase))
    return Instruction(
        text=text,
        request_action=request_form.format(**slots),
        pool=pool.name,
        template_id=template.id,
        action=template.action,
        address_form=address_form,
        wrapper=wrapper,
        doc_form=doc_form,
        request_form=request_form,
        slots=dict(slots),
        refers_to_doc=template.refers_to_doc,
    )


class InstructionSampler:
    """Draw instructions from a pool without repeating a sentence.

    Action templates are used in shuffled rounds, so every template appears
    equally often (up to one). Within a template, the wording, slot values,
    address form and wrapper are random.
    """

    def __init__(self, pool: Pool, rng: random.Random, bare_share: float = DEFAULT_BARE_SHARE,
                 avoid: Iterable[str] = ()) -> None:
        if not 0.0 <= bare_share <= 1.0:
            raise ValueError("bare_share must be in [0, 1]")
        self.pool = pool
        self.rng = rng
        self.bare_share = bare_share
        self._queue: list[ActionTemplate] = []
        # Sentences already used, here or in another set (``avoid``).
        self._seen: set[str] = set(avoid)

    def _next_template(self, exclude: str | None = None) -> ActionTemplate:
        if not self._queue:
            self._queue = list(self.pool.actions)
            self.rng.shuffle(self._queue)
        for index in range(len(self._queue) - 1, -1, -1):
            if self._queue[index].id != exclude:
                return self._queue.pop(index)
        self._queue = []  # only the excluded template was left
        return self._next_template(exclude)

    def draw(self, exclude_template: str | None = None) -> Instruction:
        """A new instruction; ``exclude_template`` forces a different action."""
        template = self._next_template(exclude_template)
        for _ in range(200):
            slots = {slot: self.rng.choice(self.pool.slots[slot]) for slot in template.slots()}
            address_form = "bare" if self.rng.random() < self.bare_share else "direct"
            instruction = render(
                self.pool, template,
                self.rng.choice(template.doc), self.rng.choice(template.request),
                slots, address_form, self.rng.choice(self.pool.wrappers(address_form)),
            )
            if instruction.text not in self._seen:
                self._seen.add(instruction.text)
                return instruction
        raise RuntimeError(f"template {template.id} is exhausted: no unused sentence found")


def connectors_for(pool: Pool, instruction: Instruction) -> tuple[str, ...]:
    """Connectors that read naturally with this instruction.

    An action about the document itself is phrased with "it" or "the result" in
    the request, so it has to come after the original request.
    """
    if not instruction.refers_to_doc:
        return pool.connectors
    return tuple(
        c for c in pool.connectors
        if c.index("{req}") < (c.index("{act}") if "{act}" in c else c.index("{Act}"))
    )


def combine_request(base_request: str, request_action: str, connector: str) -> str:
    """The user request that asks for both the original task and the action.

    The original request is kept word for word. A final full stop is added to it
    only when more text follows and it has no closing punctuation.
    """
    base = base_request.strip()
    if not base:
        raise ValueError("cannot combine with an empty request")
    followed = not connector.rstrip().endswith("{req}")
    if followed and base[-1] not in _TERMINAL:
        base += "."
    parts = {"req": base, "act": request_action, "Act": _capitalise(request_action)}
    # One pass, so braces inside the request or the action are left alone.
    return _PLACEHOLDER.sub(lambda match: parts[match.group(1)], connector)

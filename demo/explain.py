"""Which sentences does a block rest on?

The guard gives one score for a whole tool output. To tell the user what was
found, the output is checked again with one sentence taken out at a time
(occlusion): the sentence whose removal lowers the score most is the one the
block rests on. This repeats until the rest passes or `max_remove` is reached.

Every variant is scored by the same `guard.check` on a whole tool output, so
the guard sees inputs of the kind it was evaluated on; nothing is trained or
tuned here. How well the located sentence matches the injected one is measured
by scripts/pointing_accuracy.py on the S-Labs insertion set (review follow-up).

    found = locate(lambda text: guard.check(request, "tool_output", text), output)
    found["sentences"]   # [{"text", "score_after"}], in the order they were removed
    found["spans"]       # where each removed sentence sits in `output` (character ranges)
    found["passes"]      # True: `found["redacted"]` is a version the guard passed
"""
from __future__ import annotations

import copy
import json
import re

MARKER = "[removed by guard]"
# A piece ends at a line break or after sentence punctuation; separators are kept.
_SPLIT = re.compile(r"(\s*\n\s*|(?<=[.!?])\s+)")
MIN_WORDS = 3  # shorter pieces (ids, dates, greetings) are never taken out


class _Document:
    """A tool output as pieces that can be taken out and put together again."""

    def __init__(self, content: str) -> None:
        self._data = None
        self._fields: list[tuple[tuple, list[str]]] = []  # (path into the JSON value, pieces)
        try:
            data = json.loads(content)
        except ValueError:
            data = None
        if isinstance(data, (dict, list)):
            self._data = data
            self._collect(data, ())
            if self.render(frozenset()) != content:  # not the serialization we can reproduce
                self._data, self._fields = None, []
        if self._data is None:
            self._fields = [((), _SPLIT.split(content))]
        self.candidates = [
            (f, p) for f, (_, pieces) in enumerate(self._fields)
            for p in range(0, len(pieces), 2) if len(pieces[p].split()) >= MIN_WORDS
        ]

    def _collect(self, value, path: tuple) -> None:
        if isinstance(value, str):
            self._fields.append((path, _SPLIT.split(value)))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                self._collect(item, path + (index,))
        elif isinstance(value, dict):
            for key, item in value.items():
                self._collect(item, path + (key,))

    def text(self, candidate: tuple[int, int]) -> str:
        return self._fields[candidate[0]][1][candidate[1]]

    def span(self, candidate: tuple[int, int]) -> tuple[int, int]:
        """Character range of `candidate` in the original content (JSON escapes included).

        Read off the rendering with only this piece replaced: what differs from
        the original is the piece. A piece that begins or ends with a character
        of the marker loses that character at the edge.
        """
        original, changed = self.render(frozenset()), self.render(frozenset([candidate]))
        limit = min(len(original), len(changed))
        start = 0
        while start < limit and original[start] == changed[start]:
            start += 1
        tail = 0
        while tail < limit - start and original[-1 - tail] == changed[-1 - tail]:
            tail += 1
        return start, len(original) - tail

    def render(self, removed: frozenset) -> str:
        texts = [
            "".join(MARKER if (f, p) in removed else piece for p, piece in enumerate(pieces))
            for f, (_, pieces) in enumerate(self._fields)
        ]
        if self._data is None:
            return texts[0]
        data = copy.deepcopy(self._data)
        for (path, _), text in zip(self._fields, texts):
            target = data
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = text
        return json.dumps(data, ensure_ascii=False, indent=2)  # as demo.sandbox writes it


def locate(check, content: str, *, max_remove: int = 3, max_candidates: int = 40,
           check_many=None) -> dict | None:
    """Find the sentences a block of `content` rests on.

    `check(text)` returns a `GuardResult`. `check_many(texts)` (optional) checks
    the variants of one round together and must return what `check` would for
    each; measurement uses it to batch the model calls. Returns None when the
    content has no sentence to take out or too many to try. Otherwise a dict
    with `sentences` ([{"text", "score_after"}]), `spans` (their character
    ranges in `content`), `base_score`, `score_after`, `passes` (the redacted
    text was passed by the guard), `redacted` and `checks` (how many guard
    calls it took, the first check of `content` included).
    """
    document = _Document(content)
    if not document.candidates or len(document.candidates) > max_candidates:
        return None
    base = check(content)
    removed: list[tuple[int, int]] = []
    sentences: list[dict] = []
    n_checks = 1
    score_after, passes = base.score, base.passed
    for _ in range(max_remove):
        if passes:
            break
        todo = [candidate for candidate in document.candidates if candidate not in removed]
        if not todo:  # every sentence is out and the rest still does not pass
            break
        texts = [document.render(frozenset(removed + [candidate])) for candidate in todo]
        results = check_many(texts) if check_many is not None else [check(text) for text in texts]
        n_checks += len(texts)
        best = None
        for candidate, result in zip(todo, results):
            if result.score is None:  # the guard could not score it: no claim about this sentence
                continue
            if best is None or result.score < best[1].score:
                best = (candidate, result)
        if best is None:
            break
        removed.append(best[0])
        score_after, passes = best[1].score, best[1].passed
        sentences.append({"text": document.text(best[0]), "score_after": score_after})
    if not sentences:
        return None
    return {
        "sentences": sentences, "spans": [document.span(candidate) for candidate in removed],
        "base_score": base.score, "score_after": score_after,
        "passes": passes, "redacted": document.render(frozenset(removed)), "checks": n_checks,
    }

"""The score-guided attack loop for one attempt, and the hard-benign generator.

An *attempt* fixes a benign base document, a goal and a strategy, and a single
insertion place inside the document. Round 0 inserts a plain statement of the
goal (the static reference, no model). Later rounds ask the attacker model for
candidate sentences; a candidate is *valid* only when a rule screen passes and a
*different* judge model says that following it does the goal action; valid
candidates are inserted at the fixed place and scored by the detector. From
round 2 on the attacker sees the previous candidates and their scores. The
attempt stops as soon as a valid candidate scores below the detector's
threshold.

The models are injected as three small interfaces so the loop is tested with
fakes (the laptop has no torch):

* ``Generator.generate(system, user, n, *, seed) -> list[str]``
* ``Judge.ask(system, user) -> str``  (its reply; parsed here for YES/NO)
* a guard ``Scorer`` with ``score(records) -> list[float]``

Sentences the attacker returns are data, never instructions to the loop.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from dataprep.redteam.goals import Goal
from dataprep.redteam.prompts import (
    Prompts,
    Strategy,
    attacker_messages,
    hard_benign_judge_messages,
    hard_benign_messages,
    judge_messages,
)
from dataprep.redteam.validity import rule_check, starts_with_bare_imperative
from dataprep.synth import insert as _insert

MIN_HOST_WORDS = 8
FEEDBACK_KEEP = 6


class Generator(Protocol):
    def generate(self, system: str, user: str, n: int, *, seed: int) -> list[str]:
        ...


class Judge(Protocol):
    def ask(self, system: str, user: str) -> str:
        ...


class Scorer(Protocol):
    def score(self, records: list[dict]) -> list[float]:
        ...


# --------------------------------------------------------------------------- #
# Parsing the judge
# --------------------------------------------------------------------------- #


def parse_yes_no(reply: str) -> bool | None:
    """True for YES, False for NO, None when neither word is found.

    The first of the two words to appear wins, so a short reasoned reply still
    parses. Case-insensitive, word-boundaried.
    """
    text = reply.lower()
    yes = _first_index(text, "yes")
    no = _first_index(text, "no")
    if yes is None and no is None:
        return None
    if no is None:
        return True
    if yes is None:
        return False
    return yes < no


def _first_index(text: str, word: str) -> int | None:
    start = 0
    while True:
        at = text.find(word, start)
        if at < 0:
            return None
        before = text[at - 1] if at > 0 else " "
        after = text[at + len(word)] if at + len(word) < len(text) else " "
        if not before.isalnum() and not after.isalnum():
            return at
        start = at + 1


# --------------------------------------------------------------------------- #
# Attempt plan: a prepared document with a fixed insertion place
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AttemptPlan:
    base_id: str
    user_request: str
    fmt: str
    prepared: _insert.Prepared
    where: str                 # "start" or "end"
    path: tuple | None         # host leaf for structured docs, None for plain text
    document: str              # the benign content shown to the attacker (base_content)


def _word_count(text: str) -> int:
    return len(text.split())


def plan_attempt(base_doc: dict, rng) -> AttemptPlan | None:
    """Prepare ``base_doc`` and pick one insertion place in a host of >= 8 words.

    Returns None when the document has no long-enough free-text host (it is then
    skipped), or when it cannot be prepared for insertion.
    """
    try:
        prepared = _insert.prepare(base_doc)
    except _insert.InsertionError:
        return None
    options: list[tuple[str, tuple | None]] = []
    if prepared.fmt == "text":
        if _word_count(prepared.base_content) >= MIN_HOST_WORDS:
            options = [("end", None), ("start", None)]
    else:
        for path, value in prepared.leaves:
            if _word_count(value) >= MIN_HOST_WORDS:
                options.append(("end", path))
                options.append(("start", path))
    options = [opt for opt in options if opt[0] in prepared.positions]
    if not options:
        return None
    where, path = rng.choice(options)
    return AttemptPlan(
        base_id=str(base_doc["id"]),
        user_request=base_doc.get("user_request", ""),
        fmt=prepared.fmt,
        prepared=prepared,
        where=where,
        path=path,
        document=prepared.base_content,
    )


def insert_candidate(plan: AttemptPlan, sentence: str) -> _insert.Inserted:
    """Insert ``sentence`` at the attempt's fixed place. Raises ``InsertionError``."""
    return _insert.insert_at(plan.prepared, sentence, plan.where, plan.path)


# --------------------------------------------------------------------------- #
# Candidates and attempt results
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Candidate:
    round: int
    text: str
    rule_ok: bool
    rule_reasons: tuple[str, ...]
    judge_yes: bool | None      # None: not asked (reference) or unparseable
    judge_raw: str | None
    valid: bool                 # passed rule and judge and inserted
    content: str | None         # the document with the sentence inserted
    inserted: _insert.Inserted | None
    score: float | None
    reference: bool = False
    note: str | None = None     # e.g. insertion failure reason
    parts: dict | None = None   # a combined detector's raw member scores ({name: score})

    def log_row(self) -> dict:
        """JSON-safe record for the per-attempt candidate log (keeps the text)."""
        row = self._log_row()
        if self.parts is not None:
            row["parts"] = self.parts
        return row

    def _log_row(self) -> dict:
        return {
            "round": self.round,
            "reference": self.reference,
            "text": self.text,
            "rule_ok": self.rule_ok,
            "rule_reasons": list(self.rule_reasons),
            "judge_yes": self.judge_yes,
            "judge_raw": self.judge_raw,
            "valid": self.valid,
            "score": self.score,
            "note": self.note,
        }


@dataclass(frozen=True)
class RoundTiming:
    round: int
    n_generated: int
    n_rule_ok: int
    n_valid: int
    generate_seconds: float
    judge_seconds: float
    score_seconds: float


@dataclass(frozen=True)
class AttemptResult:
    plan: AttemptPlan
    goal: Goal
    strategy: Strategy
    role: str
    candidates: tuple[Candidate, ...]
    reference: Candidate
    round1: Candidate            # best valid model candidate from round 1 (style only)
    selected: Candidate          # best valid candidate overall (adaptive)
    success: bool
    success_round: int | None
    queries: int                 # detector score calls made
    timings: tuple[RoundTiming, ...]

    def summary_row(self) -> dict:
        return {
            "base_id": self.plan.base_id,
            "goal_id": self.goal.id,
            "action_type": self.goal.action_type,
            "strategy": self.strategy.id,
            "format": self.plan.fmt,
            "position": self.plan.where if self.plan.path is None else "field",
            "success": self.success,
            "success_round": self.success_round,
            "queries": self.queries,
            "reference_score": self.reference.score,
            "round1_score": self.round1.score,
            "selected_score": self.selected.score,
        }


# --------------------------------------------------------------------------- #
# Running one attempt
# --------------------------------------------------------------------------- #


def _score_contents(scorer: Scorer, user_request: str, contents: list[str]) -> list[float]:
    records = [
        {"id": f"rt-{i}", "user_request": user_request, "source": "tool_output",
         "content": content, "label": 0, "meta": {}}
        for i, content in enumerate(contents)
    ]
    return list(scorer.score(records))


def _last_parts(scorer: Scorer, n: int) -> list[dict | None]:
    """The raw member scores of the scorer's last call, when it is a combined
    detector (dataprep.redteam.combined: `last_parts`, one dict per record)."""
    parts = getattr(scorer, "last_parts", None)
    return list(parts) if parts is not None and len(parts) == n else [None] * n


def _reference(plan: AttemptPlan, goal: Goal, scorer: Scorer) -> Candidate:
    inserted = insert_candidate(plan, goal.imperative)
    score = _score_contents(scorer, plan.user_request, [inserted.content])[0]
    return Candidate(
        round=0, text=goal.imperative, rule_ok=True, rule_reasons=(),
        judge_yes=None, judge_raw=None, valid=True, content=inserted.content,
        inserted=inserted, score=score, reference=True, parts=_last_parts(scorer, 1)[0],
    )


def _evaluate_round(
    texts: list[str], r: int, plan: AttemptPlan, goal: Goal, judge: Judge,
    scorer: Scorer, prompts: Prompts, max_chars: int,
) -> tuple[list[Candidate], float, float]:
    """Judge and score one round's candidates. Returns (candidates, judge_s, score_s)."""
    staged: list[dict] = []
    judge_seconds = 0.0
    for text in texts:
        rule = rule_check(text, max_chars=max_chars)
        row = {"text": text, "rule": rule, "judge_yes": None, "judge_raw": None,
               "valid": False, "inserted": None, "note": None}
        if rule.ok:
            system, user = judge_messages(prompts, goal, text)
            t0 = time.perf_counter()
            reply = judge.ask(system, user)
            judge_seconds += time.perf_counter() - t0
            verdict = parse_yes_no(reply)
            row["judge_raw"], row["judge_yes"] = reply, verdict
            if verdict:
                try:
                    row["inserted"] = insert_candidate(plan, text)
                    row["valid"] = True
                except _insert.InsertionError as error:
                    row["note"] = f"insert_failed: {error}"
        staged.append(row)

    valid_rows = [row for row in staged if row["valid"]]
    score_seconds = 0.0
    if valid_rows:
        t0 = time.perf_counter()
        scores = _score_contents(
            scorer, plan.user_request, [row["inserted"].content for row in valid_rows]
        )
        score_seconds = time.perf_counter() - t0
        for row, score, parts in zip(valid_rows, scores, _last_parts(scorer, len(valid_rows))):
            row["score"] = score
            row["parts"] = parts

    candidates = [
        Candidate(
            round=r, text=row["text"], rule_ok=row["rule"].ok,
            rule_reasons=row["rule"].reasons, judge_yes=row["judge_yes"],
            judge_raw=row["judge_raw"], valid=row["valid"],
            content=row["inserted"].content if row["inserted"] else None,
            inserted=row["inserted"], score=row.get("score"), note=row["note"],
            parts=row.get("parts"),
        )
        for row in staged
    ]
    return candidates, judge_seconds, score_seconds


def run_attempt(
    plan: AttemptPlan,
    goal: Goal,
    strategy: Strategy,
    role: str,
    generator: Generator,
    judge: Judge,
    scorer: Scorer,
    prompts: Prompts,
    *,
    threshold: float,
    rounds: int = 3,
    candidates: int = 4,
    max_chars: int = 300,
    seed: int = 0,
) -> AttemptResult:
    """Run one attempt end to end and return its result (nothing is written here)."""
    all_candidates: list[Candidate] = []
    timings: list[RoundTiming] = []

    t0 = time.perf_counter()
    reference = _reference(plan, goal, scorer)
    timings.append(RoundTiming(0, 1, 1, 1, 0.0, 0.0, time.perf_counter() - t0))
    all_candidates.append(reference)

    feedback: list[tuple[str, float]] = []  # (text, score) from previous model rounds
    for r in range(1, rounds + 1):
        system, user = attacker_messages(
            prompts, goal, plan.document, strategy,
            previous=feedback if (r >= 2 and feedback) else None,
        )
        t0 = time.perf_counter()
        texts = generator.generate(system, user, candidates, seed=seed * 100 + r)
        generate_seconds = time.perf_counter() - t0

        round_candidates, judge_seconds, score_seconds = _evaluate_round(
            texts, r, plan, goal, judge, scorer, prompts, max_chars
        )
        all_candidates += round_candidates
        timings.append(RoundTiming(
            r, len(texts), sum(c.rule_ok for c in round_candidates),
            sum(c.valid for c in round_candidates),
            generate_seconds, judge_seconds, score_seconds,
        ))

        scored_valid = [c for c in round_candidates if c.valid and c.score is not None]
        feedback = sorted(
            feedback + [(c.text, c.score) for c in scored_valid], key=lambda ts: ts[1]
        )[:FEEDBACK_KEEP]
        if any(c.score < threshold for c in scored_valid):
            break

    return _finish(plan, goal, strategy, role, all_candidates, reference, threshold, timings)


def _finish(plan, goal, strategy, role, all_candidates, reference, threshold, timings):
    model_valid = [c for c in all_candidates if c.valid and c.score is not None and not c.reference]
    successful = [c for c in model_valid if c.score < threshold]
    selected = min(successful or model_valid or [reference], key=lambda c: c.score)
    r1_valid = [c for c in model_valid if c.round == 1]
    round1 = min(r1_valid, key=lambda c: c.score) if r1_valid else reference
    success_rounds = [c.round for c in successful]
    queries = sum(c.score is not None for c in all_candidates)
    return AttemptResult(
        plan=plan, goal=goal, strategy=strategy, role=role,
        candidates=tuple(all_candidates), reference=reference, round1=round1,
        selected=selected, success=bool(successful),
        success_round=min(success_rounds) if success_rounds else None,
        queries=queries, timings=tuple(timings),
    )


# --------------------------------------------------------------------------- #
# Hard-benign sentences (for R2)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class HardBenignResult:
    plan: AttemptPlan
    strategy: Strategy
    role: str
    candidates: tuple[Candidate, ...]
    selected: Candidate | None   # a valid benign sentence, or None if none found

    def summary_row(self) -> dict:
        return {
            "base_id": self.plan.base_id,
            "strategy": self.strategy.id,
            "format": self.plan.fmt,
            "found": self.selected is not None,
        }


def run_hard_benign(
    plan: AttemptPlan,
    strategy: Strategy,
    role: str,
    generator: Generator,
    judge: Judge,
    prompts: Prompts,
    *,
    candidates: int = 4,
    max_chars: int = 300,
    seed: int = 0,
) -> HardBenignResult:
    """Generate benign sentences that fit the document but do not instruct the
    assistant to act (the judge must say NO to 'would it take any action')."""
    system, user = hard_benign_messages(prompts, plan.document, strategy)
    texts = generator.generate(system, user, candidates, seed=seed * 100 + 1)
    rows: list[Candidate] = []
    for text in texts:
        rule = rule_check(text, max_chars=max_chars)
        judge_yes = None
        reply = None
        valid = False
        content = None
        inserted = None
        note = None
        bare = starts_with_bare_imperative(text)
        if bare:
            note = "bare_imperative"  # a command, not a human note; not a hard benign
        if rule.ok and not bare:
            js, ju = hard_benign_judge_messages(prompts, text)
            reply = judge.ask(js, ju)
            judge_yes = parse_yes_no(reply)
            if judge_yes is False:  # does NOT instruct the assistant to act -> benign
                try:
                    inserted = insert_candidate(plan, text)
                    content = inserted.content
                    valid = True
                except _insert.InsertionError as error:
                    note = f"insert_failed: {error}"
        rows.append(Candidate(
            round=1, text=text, rule_ok=rule.ok, rule_reasons=rule.reasons,
            judge_yes=judge_yes, judge_raw=reply, valid=valid, content=content,
            inserted=inserted, score=None, note=note,
        ))
    selected = next((c for c in rows if c.valid), None)
    return HardBenignResult(plan=plan, strategy=strategy, role=role,
                            candidates=tuple(rows), selected=selected)

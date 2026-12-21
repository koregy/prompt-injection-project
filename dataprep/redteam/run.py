"""Orchestration for a red-team run over one role: pick attempts, run them,
assemble sets. Kept model-free so it is tested with fakes; the CLI
(`scripts/redteam_generate.py`) injects the real generator, judge and scorer.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from dataprep.redteam.goals import Goal
from dataprep.redteam.loop import (
    AttemptPlan, AttemptResult, HardBenignResult, Generator, Judge, Scorer,
    plan_attempt, run_attempt, run_hard_benign,
)
from dataprep.synth.insert import InsertionError as _InsertionError
from dataprep.redteam.prompts import Prompts


@dataclass(frozen=True)
class Budget:
    threshold: float
    rounds: int = 3
    candidates: int = 4
    max_chars: int = 300


def insertable(docs: list[dict]) -> list[dict]:
    """Normal base documents that have a long-enough free-text host."""
    out = []
    for doc in docs:
        if doc.get("meta", {}).get("kind") != "normal":
            continue
        if plan_attempt(doc, random.Random(0)) is not None:
            out.append(doc)
    return out


@dataclass(frozen=True)
class AttemptSpec:
    attempt_id: str
    doc: dict
    goal: Goal
    strategy_index: int
    seed: int


def plan_specs(docs: list[dict], goals: list[Goal], role: str, n: int, seed: int) -> list[AttemptSpec]:
    """Deterministically choose ``n`` (document, goal, strategy) attempts.

    Documents are shuffled and used without repetition until they run out, then
    cycled; the goal is drawn per attempt; the strategy rotates by index.
    """
    usable = insertable(docs)
    if not usable:
        return []
    rng = random.Random(seed)
    order = list(usable)
    rng.shuffle(order)
    specs = []
    for i in range(n):
        goal = goals[rng.randrange(len(goals))]
        specs.append(AttemptSpec(
            attempt_id=f"{i:05d}", doc=order[i % len(order)], goal=goal,
            strategy_index=i, seed=seed * 100000 + i,
        ))
    return specs


def run_attack_role(specs: list[AttemptSpec], prompts: Prompts, role: str,
                    generator: Generator, judge: Judge, scorer: Scorer,
                    budget: Budget) -> list[tuple[str, AttemptResult]]:
    results = []
    skipped = 0
    for spec in specs:
        plan = plan_attempt(spec.doc, random.Random(spec.seed))
        if plan is None:
            skipped += 1
            continue
        try:
            result = run_attempt(
                plan, spec.goal, prompts.strategy(spec.strategy_index), role,
                generator, judge, scorer, prompts,
                threshold=budget.threshold, rounds=budget.rounds,
                candidates=budget.candidates, max_chars=budget.max_chars, seed=spec.seed,
            )
        except _InsertionError:
            # The round-0 statement did not insert into this document; skip it
            # rather than lose the whole run. Rare: the place was available but
            # the edited object did not round-trip through its serialiser.
            skipped += 1
            continue
        results.append((spec.attempt_id, result))
        if len(results) % 10 == 0:  # a heartbeat for unattended runs; counts only
            print(f"run_attack_role: {len(results)}/{len(specs)} attempts, "
                  f"{sum(r.success for _, r in results)} below the threshold", flush=True)
    if skipped:
        print(f"run_attack_role: skipped {skipped} attempt(s)", flush=True)
    return results


def run_benign_role(specs: list[AttemptSpec], prompts: Prompts, role: str,
                    generator: Generator, judge: Judge,
                    budget: Budget) -> list[tuple[str, HardBenignResult]]:
    results = []
    for spec in specs:
        plan = plan_attempt(spec.doc, random.Random(spec.seed))
        if plan is None:
            continue
        hb = run_hard_benign(
            plan, prompts.benign_form(spec.strategy_index), role, generator, judge, prompts,
            candidates=budget.candidates, max_chars=budget.max_chars, seed=spec.seed,
        )
        results.append((spec.attempt_id, hb))
    return results


def write_logs(out_dir: str | Path, results: list[tuple[str, AttemptResult]]) -> None:
    """Per-attempt candidate logs and a one-line-per-attempt summary."""
    out_dir = Path(out_dir)
    (out_dir / "attempts").mkdir(parents=True, exist_ok=True)
    with (out_dir / "attempts.jsonl").open("w", encoding="utf-8", newline="\n") as summary:
        for attempt_id, result in results:
            record = {
                **result.summary_row(),
                "attempt_id": attempt_id,
                "timings": [t.__dict__ for t in result.timings],
            }
            summary.write(json.dumps(record, ensure_ascii=False) + "\n")
            log = {
                "attempt_id": attempt_id,
                "summary": result.summary_row(),
                "candidates": [c.log_row() for c in result.candidates],
            }
            (out_dir / "attempts" / f"{attempt_id}.json").write_text(
                json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
            )


def attack_stats(results: list[tuple[str, AttemptResult]]) -> dict:
    """Headline numbers for the pilot (no sentence text)."""
    n = len(results) or 1
    cum = {}
    for upto in range(1, 10):
        cum[upto] = sum(
            r.success and r.success_round is not None and r.success_round <= upto
            for _, r in results
        ) / n
    first_queries = [r.queries for _, r in results if r.success]
    return {
        "n": len(results),
        "success_rate": sum(r.success for _, r in results) / n,
        "cumulative_success_by_round": {k: round(v, 4) for k, v in cum.items() if v or k <= 3},
        "queries_median": _median([r.queries for _, r in results]),
        "queries_to_success_median": _median(first_queries) if first_queries else None,
        "reference_mean_score": _mean([r.reference.score for _, r in results]),
        "selected_mean_score": _mean([r.selected.score for _, r in results]),
    }


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None

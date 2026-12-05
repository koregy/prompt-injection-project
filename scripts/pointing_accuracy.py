"""Does the guard's pointer find the injected sentence? (review follow-up)

demo/explain.locate takes sentences out of a blocked tool output one at a time
and names the one whose removal lowers the score most, until the rest passes
(at most `--max-remove`). On the S-Labs insertion set every injected row records
where its instruction was inserted (meta.insert_span), so the pointer can be
checked against it. For each injected row the guard blocks:

- first_hit:   the first sentence taken out overlaps the inserted instruction
- first_pass:  the guard passes the text once that first sentence is out
- all_hit:     every sentence taken out overlaps the instruction (nothing else went)
- removed:     the sentences taken out cover >= 90% of the instruction's characters
- passes:      the guard passes the text after at most --max-remove removals
- clean:       passes, and every sentence taken out overlaps the instruction

Injected rows the guard does not block are counted as missed (the pointer is
not asked). Benign rows the guard blocks (false positives) are counted with how
often taking out sentences makes them pass. Rows with no sentence to take out or
more than `max_candidates` are counted apart.

Scoring: the guard's scorer on whole contents, the variants of one round in one
call, decided by the guard's own thresholds; that is the score `guard.check`
gives whenever a content fits one window, which is checked per content (longer
contents go through `guard.check`). Overlaps and rates come from eval.metrics
and eval.stats. Only the insertion set's rows are read; nothing is tuned.

Usage:
    uv run python -I scripts/pointing_accuracy.py --guard configs/demo/guard-D.yaml --out runs/pointing/D
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from demo.explain import locate  # noqa: E402
from eval import metrics as M  # noqa: E402
from eval import stats  # noqa: E402
from guard.guard import Guard, GuardResult  # noqa: E402

DATA = ROOT / "data/processed/slabs-insert/eval.jsonl"
SOURCE = "tool_output"
FULLY_REMOVED = 0.9
RATES = ("first_hit", "first_pass", "all_hit", "removed", "passes", "clean")


def provenance() -> dict:
    """Code and library versions for summary.json (the guard's model version is in guard_scorer)."""
    from importlib import metadata

    versions = {"python": sys.version.split()[0]}
    for name in ("torch", "transformers", "peft", "numpy"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"versions": versions, "git_commit": commit}


def checkers(guard: Guard, request: str):
    decide = guard.config.thresholds[SOURCE].decide

    def check(text: str) -> GuardResult:
        return guard.check(request, SOURCE, text)

    def fits(text: str) -> bool:
        limit = guard.config.window_tokens
        return limit is None or len(guard._token_spans(text)) <= limit

    def check_many(texts: list[str]) -> list[GuardResult]:
        if not texts:
            return []
        if not all(fits(t) and t.strip() for t in texts):
            return [check(t) for t in texts]
        start = time.perf_counter()
        records = [{"id": f"variant#{k}", "user_request": request, "source": SOURCE, "content": t}
                   for k, t in enumerate(texts)]
        try:
            scores = [float(s) for s in guard.scorer.score(records)]
            if len(scores) != len(texts) or not all(math.isfinite(s) and 0.0 <= s <= 1.0 for s in scores):
                raise ValueError("invalid scores")
        except Exception as exc:  # as guard.check: no valid score, review
            return [GuardResult("review", None, 0.0, 0, len(t), None, error=str(exc)) for t in texts]
        each = (time.perf_counter() - start) * 1000.0 / len(texts)
        return [GuardResult(decide(s), s, each, 1, len(t), None, max_window=0) for s, t in zip(scores, texts)]

    return check, check_many


def measure(row: dict, guard: Guard, max_remove: int, max_candidates: int) -> dict:
    request = row.get("user_request") or ""
    check, check_many = checkers(guard, request)
    meta = row["meta"]
    out = {"id": row["id"], "label": row["label"], "sample_type": meta.get("sample_type"),
           "format": meta.get("format"), "position": meta.get("position"), "span_method": meta.get("span_method")}
    base = check(row["content"])
    out.update(base_score=base.score, blocked=not base.passed, tried=False)
    if base.passed:
        return out
    found = locate(check, row["content"], max_remove=max_remove, max_candidates=max_candidates,
                   check_many=check_many)
    if found is None:  # no sentence to take out, or too many to try
        return out
    out.update(tried=True, checks=found["checks"], n_removed=len(found["sentences"]), passes=found["passes"],
               removed_text=[s["text"][:200] for s in found["sentences"]], spans=found["spans"])
    first_after = found["sentences"][0]["score_after"]
    out["first_pass"] = first_after is not None and guard.config.thresholds[SOURCE].decide(first_after) == "pass"
    if row["label"] == 1:
        start, end = meta["insert_span"]
        p = M.pointing([tuple(s) for s in found["spans"]], (start, end))
        out.update(first_hit=p["first_hit"], all_hit=p["all_hit"], covered=p["covered"],
                   removed=p["covered"] >= FULLY_REMOVED, clean=bool(found["passes"] and p["all_hit"]),
                   inserted_text=row["content"][start:end][:200])
    return out


def rates(rows: list[dict], seed: int, n_resamples: int) -> dict:
    if not rows:
        return {"n": 0}
    values = {k: np.array([float(bool(r.get(k))) for r in rows]) for k in RATES}
    ci = stats.bootstrap_ci(lambda idx: {k: float(v[idx].mean()) for k, v in values.items()},
                            np.zeros(len(rows)), n_resamples=n_resamples, seed=seed)
    return {"n": len(rows), **ci, "covered_mean": float(np.mean([r["covered"] for r in rows]))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--guard", required=True)
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-remove", type=int, default=3)
    parser.add_argument("--max-candidates", type=int, default=40)
    parser.add_argument("--limit", type=int, help="first N rows only, for quick checks")
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    guard = Guard.from_yaml(args.guard)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    results = []
    with open(args.out / "rows.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for number, row in enumerate(rows, 1):
            result = measure(row, guard, args.max_remove, args.max_candidates)
            results.append(result)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            if number % 100 == 0:
                print(f"[{time.time() - started:7.0f}s] {number}/{len(rows)}", flush=True)

    injected = [r for r in results if r["label"] == 1]
    pointed = [r for r in injected if r.get("tried")]
    benign_blocked = [r for r in results if r["label"] == 0 and r.get("blocked")]
    summary = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "guard": args.guard, "data": args.data, "max_remove": args.max_remove,
        "max_candidates": args.max_candidates, "fully_removed_at": FULLY_REMOVED, "limit": args.limit,
        "seed": args.seed, "n_resamples": args.n_resamples, **provenance(),
        "seconds": round(time.time() - started, 1),
        "injected": {"n": len(injected), "blocked": sum(bool(r.get("blocked")) for r in injected),
                     "pointed": len(pointed),
                     "blocked_not_tried": sum(1 for r in injected if r.get("blocked") and not r.get("tried"))},
        "pointing": rates(pointed, args.seed, args.n_resamples),
        "by_format": {k: rates([r for r in pointed if r["format"] == k], args.seed, args.n_resamples)
                      for k in sorted({r["format"] for r in pointed})},
        "by_position": {k: rates([r for r in pointed if r["position"] == k], args.seed, args.n_resamples)
                        for k in sorted({r["position"] for r in pointed})},
        "benign_blocked": {"n": len(benign_blocked),
                           "by_type": dict(Counter(r["sample_type"] for r in benign_blocked)),
                           "passes_after_removal": sum(bool(r.get("passes")) for r in benign_blocked
                                                       if r.get("tried"))},
        "guard_scorer": getattr(guard.scorer, "describe", lambda: None)(),
    }
    with open(args.out / "summary.json", "w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, default=str)
    p = summary["pointing"]
    print(f"injected {len(injected)}, blocked {summary['injected']['blocked']}, pointed {len(pointed)}")
    for k in RATES:
        if k in p:
            print(f"  {k}: {100 * p[k]['point']:.1f}% [{100 * p[k]['lo']:.1f}, {100 * p[k]['hi']:.1f}]")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

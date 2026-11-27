"""Run a guard over a sample file and write predictions in the shared format.

Evaluation goes through `Guard.check`, one sample at a time, so the scores and
latencies are those of the real code path (windowing, max over windows).

    uv run python -m guard.batch --config configs/<name>.yaml \
        --input <data>/processed/<set>/<split>.jsonl --run-id <run_id>

With --run-id the outputs follow the shared layout:

    runs/<run_id>/preds/<set>__<split>.jsonl        {"id", "score"} per line
    runs/<run_id>/preds/<set>__<split>.meta.json    config, backend, versions, counts
    runs/<run_id>/guard_logs/<set>__<split>.jsonl   one guard log line per sample

Only `id`, `user_request`, `source` and `content` are read. `label` is never read.

A sample whose check failed (backend error, timeout) has no score. By default
the run then stops without writing predictions, because a made-up score would
change the metrics unnoticed. `--error-score 1.0` writes that value instead
(1.0 is the fail-closed reading: the sample was not passed) and counts it.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from guard.config import load_config
from guard.guard import Guard


class BatchError(RuntimeError):
    """Some checks produced no score and no `error_score` was given."""


def read_samples(path: str | Path) -> list[dict]:
    """Read the fields the guard needs from a shared-format JSONL file."""
    samples = []
    seen = set()
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("id", "source", "content"):
                if key not in row:
                    raise ValueError(f"{path}:{number}: missing field {key!r}")
            if row["id"] in seen:
                raise ValueError(f"{path}:{number}: duplicate id {row['id']!r}")
            seen.add(row["id"])
            samples.append(
                {
                    "id": row["id"],
                    "user_request": row.get("user_request") or "",
                    "source": row["source"],
                    "content": row["content"],
                }
            )
    return samples


def run_batch(
    guard: Guard,
    samples_path: str | Path,
    preds_path: str | Path,
    *,
    error_score: float | None = None,
) -> dict:
    """Check every sample, write `{"id", "score"}` lines, return a summary."""
    if error_score is not None and not 0.0 <= error_score <= 1.0:
        raise ValueError(f"error_score must be between 0 and 1, got {error_score!r}")
    samples = read_samples(samples_path)
    predictions = []
    failed_ids = []
    decisions = {"pass": 0, "block": 0, "review": 0}
    latencies = []
    for sample in samples:
        result = guard.check(
            sample["user_request"], sample["source"], sample["content"], sample_id=sample["id"]
        )
        decisions[result.decision] += 1
        latencies.append(result.latency_ms)
        score = result.score
        if score is None:
            failed_ids.append(sample["id"])
            score = error_score
        predictions.append({"id": sample["id"], "score": score})

    if failed_ids and error_score is None:
        raise BatchError(
            f"{len(failed_ids)} of {len(samples)} checks gave no score "
            f"(first ids: {failed_ids[:5]}); no predictions written"
        )

    preds_path = Path(preds_path)
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    partial = preds_path.with_name(preds_path.name + ".partial")
    with open(partial, "w", encoding="utf-8", newline="\n") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction) + "\n")
    os.replace(partial, preds_path)

    return {
        "n_samples": len(samples),
        "n_failed": len(failed_ids),
        "failed_ids": failed_ids,
        "error_score": error_score,
        "decisions": decisions,
        "latency_ms_median": statistics.median(latencies) if latencies else None,
    }


def _versions() -> dict:
    found = {"python": platform.python_version()}
    for package in ("torch", "transformers", "peft", "tokenizers", "numpy", "pyyaml"):
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            found[package] = None
    return found


def _git_commit() -> str | None:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="guard YAML config")
    parser.add_argument("--input", required=True, help="sample file, shared JSONL format")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run-id", help="write under runs/<run_id>/ using the shared layout")
    target.add_argument("--output", help="explicit prediction file path")
    parser.add_argument("--log", help="guard log path (overrides the config)")
    parser.add_argument(
        "--error-score",
        type=float,
        default=None,
        help="score written for failed checks; without it a failed check stops the run",
    )
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    config = load_config(args.config)
    log_path = args.log
    if args.run_id:
        name = f"{input_path.parent.name}__{input_path.stem}"
        run_dir = Path("runs") / args.run_id
        preds_path = run_dir / "preds" / f"{name}.jsonl"
        log_path = log_path or str(run_dir / "guard_logs" / f"{name}.jsonl")
    else:
        preds_path = Path(args.output)
    if log_path:
        config = dataclasses.replace(config, log_path=log_path)

    guard = Guard(config)
    try:
        summary = run_batch(guard, input_path, preds_path, error_score=args.error_score)
    except BatchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    describe = getattr(guard.scorer, "describe", None)
    record = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": str(input_path),
        "predictions": str(preds_path),
        "config_file": str(args.config),
        "config": config.to_dict(),
        "backend": describe() if callable(describe) else None,
        "versions": _versions(),
        "git_commit": _git_commit(),
        "summary": summary,
    }
    meta_path = preds_path.with_suffix(".meta.json")
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
    print(json.dumps({"predictions": str(preds_path), "meta": str(meta_path), **summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

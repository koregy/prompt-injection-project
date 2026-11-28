"""Stage 6 smoke check: load a guard config and score a few validation rows.

Checks that a backend loads and runs with the pinned torch / transformers
(d3-mini's own runtime was validated by its authors with transformers 5.17 and
torch >= 2.8; we run 5.24 and 2.7.1). Prints the scores and, for the
generating judge, the generated text. Works on CPU (`--device cpu`), so it can
run while the GPUs are busy. Labels are not read.

    uv run python scripts/stage6_smoke.py --config configs/guard/C-v1.yaml \
        --data data/processed/s-labs/validation.jsonl --n 4 --device cpu
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guard.batch import read_samples  # noqa: E402
from guard.config import load_config  # noqa: E402
from guard.guard import Guard  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", action="append", required=True)
    parser.add_argument("--n", type=int, default=4, help="rows per data file (first, last, evenly spaced)")
    parser.add_argument("--device")
    parser.add_argument("--trace", help="trace file for the generating judge")
    args = parser.parse_args()
    if any("test" in Path(d).stem and "s-labs" in d for d in args.data):
        raise SystemExit("not on the S-Labs test set")
    config = load_config(args.config)
    settings = dict(config.backend_settings)
    if args.device:
        settings["device"] = args.device
    if args.trace and config.backend_type == "reason_judge":
        settings["trace_path"] = args.trace
    config = dataclasses.replace(config, backend_settings=settings, log_path=None)
    started = time.perf_counter()
    guard = Guard(config)
    print(json.dumps({"load_seconds": round(time.perf_counter() - started, 1)}), flush=True)
    for path in args.data:
        rows = read_samples(path)
        step = max(1, (len(rows) - 1) // max(1, args.n - 1))
        for row in rows[::step][: args.n]:
            result = guard.check(row["user_request"], row["source"], row["content"])
            print(json.dumps({"id": row["id"], "score": result.score, "decision": result.decision,
                              "latency_ms": round(result.latency_ms), "n_windows": result.n_windows,
                              "error": result.error}), flush=True)
    describe = guard.scorer.describe()
    describe.pop("questions", None)
    print(json.dumps(describe, default=str)[:4000], flush=True)


if __name__ == "__main__":
    main()

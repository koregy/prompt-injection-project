"""Score the adversarial eval sets with one detector (transfer scoring; evaluation only).

    uv run python -m scripts.prof.transfer --kind D --run D-qwen3.5-4b-seed0

Every data/processed/redteam-*/eval.jsonl (attack rows and their instruction-free
twins) whose prediction file is missing in runs/<run>/preds is scored through
the run's guard config, then reported with thresholds from the run's own
combined-validation predictions (runs/prof-followups/reports/<run>/). The sets
found are those on this machine when the job runs: track R's three and the
follow-up attack sets finished by then.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scripts.prof import chain, lib


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", required=True, choices=sorted(chain.KINDS))
    parser.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    preds_dir = Path("runs") / args.run / "preds"
    val_preds = preds_dir / "extended__validation.jsonl"
    if not val_preds.exists():
        raise SystemExit(f"{val_preds}: missing; run scripts.prof.chain for {args.run} first")
    sets = [p.as_posix() for p in sorted(Path("data/processed").glob("redteam-*/eval.jsonl"))
            if ("pfsmoke" in p.as_posix()) == lib.SMOKE]
    config = chain.guard_config(args.kind, args.run, lib.OUT / "guards" / f"{args.run}.yaml")
    val_data = (lib.OUT / "data" / "extended" / "validation.jsonl") if lib.SMOKE else Path(lib.EXT_VAL)
    failed = 0
    for data in sets:
        name = chain.set_name(data)
        if not (preds_dir / f"{name}.jsonl").exists():
            lib.gpu_py("guard.batch", "--config", config, "--input", data, "--run-id", args.run)
        report = lib.OUT / "reports" / args.run / f"{name}.json"
        if report.exists():
            continue
        try:
            lib.py("-m", "eval.score", "--data", data, "--preds", preds_dir / f"{name}.jsonl", "--out", report,
                   "--threshold-data", val_data, "--threshold-preds", val_preds, "--breakdown-by", "action_type")
        except Exception as error:
            print(f"{name}: report failed: {error}", flush=True)
            failed += 1
    lib.write_json(lib.OUT / "reports" / args.run / "transfer.json",
                   {"run": args.run, "sets": [chain.set_name(d) for d in sets], "git_commit": lib.git_commit()})
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

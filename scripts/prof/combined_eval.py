"""A guard of two detectors (blocked when either blocks), from stored predictions (follow-up item 14).

    uv run python -m scripts.prof.combined_eval --name D+B-adv2 \
        --member D-qwen3.5-4b-seed0 --member B-adv2-modernbert-large-lr1e-5-seed0

For each rule (validation max F1, validation 1% FPR) every member's score is
moved so that its own threshold of that rule is 0.5 and the largest is written
as the combined score (runs/prof-followups/combined/<name>/preds/<rule>/<set>.jsonl).
eval.score then reads it at the fixed threshold 0.5 (configs/prof/combined-threshold.yaml,
its `frozen` entry): detection rate, FPR, and with --cluster-by content the
per-document rates (AgentDojo by row and by document). Sets: those of the
scoring chain plus the adversarial eval sets, wherever every member has a
prediction file. Member thresholds come from each member's own
combined-validation predictions; no evaluation set chooses anything. CPU only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dataprep.redteam.combined import rescale
from scripts.prof import chain, lib

FROZEN = "configs/prof/combined-threshold.yaml"
VAL = "extended__validation.jsonl"


def data_sets() -> list[tuple[str, list[str]]]:
    sets = [(d, e) for d, e in chain.SETS if Path(d).exists()]
    if lib.SMOKE:  # the short copies the smoke chain scored
        sets = [((lib.OUT / "data" / Path(d).parent.name / Path(d).name).as_posix(), e) for d, e in sets]
        sets = [(d, e) for d, e in sets if Path(d).exists()]
    for path in sorted(Path("data/processed").glob("redteam-*/eval.jsonl")):
        if ("pfsmoke" in path.as_posix()) == lib.SMOKE:
            sets.append((path.as_posix(), ["--breakdown-by", "action_type"]))
    return sets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--member", action="append", required=True, help="run folder name (two or more)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    out = lib.OUT / "combined" / args.name
    members = {}
    for run in args.member:
        val = Path("runs") / run / "preds" / VAL
        if not val.exists():
            print(f"{val}: missing, {args.name} not computed", flush=True)
            return 0
        members[run] = lib.thresholds(lib.val_data(), val)
    lib.write_json(out / "members.json", {"name": args.name, "members": members, "git_commit": lib.git_commit()})
    failed = 0
    for data, extra in data_sets():
        lib.forbid_test(data)
        name = chain.set_name(data)
        files = {run: Path("runs") / run / "preds" / f"{name}.jsonl" for run in members}
        if not all(p.exists() for p in files.values()):
            continue
        scores = {run: {r["id"]: float(r["score"]) for r in lib.read_jsonl(p)} for run, p in files.items()}
        ids = [r["id"] for r in lib.read_jsonl(data)]
        if any(i not in s for s in scores.values() for i in ids):
            print(f"{name}: a member's predictions do not cover the set, left out", flush=True)
            continue
        for rule in ("max_f1", "fpr"):
            report = out / rule / f"{name}.json"
            if report.exists() and not args.force:
                continue
            preds = out / "preds" / rule / f"{name}.jsonl"
            lib.write_jsonl(preds, [
                {"id": i, "score": max(rescale(scores[run][i], members[run][rule]) for run in members)} for i in ids])
            extra_args = [a for a in extra]
            if "--exclude-ids" in extra_args:
                at = extra_args.index("--exclude-ids")
                if lib.SMOKE:
                    del extra_args[at:at + 2]
            try:
                lib.py("-m", "eval.score", "--data", data, "--preds", preds, "--out", report,
                       "--frozen-config", FROZEN, *extra_args)
            except Exception as error:
                print(f"{name}/{rule}: report failed: {error}", flush=True)
                failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

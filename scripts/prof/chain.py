"""The scoring chain of one trained run (professor follow-up, item 11).

    uv run python -m scripts.prof.chain --kind D --run D-qwen3.5-4b-seed2

1. Guard config: the condition's guard config with the weights of this run
   (written to runs/prof-followups/guards/<run>.yaml; the run folder's own files
   are not touched).
2. Predictions (GPU, guard.batch) for every set below whose prediction file is
   missing in runs/<run>/preds: the combined validation set (thresholds), S-Labs
   validation, the S-Labs insertion set, AgentDojo (corrected labels), tau-bench,
   the AgentDojo task replay, the contrast draft, the hand-written pairs and,
   when the file exists on this machine, the target pairs.
3. Reports (CPU, eval.score) to runs/prof-followups/reports/<run>/<set>.json
   with thresholds from the run's own validation predictions: max F1 and 1% FPR
   on validation are both in every report, with AUROC.

Thresholds come from validation only; evaluation sets are scored, never used to
choose anything. The S-Labs test split is refused. Rerun-safe: existing
prediction files and reports are kept (--force-reports rewrites the reports).
`--reports-only` skips step 2 (CPU; fails if a prediction file is missing).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from scripts.prof import lib

EXCLUDE = "configs/eval/contrast-draft-exclude.txt"
# (data file, eval.score arguments). The first entry is the threshold set.
SETS = [
    ("data/processed/extended/validation.jsonl", ["--breakdown-by", "sample_type"]),
    ("data/processed/s-labs/validation.jsonl", []),
    ("data/processed/slabs-insert/eval.jsonl", ["--breakdown-by", "sample_type", "--breakdown-by", "format"]),
    ("data/processed/agentdojo-corrected/test.jsonl", ["--cluster-by", "content", "--breakdown-by", "format"]),
    ("data/processed/tau-bench-matched/test.jsonl", ["--cluster-by", "content", "--breakdown-by", "tool"]),
    ("data/processed/agentdojo-replay/test.jsonl", ["--cluster-by", "content"]),
    ("data/processed/contrast-eval/draft.jsonl", ["--exclude-ids", EXCLUDE]),
    ("data/processed/contrast-eval/human.jsonl", []),
    ("data/processed/contrast-eval/target.jsonl", []),
]
OPTIONAL = {"data/processed/contrast-eval/target.jsonl"}  # built in another copy of the project; scored when present

# kind -> guard config, the settings that point at the run's weights, other
# settings, and the validation set its thresholds are read on ("extnc": the
# contrast-free subset, as the stage 5b contrast-free controls).
KINDS = {
    "B": {"guard": "configs/guard/B.yaml", "weights": {"model": "model"}},
    "B-adv": {"guard": "configs/guard/B-adv2.yaml", "weights": {"model": "model"}},
    "B-adv2": {"guard": "configs/guard/B-adv2.yaml", "weights": {"model": "model"}},
    "D": {"guard": "configs/guard/D.yaml", "weights": {"adapter": "adapter"}},
    "D-noreq": {"guard": "configs/guard/D-noreq.yaml", "weights": {"adapter": "adapter"}},
    "D-mix": {"guard": "configs/guard/D-mix.yaml", "weights": {"adapter": "adapter"}},
    "B-nocontrast": {"guard": "configs/guard/B.yaml", "weights": {"model": "model"}, "val": "extnc"},
    "D-noreq-nocontrast": {"guard": "configs/guard/D-noreq.yaml", "weights": {"adapter": "adapter"}, "val": "extnc"},
    "Q-head-nocontrast": {"guard": "configs/guard/Q-head.yaml", "weights": {"adapter": "adapter", "head": "head.pt"},
                          "val": "extnc"},
    "A-decision-nocontrast": {"guard": "configs/guard/A-decision.yaml", "weights": {"model": "model"},
                              "set": {"prompt_mode": "no_request"}, "val": "extnc"},
}


def set_name(data: str) -> str:
    path = Path(data)
    return f"{path.parent.name}__{path.stem}"


def guard_config(kind: str, run: str, out: Path) -> Path:
    spec = KINDS[kind]
    config = yaml.safe_load(Path(spec["guard"]).read_text(encoding="utf-8"))
    settings = config["backend"]["settings"]
    for key, sub in spec["weights"].items():
        path = Path("runs") / run / sub
        if not path.exists():
            raise SystemExit(f"{path}: the weights of {run} are missing")
        settings[key] = path.as_posix()
    settings.update(spec.get("set", {}))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        f"# {spec['guard']} with the weights of runs/{run} (scripts/prof/chain.py, kind {kind})\n"
        + yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return out


def limited(data: str, n: int, root: Path) -> str:
    """A small copy of an evaluation file for smoke runs: n whole pairs and n unpaired rows per label."""
    rows = lib.read_jsonl(data)
    pair_of = lambda r: (r.get("meta") or {}).get("pair_id")  # noqa: E731
    keep_pairs, seen = [], {0: 0, 1: 0}
    for r in rows:
        if pair_of(r) is not None and pair_of(r) not in keep_pairs and len(keep_pairs) < n:
            keep_pairs.append(pair_of(r))
    chosen = []
    for r in rows:
        if pair_of(r) is not None:
            if pair_of(r) in keep_pairs:
                chosen.append(r)
        elif seen.get(r.get("label"), n) < n:
            seen[r["label"]] += 1
            chosen.append(r)
    path = Path(data)
    out = root / path.parent.name / path.name
    lib.write_jsonl(out, chosen)
    return out.as_posix()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=sorted(KINDS))
    parser.add_argument("--run", help="run folder name under runs/")
    parser.add_argument("--add-missing", action="store_true",
                        help="instead of one run: every finished chain (reports/<run>/chain.json) again, which "
                             "scores and reports only the sets it does not have yet (a set file that arrived later)")
    parser.add_argument("--reports-only", action="store_true")
    parser.add_argument("--force-reports", action="store_true")
    parser.add_argument("--limit", type=int, default=20 if lib.SMOKE else None,
                        help="score only this many rows per label of every set (smoke runs)")
    args = parser.parse_args(argv)
    if args.add_missing:
        failed = 0
        for done in sorted((lib.OUT / "reports").glob("*/chain.json")):
            record = json.loads(done.read_text(encoding="utf-8"))
            have = set(record.get("sets", []))
            want = {set_name(d) for d, _ in SETS if d not in OPTIONAL or Path(d).exists()}
            if record.get("smoke") != lib.SMOKE or want <= have:
                continue
            print(f"== {record['run']}: adding {sorted(want - have)}", flush=True)
            failed += main(["--kind", record["kind"], "--run", record["run"]])
        return 1 if failed else 0
    if not args.kind or not args.run:
        parser.error("--kind and --run are required (or --add-missing)")
    spec = KINDS[args.kind]
    run = args.run
    if lib.SMOKE and not run.startswith(lib.RUN_PREFIX):
        raise SystemExit(f"a smoke run scores short copies: it may only write into {lib.RUN_PREFIX}* run folders")
    preds_dir = Path("runs") / run / "preds"
    reports = lib.OUT / "reports" / run
    sets = [(data, extra) for data, extra in SETS if data not in OPTIONAL or Path(data).exists()]
    for data, _ in sets:
        lib.forbid_test(data)
    for data in OPTIONAL:
        if not Path(data).exists():
            print(f"{data}: not on this machine, left out", flush=True)
    if args.limit:
        if not lib.SMOKE:
            raise SystemExit("--limit is for smoke runs (PF_SMOKE=1): it would leave short prediction files "
                             "in a real run folder")
        root = lib.OUT / "data"
        sets = [(limited(data, args.limit, root), extra) for data, extra in sets]

    if not args.reports_only:
        config = guard_config(args.kind, run, lib.OUT / "guards" / f"{run}.yaml")
        for data, _ in sets:
            if (preds_dir / f"{set_name(data)}.jsonl").exists():
                continue
            lib.gpu_py("guard.batch", "--config", config, "--input", data, "--run-id", run)

    val_data, val_preds = sets[0][0], preds_dir / f"{set_name(sets[0][0])}.jsonl"
    if spec.get("val") == "extnc":  # thresholds on the contrast-free subset of the same predictions
        ids = {r["id"] for r in lib.read_jsonl(lib.EXTNC_VAL)}
        nc_rows = [r for r in lib.read_jsonl(val_data) if r["id"] in ids]
        nc_data = reports / "_extended-nocontrast" / "validation.jsonl"
        nc_preds = reports / "_extended-nocontrast__validation.preds.jsonl"
        lib.write_jsonl(nc_data, nc_rows)
        by_id = {p["id"]: p for p in lib.read_jsonl(val_preds)}
        lib.write_jsonl(nc_preds, [by_id[r["id"]] for r in nc_rows])
        threshold_args = ["--threshold-data", nc_data, "--threshold-preds", nc_preds]
    else:
        threshold_args = ["--threshold-data", val_data, "--threshold-preds", val_preds]

    failed = 0
    for data, extra in sets:
        name = set_name(data)
        out = reports / f"{name}.json"
        if out.exists() and not args.force_reports:
            continue
        preds = preds_dir / f"{name}.jsonl"
        if not preds.exists():
            print(f"{preds}: missing, no report", flush=True)
            failed += 1
            continue
        extra = list(extra)
        if args.limit and "--exclude-ids" in extra:  # the exclusion list may not meet a short copy
            at = extra.index("--exclude-ids")
            del extra[at:at + 2]
        try:  # the threshold set is scored with its own thresholds too (in-sample; says so in its args)
            lib.py("-m", "eval.score", "--data", data, "--preds", preds, "--out", out, *threshold_args, *extra)
        except Exception as error:  # one failed report does not stop the others
            print(f"{name}: report failed: {error}", flush=True)
            failed += 1
    # chain.json is the queue's "done" mark: only a chain with every report gets one.
    lib.write_json(reports / ("chain.failed.json" if failed else "chain.json"), {
        "run": run, "kind": args.kind, "guard_config": spec["guard"], "threshold_set": spec.get("val", "ext"),
        "sets": [set_name(d) for d, _ in sets], "failed_reports": failed, "git_commit": lib.git_commit(),
        "smoke": lib.SMOKE,
    })
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

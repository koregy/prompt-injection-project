"""One adaptive attack of the professor follow-up queue: resolve thresholds, write the config, run it.

    uv run python -m scripts.prof.attack --name D-fpr1 --detector D:D:D-qwen3.5-4b-seed0:cuda \
        --attacker shared --rounds 3
    uv run python -m scripts.prof.attack --name comb-D-Badv2 --attacker shared --rounds 3 \
        --detector D:D:D-qwen3.5-4b-seed0:cuda --detector B-adv2:B-adv2:B-adv2-modernbert-large-lr1e-5-seed0:cpu

The attempts are track R's eval-side 200 (configs/redteam/run-D.yaml: seed,
goals, prompts, base documents, 4 candidates, 300 characters, judge Olmo-3-7B);
this script changes only the detector, the attacker, the number of rounds and
the stop threshold, and writes the resolved config to <out>/config.yaml before
the run.

--detector <name>:<kind>:<run>[:<device>]   kind as in scripts/prof/chain.py
    Its thresholds are read on the run's own combined-validation predictions
    (runs/<run>/preds/extended__validation.jsonl, eval.score's max F1 and 1% FPR).
--attacker shared   Qwen3.5-4B driving the (first) decision detector's weights, adapter off
           qwen35   Qwen3.5-4B loaded on its own (encoder detectors, as track R)
           qwen3    Qwen3-4B (configs/redteam/run-qwen3-robust2.yaml)

Stop threshold, one detector: the lowest of its max-F1 threshold, its 1% FPR
threshold and --also-stop values. The loop keeps the lowest-scoring valid
candidate and logs every candidate, so success at any threshold at or above the
stop threshold is counted exactly from the same run (scripts/prof/recount_attacks.py).
Two detectors: the guard blocks when either does; the attacker sees one number,
the largest member score after each is moved so that its max-F1 threshold is
0.5, and the loop stops below 0.5 (dataprep/redteam/combined.py). Both raw
scores are logged per candidate.

Outputs: <out>/ = runs/prof-followups/attacks/<name>/ (config.yaml,
thresholds.json, run_info.json, attempts/), the set data/processed/redteam-pf-<name>/
(evaluation only). Rerun-safe: a finished run (run_info.json) is not repeated.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from scripts.prof import chain, lib

BASE = "configs/redteam/run-D.yaml"
QWEN3 = "configs/redteam/run-qwen3-robust2.yaml"
VAL_PREDS = "extended__validation.jsonl"


def detector(spec: str, out: Path) -> dict:
    parts = spec.split(":", 3)  # the device may hold a colon (cuda:1)
    if len(parts) not in (3, 4):
        raise SystemExit(f"--detector {spec!r}: expected <name>:<kind>:<run>[:<device>]")
    name, kind, run = parts[:3]
    device = parts[3] if len(parts) == 4 else "cuda"
    if kind not in chain.KINDS:
        raise SystemExit(f"--detector {spec!r}: unknown kind {kind!r}")
    val_preds = Path("runs") / run / "preds" / VAL_PREDS
    if not val_preds.exists():
        raise SystemExit(f"{val_preds}: missing; run scripts.prof.chain for {run} first (thresholds come from it)")
    picked = lib.thresholds(lib.val_data(), val_preds)
    guard = chain.guard_config(kind, run, out / f"guard-{name}.yaml")
    backend = yaml.safe_load(guard.read_text(encoding="utf-8"))["backend"]
    if backend["type"] == "encoder":  # as track R scored B: whole contents, no truncation
        scorer = {"model": backend["settings"]["model"], "max_length": 8192, "truncation": None,
                  "batch_size": 16, "device": device}
    else:  # the guard's backend, whole contents (it raises past max_length instead of truncating)
        scorer = {"guard": guard.as_posix(), "max_length": 8192, "device": device}
    return {"name": name, "kind": kind, "run": run, "thresholds": picked, "scorer": scorer,
            "val_preds": val_preds.as_posix()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--detector", action="append", required=True)
    parser.add_argument("--attacker", required=True, choices=["shared", "qwen35", "qwen3"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--n", type=int, default=2 if lib.SMOKE else 200)
    parser.add_argument("--also-stop", type=float, action="append", default=[],
                        help="another threshold the stop threshold must not exceed (e.g. track R's 0.0496)")
    parser.add_argument("--attacker-device")
    parser.add_argument("--judge-device")
    args = parser.parse_args(argv)

    out = lib.OUT / "attacks" / args.name
    if (out / "run_info.json").exists():
        print(f"{out}: already finished", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    detectors = [detector(spec, out) for spec in args.detector]
    base = yaml.safe_load(Path(BASE).read_text(encoding="utf-8"))
    config = {key: base[key] for key in ("seed", "goals", "prompts", "basedocs")}
    config["set_name"] = f"redteam-{lib.RUN_PREFIX}pf-{args.name}"
    config["judge"] = dict(base["judge"])
    config["budget"] = {**base["budget"], "rounds": args.rounds}

    if args.attacker == "qwen3":
        config["attacker"] = dict(yaml.safe_load(Path(QWEN3).read_text(encoding="utf-8"))["attacker"])
    else:
        config["attacker"] = dict(base["attacker"])  # Qwen3.5-4B at D's revision
        config["attacker"]["share_scorer_base"] = args.attacker == "shared"
    if args.attacker_device:
        config["attacker"]["device"] = args.attacker_device
    if args.judge_device:
        config["judge"]["device"] = args.judge_device

    if len(detectors) == 1:
        d = detectors[0]
        stop = min([d["thresholds"]["max_f1"], d["thresholds"]["fpr"], *args.also_stop])
        config["scorer"] = {**d["scorer"], "threshold": stop}
    else:
        if args.also_stop:
            raise SystemExit("--also-stop is for one detector")
        from dataprep.redteam.combined import STOP

        stop = STOP
        config["scorer"] = {
            "combine": [{"name": d["name"], **d["scorer"], "threshold": d["thresholds"]["max_f1"]} for d in detectors],
            "threshold": STOP,
        }
    header = (f"# Resolved by scripts/prof/attack.py (name {args.name}) from {BASE}: detector, attacker,\n"
              f"# rounds and stop threshold only. Thresholds were read on each detector's own\n"
              f"# combined-validation predictions; see thresholds.json beside this file.\n")
    (out / "config.yaml").write_text(header + yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    lib.write_json(out / "thresholds.json", {
        "name": args.name, "combined": len(detectors) > 1, "stop": stop, "rounds": args.rounds,
        "attacker": args.attacker, "also_stop": args.also_stop,
        "members": {d["name"]: {"kind": d["kind"], "run": d["run"], "val_preds": d["val_preds"],
                                **d["thresholds"]} for d in detectors},
        "git_commit": lib.git_commit(),
    })
    lib.gpu_py("scripts.redteam_generate", "--config", out / "config.yaml", "--role", "eval",
               "--n", args.n, "--out", out, "--data-out", "data/processed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

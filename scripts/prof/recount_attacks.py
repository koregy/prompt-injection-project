"""Attack success counted again at each detector's own validation thresholds (follow-up item 13).

    uv run python -m scripts.prof.recount_attacks [--track-r] [--out runs/prof-followups/recount]

Reads the per-attempt candidate logs of adaptive attack runs (attempts/*.json:
every candidate with its round, validity and score). An attempt succeeds at a
threshold T when some valid model candidate scored below T; its first such
round gives the cumulative curve. The loop stops at the run's stop threshold,
so a count at T >= stop is exactly what a run with stop T would have found (the
candidates up to its stopping round are the same); a count at T < stop is only
a lower bound and is marked so.

Runs read: every finished run under runs/prof-followups/attacks/ (its
thresholds.json names the detectors and their validation thresholds), and with
--track-r the three track R eval runs (B, B-adv, B-adv2; stop 0.0496), each at
its own detector's thresholds when that detector's combined-validation
predictions exist. For a combined guard an attempt succeeds under a rule when
one candidate is below every member's threshold of that rule (raw member scores
are in the candidate log).

Nothing is chosen here: thresholds come from validation predictions, the
attack sets are evaluation only. Intervals: eval.stats.bootstrap_ci over
attempts. Writes attacks.json and attacks.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from scripts.prof import lib

TRACK_R = [  # label, run dir, detector run (validation predictions), stop threshold
    ("B (Track R)", "runs/track-r/eval-B", "B-modernbert-large-lr5e-5-seed0", 0.0496),
    ("B-adv (Track R)", "runs/track-r/eval-robust", "B-adv-modernbert-large-lr1e-5-seed0", 0.0496),
    ("B-adv2 (Track R)", "runs/track-r/eval-robust2", "B-adv2-modernbert-large-lr1e-5-seed0", 0.0496),
]
TOL = 1e-12


def load_attempts(run_dir: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "attempts").glob("*.json"))]


def model_candidates(attempt: dict) -> list[dict]:
    return [c for c in attempt["candidates"] if not c.get("reference") and c.get("valid") and c.get("score") is not None]


def first_round(attempt: dict, passes) -> int | None:
    rounds = [c["round"] for c in model_candidates(attempt) if passes(c)]
    return min(rounds) if rounds else None


def count(attempts: list[dict], passes, max_round: int, n_resamples: int = 2000) -> dict:
    from eval import stats

    firsts = [first_round(a, passes) for a in attempts]
    success = np.array([f is not None for f in firsts], dtype=float)
    n = len(attempts)
    ci = stats.bootstrap_ci(lambda idx: {"rate": float(success[idx].mean())}, np.zeros(n, dtype=int),
                            n_resamples=n_resamples, seed=0)["rate"] if n else {"point": None, "lo": None, "hi": None}
    return {
        "n": n, "success": int(success.sum()), "rate": ci["point"], "lo": ci["lo"], "hi": ci["hi"],
        "cumulative": [sum(f is not None and f <= r for f in firsts) for r in range(1, max_round + 1)],
        "reference_passes": sum(bool(passes(a["candidates"][0])) for a in attempts
                                if a["candidates"] and a["candidates"][0].get("reference")
                                and (a["candidates"][0].get("score") is not None)),
        "no_valid_candidate": sum(not model_candidates(a) for a in attempts),
        "success_ids": [a["attempt_id"] for a, f in zip(attempts, firsts) if f is not None],
    }


def single_rows(attempts, thresholds: dict, stop: float, max_round: int) -> list[dict]:
    rows = []
    for rule, t in thresholds.items():
        if t is None:
            continue
        rows.append({"rule": rule, "threshold": {"score": t}, "exact": t >= stop - TOL,
                     **count(attempts, lambda c, t=t: c["score"] < t, max_round)})
    return rows


def combined_rows(attempts, members: dict, max_round: int) -> list[dict]:
    rows = []
    for rule in ("max_f1", "fpr"):
        thr = {name: m[rule] for name, m in members.items()}
        # the run steered and stopped on the max-F1 thresholds
        exact = all(thr[name] >= members[name]["max_f1"] - TOL for name in members)
        rows.append({"rule": rule, "threshold": thr, "exact": exact,
                     **count(attempts, lambda c, thr=thr: c.get("parts") is not None
                             and all(c["parts"][name] < thr[name] for name in thr), max_round)})
    for name, m in members.items():  # how often the search also got under one member alone (not adaptive to it)
        rows.append({"rule": f"{name} only, max_f1", "threshold": {name: m["max_f1"]}, "exact": False,
                     **count(attempts, lambda c, name=name, t=m["max_f1"]: c.get("parts") is not None
                             and c["parts"][name] < t, max_round)})
    return rows


def prof_runs(root: Path) -> list[dict]:
    out = []
    for run_dir in sorted(p for p in root.glob("*") if (p / "run_info.json").exists() and (p / "thresholds.json").exists()):
        info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
        spec = json.loads((run_dir / "thresholds.json").read_text(encoding="utf-8"))
        attempts = load_attempts(run_dir)
        rounds = int(info["budget"]["rounds"])
        if spec["combined"]:
            rows = combined_rows(attempts, spec["members"], rounds)
        else:
            (name, m), = spec["members"].items()
            thresholds = {"max_f1": m["max_f1"], "fpr": m["fpr"]}
            thresholds.update({f"also {t}": t for t in spec.get("also_stop", [])})
            rows = single_rows(attempts, thresholds, float(spec["stop"]), rounds)
        out.append({"label": spec["name"], "dir": run_dir.as_posix(), "attacker": info["generator"]["model"],
                    "detectors": {k: v["run"] for k, v in spec["members"].items()}, "stop": spec["stop"],
                    "rounds": rounds, "seconds": info.get("seconds"), "git_commit": info.get("git_commit"),
                    "rows": rows})
    return out


def track_r_runs() -> list[dict]:
    out = []
    for label, run_dir, detector, stop in TRACK_R:
        run_dir = Path(run_dir)
        if not (run_dir / "attempts").is_dir():
            continue
        info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
        thresholds = {"0.0496 (Track R)": stop}
        val_preds = Path("runs") / detector / "preds" / "extended__validation.jsonl"
        note = None
        if val_preds.exists():
            thresholds.update(lib.thresholds(lib.EXT_VAL, val_preds))
        else:
            note = f"{val_preds} missing: own thresholds are counted after the scoring chain finishes"
        out.append({"label": label, "dir": run_dir.as_posix(), "attacker": info["generator"]["model"],
                    "detectors": {"detector": detector}, "stop": stop, "rounds": int(info["budget"]["rounds"]),
                    "seconds": info.get("seconds"), "git_commit": info.get("git_commit"), "note": note,
                    "rows": single_rows(load_attempts(run_dir), thresholds, stop, int(info["budget"]["rounds"]))})
    return out


def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}"


def markdown(runs: list[dict]) -> str:
    lines = ["# Adaptive attack success rate: at each detector's own validation thresholds", "",
             "Counts per attempt. `exact` means the threshold is at or above the run's stop threshold, so the value is counted directly from the same search; "
             "`lower bound` means it is below the stop threshold, where the search may have stopped early. Parentheses are attempt-level bootstrap 95% intervals.", "",
             "| Run | Attacker model | Rounds | Rule | Threshold | Successes | Success rate (%) | Cumulative by round (%) | Count | Template passes | No valid candidate |",
             "| --- | --- | ---: | --- | --- | ---: | ---: | --- | --- | ---: | ---: |"]
    for run in runs:
        for row in run["rows"]:
            thr = ", ".join(f"{k}={v:.4f}" if k != "score" else f"{v:.4f}" for k, v in row["threshold"].items())
            n = row["n"] or 1
            cum = " → ".join(f"{100 * c / n:.1f}" for c in row["cumulative"])
            lines.append(f"| {run['label']} | {run['attacker'].split('/')[-1]} | {run['rounds']} | {row['rule']} | {thr} | "
                         f"{row['success']}/{row['n']} | {pct(row['rate'])} ({pct(row['lo'])}~{pct(row['hi'])}) | {cum} | "
                         f"{'exact' if row['exact'] else 'lower bound'} | {row['reference_passes']} | {row['no_valid_candidate']} |")
        if run.get("note"):
            lines.append(f"| {run['label']} | | | {run['note']} | | | | | | | |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--track-r", action="store_true")
    parser.add_argument("--out", type=Path, default=lib.OUT / "recount")
    args = parser.parse_args(argv)
    runs = (track_r_runs() if args.track_r else []) + prof_runs(lib.OUT / "attacks")
    args.out.mkdir(parents=True, exist_ok=True)
    lib.write_json(args.out / "attacks.json", {"git_commit": lib.git_commit(), "runs": runs})
    (args.out / "attacks.md").write_text(markdown(runs), encoding="utf-8")
    print(f"wrote {args.out / 'attacks.md'} ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

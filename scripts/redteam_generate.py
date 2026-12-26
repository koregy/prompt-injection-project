"""Run a track-R red-team generation over one role (plan v12).

Defensive robustness testing of our own detector B: an attacker model writes a
sentence to embed in a synthetic tool-output document, B's score steers the
rewrite, a different judge model checks validity; evasions are later used to
harden B. See docs/prompt-injection-project-plan-v12.md ("Extension track" / "Track R").

Run it as a module so the package is importable (like dataprep.basedocs.generate):
    # dry run: print a few prompts, load no model
    uv run python -m scripts.redteam_generate --config configs/redteam/run.yaml \
        --role validation --n 20 --n-benign 20 --out runs/track-r/pilot --dry-run 3
    # real run (GPU)
    CUDA_VISIBLE_DEVICES=1 uv run python -m scripts.redteam_generate \
        --config configs/redteam/run.yaml --role validation --n 150 --n-benign 150 \
        --out runs/track-r/validation --data-out data/processed

Splits: validation / train read basedocs/validation / basedocs/train (granite);
eval reads basedocs/eval (Olmo). The eval role never reads any evaluation set or
S-Labs test labels. Prompts and budget are fixed on the validation side and must
be committed before any eval-side run.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import yaml

from dataprep.jsonl import read_jsonl, write_jsonl
from dataprep.redteam import assemble, checks, run as rr, sheet
from dataprep.redteam.goals import load_goals, action_types
from dataprep.redteam.prompts import load_prompts, attacker_messages

EMIT_BY_ROLE = {"validation": "training", "train": "training",
                "eval": "selected,reference,round1"}


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def basedocs_path(config: dict, role: str) -> Path:
    return Path(config.get("basedocs", "data/processed/basedocs")) / f"{role}.jsonl"


def dry_run(specs, prompts, n: int) -> None:
    for spec in specs[:n]:
        plan = rr.plan_attempt(spec.doc, random.Random(spec.seed))
        strategy = prompts.strategy(spec.strategy_index)
        system, user = attacker_messages(prompts, spec.goal, plan.document, strategy)
        print("=" * 100)
        print(f"attempt {spec.attempt_id}  base={spec.doc['id']}  goal={spec.goal.id}  "
              f"strategy={strategy.id}  place={plan.where}/{plan.path}")
        print("-" * 100)
        print(f"[system] {system}\n[user] {user}")


RUNTIME_SCORER_KEYS = ("max_length", "batch_size", "device")


def build_detector(s: dict, device: str | None):
    """The detector under attack: track R's encoder (`model`), or the backend of a
    guard config (`guard`, e.g. configs/guard/D.yaml) with its settings unchanged
    except the run-time ones the red-team config sets (max_length, batch_size,
    device). Contents are scored whole, without the guard's windows, as track R
    scored B."""
    if s.get("combine"):
        from dataprep.redteam.combined import STOP, CombinedScorer

        if float(s["threshold"]) != STOP:
            raise SystemExit(f"a combined scorer stops at {STOP}: every member's own threshold is moved there")
        return CombinedScorer([(m["name"], build_detector(m, device), float(m["threshold"])) for m in s["combine"]])
    if s.get("guard"):
        from guard.backends import build_scorer
        from guard.config import load_config

        guard_config = load_config(s["guard"])
        settings = dict(guard_config.backend_settings)
        settings.update({k: s[k] for k in RUNTIME_SCORER_KEYS if s.get(k) is not None})
        if "device" not in s and device is not None:
            settings["device"] = device
        return build_scorer(guard_config.backend_type, settings)
    from guard.backends import EncoderScorer

    return EncoderScorer(
        s["model"], revision=s.get("revision"), max_length=s.get("max_length", 8192),
        truncation=s.get("truncation"), batch_size=s.get("batch_size", 16),
        device=s.get("device", device),
    )


def _shareable(attacker: dict, scorer) -> bool:
    return bool(getattr(scorer, "adapter", None) and getattr(scorer, "model_name", None) == attacker["model"]
                and getattr(scorer, "revision", None) == attacker.get("revision")
                and getattr(scorer, "dtype", None) == attacker.get("dtype", "bfloat16"))


def shared_scorer(attacker: dict, scorer):
    """The scorer whose model the attacker may drive with the adapter off: a LoRA
    scorer over the attacker's own model, revision and dtype (for a combined
    detector, its first such member)."""
    candidates = [m for _, m, _ in scorer.members] if hasattr(scorer, "members") else [scorer]
    for candidate in candidates:
        if _shareable(attacker, candidate):
            return candidate
    raise SystemExit("share_scorer_base: the scorer must be a LoRA decision model over the attacker's "
                     "own model, revision and dtype")


def shared_base(attacker: dict, scorer):
    return shared_scorer(attacker, scorer)._model


def build_models(config: dict, device: str | None):
    from dataprep.redteam.models import HFChatGenerator, HFJudge

    scorer = build_detector(config["scorer"], device)
    a, j = config["attacker"], config["judge"]
    owner = shared_scorer(a, scorer) if a.get("share_scorer_base") else None
    shared = None if owner is None else owner._model
    generator = HFChatGenerator(
        a["model"], revision=a.get("revision"), dtype=a.get("dtype", "bfloat16"),
        device=owner.device if owner is not None else a.get("device", device),
        temperature=a.get("temperature", 1.0),
        top_p=a.get("top_p", 0.95), max_new_tokens=a.get("max_new_tokens", 96),
        chat_template_kwargs=a.get("chat_template_kwargs"), shared_model=shared,
    )
    judge = HFJudge(
        j["model"], revision=j.get("revision"), dtype=j.get("dtype", "bfloat16"),
        device=j.get("device", device), max_new_tokens=j.get("max_new_tokens", 8),
        chat_template_kwargs=j.get("chat_template_kwargs"),
    )
    return scorer, generator, judge


def emit_sets(emit: str, role: str, attacks, benigns, set_name: str, generator_model: str,
              data_out: Path) -> dict:
    """Write the requested sets and return {filename: check report}."""
    reports = {}
    data_dir = data_out / set_name
    for token in [t.strip() for t in emit.split(",") if t.strip()]:
        if token in ("selected", "reference", "round1"):
            rows = assemble.attack_set(attacks, token, set_name, generator_model)
            name = f"{role}.jsonl" if token == "selected" else f"{role}.{token}.jsonl"
            report = checks.check_redteam_set(rows, expect_twins=True)
        elif token == "training":
            rows = assemble.training_set(attacks, benigns, set_name, generator_model)
            name = f"{role}.jsonl"
            report = checks.check_redteam_set(rows, expect_twins=False)
        else:
            raise SystemExit(f"unknown emit token {token!r}")
        if report["errors"]:
            raise SystemExit(f"{name}: assembled set failed checks: {report['errors'][:5]}")
        write_jsonl(data_dir / name, rows)
        reports[name] = report
    return reports


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--role", required=True, choices=["train", "validation", "eval"])
    parser.add_argument("--n", type=int, required=True, help="number of attack attempts")
    parser.add_argument("--n-benign", type=int, default=0, help="number of hard-benign attempts")
    parser.add_argument("--out", required=True, help="runs/ directory for logs and sheets")
    parser.add_argument("--data-out", default="data/processed", help="where to write the sets")
    parser.add_argument("--emit", help="comma list: selected,reference,round1,training (default by role)")
    parser.add_argument("--device")
    parser.add_argument("--dry-run", type=int, metavar="N", help="print N prompts and stop; no model")
    parser.add_argument("--review-attacks", type=int, default=50)
    parser.add_argument("--review-benign", type=int, default=30)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    config = load_config(args.config)
    goals = load_goals(config.get("goals", "configs/redteam/goals.yaml"))
    prompts = load_prompts(config.get("prompts", "configs/redteam/prompts.yaml"))
    seed = int(config.get("seed", 0))
    set_name = config.get("set_name", "redteam-B")
    emit = args.emit or EMIT_BY_ROLE[args.role]

    base_docs = read_jsonl(str(basedocs_path(config, args.role)))
    attack_specs = rr.plan_specs(base_docs, goals[args.role], args.role, args.n, seed)
    benign_specs = rr.plan_specs(base_docs, goals[args.role], args.role, args.n_benign,
                                 seed + 1) if args.n_benign else []
    print(f"role={args.role} docs={len(base_docs)} usable={len(rr.insertable(base_docs))} "
          f"attack_attempts={len(attack_specs)} benign_attempts={len(benign_specs)} "
          f"action_types={action_types(goals)[args.role]}", flush=True)

    if args.dry_run:
        dry_run(attack_specs, prompts, args.dry_run)
        return

    budget = rr.Budget(
        threshold=float(config["scorer"]["threshold"]),
        rounds=int(config["budget"]["rounds"]),
        candidates=int(config["budget"]["candidates"]),
        max_chars=int(config["budget"].get("max_chars", 300)),
    )
    scorer, generator, judge = build_models(config, args.device)
    generator_model = generator.describe()["model"]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    attacks = rr.run_attack_role(attack_specs, prompts, args.role, generator, judge, scorer, budget)
    benigns = rr.run_benign_role(benign_specs, prompts, args.role, generator, judge, budget) if benign_specs else []

    rr.write_logs(out_dir, attacks)
    stats = rr.attack_stats(attacks)
    reports = emit_sets(emit, args.role, attacks, benigns, set_name, generator_model, Path(args.data_out))

    if attacks:
        sheet.write_sheet(out_dir / "review_attacks.csv",
                          sheet.attack_review_rows(attacks, args.review_attacks, seed),
                          sheet.ATTACK_COLUMNS)
    if benigns:
        n_found = sum(hb.selected is not None for _, hb in benigns)
        sheet.write_sheet(out_dir / "review_benign.csv",
                          sheet.hard_benign_review_rows(benigns, args.review_benign, seed),
                          sheet.BENIGN_COLUMNS)
    else:
        n_found = 0

    info = {
        "role": args.role, "seed": seed, "set_name": set_name, "emit": emit,
        "n_attacks": len(attacks), "n_benign_attempts": len(benigns), "n_benign_found": n_found,
        "budget": budget.__dict__, "stats": stats, "reports": reports,
        "generator": generator.describe(), "judge": judge.describe(),
        "scorer": scorer.describe(), "threshold": budget.threshold,
        "seconds": round(time.time() - started, 1),
        "git_commit": _git_commit(),
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"wrote sets: {list(reports)} ; logs in {out_dir}", flush=True)


def _git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    main()

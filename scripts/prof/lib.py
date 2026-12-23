"""Shared helpers of the professor follow-up queue (scripts/prof).

Everything here is glue: paths, the smoke-run switch, threshold lookup through
eval.score (so a threshold is the one a report would show), subprocess calls.

Smoke runs (PF_SMOKE=1): outputs go under runs/prof-followups/_smoke, new run
folders get the prefix `pfsmoke-`, and callers cut their work down (2 attempts,
a few training rows, a few rows per evaluation set). The code path is the same.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SMOKE = os.environ.get("PF_SMOKE") == "1"
OUT = Path("runs/prof-followups/_smoke" if SMOKE else "runs/prof-followups")
RUN_PREFIX = "pfsmoke-" if SMOKE else ""
EXT_VAL = "data/processed/extended/validation.jsonl"
EXTNC_VAL = "data/processed/extended-nocontrast/validation.jsonl"


def val_data() -> str:
    """The combined validation set thresholds are read on (its short copy in a smoke run)."""
    return (OUT / "data" / "extended" / "validation.jsonl").as_posix() if SMOKE else EXT_VAL


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def forbid_test(*paths) -> None:
    """The S-Labs test split is never read here (CLAUDE.md data rule 1)."""
    for path in paths:
        text = str(path).replace("\\", "/").lower()
        if "s-labs/test" in text or "s-labs__test" in text or "test.labels" in text:
            raise SystemExit(f"{path}: the S-Labs test split is not scored or read by the follow-up queue")


def thresholds(data_path, preds_path, target_fpr: float = 0.01) -> dict:
    """{"max_f1": t, "fpr": t} chosen on a validation set, exactly as eval.score picks them."""
    from eval import io
    from eval.score import pick_thresholds

    forbid_test(data_path, preds_path)
    picked, _ = pick_thresholds(io.load_scored_set(data_path, preds_path), target_fpr)
    return {"max_f1": float(picked["max_f1"]), "fpr": float(picked["fpr"])}


def run(cmd: list[str], **kwargs) -> None:
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def py(*args) -> None:
    run([sys.executable, *args])


def gpu_py(module: str, *args) -> None:
    """A GPU module under the queue's memory cap (scripts/prof/capped.py)."""
    run([sys.executable, "-m", "scripts.prof.capped", module, *args])


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"

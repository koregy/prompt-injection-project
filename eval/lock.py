"""Test lock for the S-Labs test set (plan rule 9, CLAUDE.md data rule 1).

A locked set is scored once per frozen config. Every scoring appends a line to
``eval/test_scoring_log.jsonl`` *before* the labels are read. There is no
override: to score again, a human has to edit the log file deliberately (and
the edit shows up in git history).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import io

LOG_PATH = Path(__file__).with_name("test_scoring_log.jsonl")
LOCKED_SET = ("s-labs", "test")  # data/processed/s-labs/test.jsonl
# The converted S-Labs files use "slabs-test-" (dataprep.slabs.make_id). The older
# spelling "s-labs-test-" is kept so that either one locks.
LOCKED_ID_PREFIX = ("slabs-test-", "s-labs-test-")

HUMAN_ONLY = (
    "There is no override flag. If this scoring really must be repeated, a human "
    "has to edit the log file deliberately and commit that change."
)


class LockError(RuntimeError):
    """Scoring a locked set was refused."""


def set_name(data_path) -> str:
    """``<set>/<split>`` from ``data/processed/<set>/<split>.jsonl``."""
    path = Path(data_path).resolve()
    return f"{path.parent.name}/{path.stem}"


def labels_path_for(data_path) -> Path:
    """Label file of a set whose samples carry no label: ``<split>.labels.jsonl``."""
    path = Path(data_path)
    return path.with_name(path.stem + ".labels.jsonl")


def is_locked(data_path, records: list[dict], inline_labels: bool) -> bool:
    """True if scoring this data must go through the test lock.

    Any one of these is enough: the samples carry no labels (labels live in a
    separate file, the layout reserved for S-Labs test), the path is
    ``.../s-labs/test.jsonl``, or an id starts with ``slabs-test-`` (or ``s-labs-test-``). The last
    two catch a labelled copy of the test set.
    """
    path = Path(data_path).resolve()
    return (
        not inline_labels
        or (path.parent.name, path.stem) == LOCKED_SET
        or any(r["id"].startswith(LOCKED_ID_PREFIX) for r in records)
    )


def load_frozen_config(path) -> tuple[dict, str]:
    """Return ``(config, sha256)``; refuse unless the config has ``frozen: true``."""
    try:
        with open(path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise LockError(f"{path}: not valid YAML ({e})") from None
    if not isinstance(config, dict) or config.get("frozen") is not True:
        raise LockError(
            f"{path}: the config must contain 'frozen: true'. Freeze the configuration "
            "(model, checkpoint, threshold source) before scoring the test set."
        )
    return config, io.sha256_file(path)


def read_log(log_path) -> list[dict]:
    log_path = Path(log_path)
    if not log_path.exists():
        return []
    with open(log_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check(data_set: str, frozen_config_path, prediction_hash: str, log_path=None) -> str:
    """Refuse unless this scoring is allowed; return the config hash.

    Refuses when no frozen config is given, when the config is not frozen, or
    when the log already holds a scoring with the same config hash or the same
    prediction hash. Writes nothing.
    """
    log_path = Path(log_path or LOG_PATH)
    if frozen_config_path is None:
        raise LockError(
            f"'{data_set}' is a locked test set: scoring it requires "
            "--frozen-config <path> pointing to a YAML config with 'frozen: true'."
        )
    _, config_hash = load_frozen_config(frozen_config_path)
    for entry in read_log(log_path):
        for field, value in (("config_hash", config_hash), ("prediction_hash", prediction_hash)):
            if entry.get(field) == value:
                raise LockError(
                    f"refusing to score '{data_set}': a scoring with the same {field} "
                    f"({value[:12]}...) was already logged at {entry.get('time')} in {log_path}. "
                    "The test set is scored once per frozen config. " + HUMAN_ONLY
                )
    return config_hash


def record(entry: dict, log_path=None) -> dict:
    """Append one scoring to the log. Call after ``check`` and before reading test labels."""
    entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}
    with open(Path(log_path or LOG_PATH), "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry

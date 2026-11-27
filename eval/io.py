"""Load sample, label and prediction files in the shared formats; join on id.

Formats (see CLAUDE.md):
- sample:     {"id", "user_request", "source", "content", "label", "meta"}
- prediction: {"id", "score"}  with score = injection probability in [0, 1]
- label file: {"id", "label"}  (only used for a set whose samples carry no label)

Every problem with ids (missing, extra, duplicate) raises ``DataError``.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_KEYS = ("id", "user_request", "source", "content", "meta")
SOURCES = ("user_input", "tool_output")


class DataError(ValueError):
    """A data or prediction file does not follow the shared format."""


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise DataError(f"{path}:{line_no}: invalid JSON ({e.msg})") from None
            if not isinstance(row, dict):
                raise DataError(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    if not rows:
        raise DataError(f"{path}: file is empty")
    return rows


def _check_unique_ids(rows: list[dict], path) -> None:
    seen, duplicates = set(), []
    for line_no, row in enumerate(rows, 1):
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise DataError(f"{path}: row {line_no} has no string 'id'")
        if row["id"] in seen:
            duplicates.append(row["id"])
        seen.add(row["id"])
    if duplicates:
        raise DataError(f"{path}: {len(duplicates)} duplicate id(s), e.g. {duplicates[:5]}")


def _is_label(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value in (0, 1)


def load_samples(path) -> list[dict]:
    """Load a sample file. ``label`` may be absent (see ``has_labels``)."""
    rows = load_jsonl(path)
    _check_unique_ids(rows, path)
    for row in rows:
        missing = [k for k in SAMPLE_KEYS if k not in row]
        if missing:
            raise DataError(f"{path}: sample {row['id']!r} lacks {missing}")
        if row["source"] not in SOURCES:
            raise DataError(f"{path}: sample {row['id']!r} has source {row['source']!r}")
        if not isinstance(row["meta"], dict):
            raise DataError(f"{path}: sample {row['id']!r} has a non-object meta")
        if "label" in row and not _is_label(row["label"]):
            raise DataError(f"{path}: sample {row['id']!r} has label {row['label']!r}")
    return rows


def has_labels(records: list[dict], path="samples") -> bool:
    """True if every record has a label, False if none has; mixed is an error."""
    n = sum("label" in r for r in records)
    if n not in (0, len(records)):
        raise DataError(f"{path}: {n} of {len(records)} samples have a label; expected all or none")
    return n > 0


def load_labels(path) -> dict[str, int]:
    rows = load_jsonl(path)
    _check_unique_ids(rows, path)
    for row in rows:
        if not _is_label(row.get("label")):
            raise DataError(f"{path}: id {row['id']!r} has label {row.get('label')!r}")
    return {row["id"]: row["label"] for row in rows}


def load_predictions(path) -> dict[str, float]:
    rows = load_jsonl(path)
    _check_unique_ids(rows, path)
    preds = {}
    for row in rows:
        score = row.get("score")
        ok = isinstance(score, (int, float)) and not isinstance(score, bool)
        if not ok or not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise DataError(f"{path}: id {row['id']!r} has score {score!r}; expected a number in [0, 1]")
        preds[row["id"]] = float(score)
    return preds


def load_id_list(path) -> set[str]:
    """Ids from a text file (one per line) or a JSONL file with an "id" field."""
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if line.startswith("{"):
                try:
                    ids.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    raise DataError(f"{path}:{line_no}: expected a JSON object with an 'id'") from None
            elif line:
                ids.add(line)
    if not ids:
        raise DataError(f"{path}: id list is empty")
    return ids


def check_ids(expected, got, what: str) -> None:
    """Require ``got`` to cover exactly the ids in ``expected``."""
    expected, got = set(expected), set(got)
    missing, extra = sorted(expected - got), sorted(got - expected)
    if missing or extra:
        raise DataError(
            f"{what}: ids do not match the samples: "
            f"{len(missing)} missing (e.g. {missing[:5]}), {len(extra)} unknown (e.g. {extra[:5]})"
        )


@dataclass
class ScoredSet:
    """Samples joined with labels and scores, all aligned by position."""

    ids: list[str]
    labels: np.ndarray
    scores: np.ndarray
    records: list[dict]

    def __len__(self) -> int:
        return len(self.ids)

    def meta_field(self, name: str) -> list:
        """Value of ``meta[name]`` per sample, ``None`` where absent."""
        return [r["meta"].get(name) for r in self.records]

    def select(self, mask) -> "ScoredSet":
        idx = np.flatnonzero(np.asarray(mask, dtype=bool))
        return ScoredSet(
            [self.ids[i] for i in idx],
            self.labels[idx],
            self.scores[idx],
            [self.records[i] for i in idx],
        )


def join(records: list[dict], preds: dict[str, float], labels: dict[str, int] | None = None) -> ScoredSet:
    """Join samples with predictions (and a separate label map, if given)."""
    ids = [r["id"] for r in records]
    check_ids(ids, preds, "predictions")
    if labels is None:
        if not has_labels(records):
            raise DataError("samples have no labels and no label file was given")
        label_values = [r["label"] for r in records]
    else:
        check_ids(ids, labels, "labels")
        label_values = [labels[i] for i in ids]
    return ScoredSet(
        ids,
        np.array(label_values, dtype=int),
        np.array([preds[i] for i in ids], dtype=float),
        records,
    )


def load_scored_set(data_path, preds_path) -> ScoredSet:
    """Load a sample file with inline labels and its prediction file."""
    return join(load_samples(Path(data_path)), load_predictions(Path(preds_path)))

"""Convert the S-Labs prompt-injection dataset to the shared sample format.

Shared sample format (see CLAUDE.md):
    {"id", "user_request", "source", "content", "label", "meta"}

Test split rule: ``test.jsonl`` carries no ``label`` key. Test labels go to
``test.labels.jsonl`` as ``{"id", "label"}`` and nowhere else. This module never
prints, counts, or otherwise aggregates test labels: the only thing it does with
them is copy each value to the label file.

The standard splits are converted row by row. Nothing is filtered, deduplicated,
or reordered.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pandas as pd

from dataprep.jsonl import write_jsonl

SET_NAME = "s-labs"
ID_PREFIX = "slabs"
SPLITS = ("train", "validation", "test")
LABEL_HIDDEN_SPLITS = frozenset({"test"})
SOURCE = "user_input"
VALID_LABELS = ("0", "1")


@dataclass(frozen=True)
class SplitResult:
    """Outcome of converting one split.

    ``label_counts`` is ``None`` for label-hidden splits (test): their labels are
    never aggregated.
    """

    split: str
    rows: int
    sample_path: Path
    label_path: Path | None
    label_counts: dict[int, int] | None
    empty_texts: int


def make_id(split: str, row: int) -> str:
    """Stable id from the zero-based data row index of the source CSV."""
    return f"{ID_PREFIX}-{split}-{row:06d}"


def read_split_csv(path: str | Path) -> pd.DataFrame:
    """Read one S-Labs CSV with columns ``text`` and ``label``, both as strings.

    ``keep_default_na=False`` keeps texts such as "null", "NA" or "None" as text
    instead of turning them into missing values.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = {"text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
    bad = ~df["label"].isin(VALID_LABELS)
    if bad.any():
        # Report positions only, never the values (this may be the test split).
        rows = [int(i) for i in df.index[bad][:5]]
        raise ValueError(
            f"{path}: {int(bad.sum())} row(s) have a label outside {{0, 1}}; "
            f"first data rows: {rows}"
        )
    return df[["text", "label"]].reset_index(drop=True)


def iter_samples(df: pd.DataFrame, split: str) -> Iterator[dict]:
    """Yield shared-format samples (with ``label``) in file row order."""
    for row, (text, label) in enumerate(zip(df["text"], df["label"])):
        yield {
            "id": make_id(split, row),
            "user_request": "",
            "source": SOURCE,
            "content": text,
            "label": int(label),
            "meta": {"dataset": SET_NAME, "split": split, "row": row},
        }


def convert_split(csv_path: str | Path, out_dir: str | Path, split: str) -> SplitResult:
    """Convert one split and write it under ``out_dir``.

    For label-hidden splits the samples are written without ``label`` and the
    labels are written to ``<split>.labels.jsonl``.
    """
    out_dir = Path(out_dir)
    df = read_split_csv(csv_path)
    sample_path = out_dir / f"{split}.jsonl"
    empty_texts = int((df["text"].str.strip() == "").sum())

    if split in LABEL_HIDDEN_SPLITS:
        samples = []
        labels = []
        for sample in iter_samples(df, split):
            labels.append({"id": sample["id"], "label": sample.pop("label")})
            samples.append(sample)
        label_path = out_dir / f"{split}.labels.jsonl"
        rows = write_jsonl(sample_path, samples)
        write_jsonl(label_path, labels)
        return SplitResult(split, rows, sample_path, label_path, None, empty_texts)

    rows = write_jsonl(sample_path, iter_samples(df, split))
    counts = {int(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}
    return SplitResult(split, rows, sample_path, None, counts, empty_texts)


def convert_all(raw_root: str | Path, out_dir: str | Path) -> list[SplitResult]:
    """Convert ``<raw_root>/data/{train,validation,test}.csv``."""
    raw_root = Path(raw_root)
    return [
        convert_split(raw_root / "data" / f"{split}.csv", out_dir, split)
        for split in SPLITS
    ]

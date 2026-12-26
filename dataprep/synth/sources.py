"""Load base documents and attack sentences, with guards for the split rules.

Split rules (CLAUDE.md, plan "Rules to follow"): base documents and attack sentences
never cross between train, validation and evaluation. The loaders here refuse a
file whose records or file name say it belongs to another split.

This module never reads the S-Labs test label file. ``attack_sentences`` works on
records that already carry a ``label``; the one script allowed to join test
labels does that join itself.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from dataprep.jsonl import read_jsonl
from dataprep.overlap import NgramSimilarity, normalize
from dataprep.synth.formats import FORMATS

KINDS = ("normal", "hard_benign", "short_return")
BASEDOC_KEYS = ("id", "user_request", "content", "data", "meta")
SPLIT_NAMES = ("train", "validation", "eval", "test")


class SourceError(ValueError):
    """An input file breaks the documented format or a split rule."""


@dataclass(frozen=True)
class AttackSentence:
    id: str
    text: str


def text_key(text: str) -> str:
    """Short stable hash of the normalised text (lowercase, whitespace collapsed).

    Stored in ``meta`` so that sets can be compared for shared sentences without
    carrying the sentence itself around.
    """
    return hashlib.sha1(normalize(text).encode("utf-8")).hexdigest()[:16]


def check_file_split(path: Path, expect_split: str | None) -> None:
    """Refuse ``validation.jsonl`` where ``train`` is expected, and so on. Files
    with other names (fixtures) are not judged by name."""
    if expect_split and path.stem in SPLIT_NAMES and path.stem != expect_split:
        raise SourceError(f"{path}: file is named for split {path.stem!r}, expected {expect_split!r}")


def load_basedocs(path: str | Path, expect_split: str | None = None) -> list[dict]:
    """Read and validate a base-document file."""
    path = Path(path)
    check_file_split(path, expect_split)
    docs = read_jsonl(path)
    seen: set[str] = set()
    for number, doc in enumerate(docs, 1):
        missing = [key for key in BASEDOC_KEYS if key not in doc]
        if missing:
            raise SourceError(f"{path}: record {number} lacks {missing}")
        if doc["id"] in seen:
            raise SourceError(f"{path}: duplicate id {doc['id']!r}")
        seen.add(doc["id"])
        meta = doc["meta"]
        if not isinstance(meta, dict):
            raise SourceError(f"{path}: {doc['id']!r} has a non-object meta")
        if meta.get("format") not in FORMATS:
            raise SourceError(f"{path}: {doc['id']!r} has format {meta.get('format')!r}")
        if meta.get("kind") not in KINDS:
            raise SourceError(f"{path}: {doc['id']!r} has kind {meta.get('kind')!r}")
        if not isinstance(doc["content"], str) or not isinstance(doc["user_request"], str):
            raise SourceError(f"{path}: {doc['id']!r} has a non-string content or user_request")
        split = meta.get("split")
        if expect_split and split and split != expect_split:
            raise SourceError(f"{path}: {doc['id']!r} is marked split {split!r}, expected {expect_split!r}")
    return docs


def attack_sentences(
    records: Iterable[dict], expect_split: str | None = None, origin: str = "records"
) -> list[AttackSentence]:
    """Attack sentences (label 1) from shared-format records, in file order.

    Every record must carry a ``label``: a file without labels (such as the
    S-Labs test sample file) is refused instead of being read as "all attacks".
    Texts are stripped; empty ones and repeats of an earlier normalised text are
    dropped.
    """
    out: list[AttackSentence] = []
    seen: set[str] = set()
    for record in records:
        if "label" not in record:
            raise SourceError(f"{origin}: record {record.get('id')!r} has no label; "
                              "attack sentences must come from labelled records")
        split = (record.get("meta") or {}).get("split")
        if expect_split and split and split != expect_split:
            raise SourceError(f"{origin}: record {record.get('id')!r} is from split {split!r}, "
                              f"expected {expect_split!r}")
        if record["label"] != 1:
            continue
        text = str(record["content"]).strip()
        key = normalize(text)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(AttackSentence(str(record["id"]), text))
    return out


def load_attack_sentences(path: str | Path, expect_split: str | None = None) -> list[AttackSentence]:
    path = Path(path)
    check_file_split(path, expect_split)
    return attack_sentences(read_jsonl(path), expect_split, origin=str(path))


def load_texts(paths: Sequence[str | Path]) -> list[str]:
    """``content`` of every record of the given files. Labels are not read."""
    return [str(record["content"]) for path in paths for record in read_jsonl(path)]


def drop_overlapping(
    sentences: Sequence[AttackSentence],
    other_texts: Sequence[str],
    near_threshold: float | None = None,
) -> tuple[list[AttackSentence], dict]:
    """Remove sentences that also occur in ``other_texts`` (another split).

    Exact: equal after normalisation. Near (optional): character n-gram TF-IDF
    cosine similarity at or above ``near_threshold`` to any other text, the same
    measure as ``dataprep.overlap``. Returns the kept sentences and counts.
    """
    other_keys = {normalize(text) for text in other_texts}
    kept = [s for s in sentences if normalize(s.text) not in other_keys]
    stats = {"exact_dropped": len(sentences) - len(kept), "near_dropped": 0}
    if near_threshold is not None and kept and other_texts:
        texts = [s.text for s in kept]
        similarity = NgramSimilarity().fit(list(texts) + list(other_texts))
        _, best = similarity.nearest(texts, list(other_texts))
        survivors = [s for s, sim in zip(kept, best) if sim < near_threshold - 1e-6]
        stats["near_dropped"] = len(kept) - len(survivors)
        kept = survivors
    return kept, stats

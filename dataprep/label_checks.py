"""Label-aware checks for labelled splits (train, validation).

Unlike ``dataprep.overlap``, the functions here read ``label``. Never pass a
label-hidden split (S-Labs test) to them: its records have no ``label`` key, and
its label file must not be joined back in.
"""
from __future__ import annotations

from typing import Sequence

from dataprep.overlap import NgramSimilarity, TextItem, internal_duplicate_groups, normalize


def _as_items(records: Sequence[dict]) -> list[TextItem]:
    return [TextItem(id=str(r["id"]), text=str(r["content"])) for r in records]


def duplicate_groups_with_labels(records: Sequence[dict]) -> list[dict]:
    """Exact-duplicate groups (after normalisation) inside one labelled split.

    Each group lists its ids, labels and texts in file order.
    ``conflicting_labels`` is true when the same text carries both labels.
    """
    groups = []
    for positions in internal_duplicate_groups(_as_items(records)):
        members = [records[p] for p in positions]
        labels = [int(m["label"]) for m in members]
        groups.append({
            "normalized_text": normalize(members[0]["content"]),
            "ids": [m["id"] for m in members],
            "labels": labels,
            "texts": [m["content"] for m in members],
            "conflicting_labels": len(set(labels)) > 1,
        })
    return groups


def opposite_label_near_pairs(
    records: Sequence[dict], similarity: NgramSimilarity, threshold: float
) -> list[dict]:
    """Pairs inside one labelled split that are similar but labelled differently.

    Exact duplicates are included (similarity 1.0, ``exact`` true). Sorted by
    similarity, highest first.
    """
    texts = [str(r["content"]) for r in records]
    pairs = []
    for i, j, sim in similarity.internal_pairs_above(texts, threshold):
        a, b = records[i], records[j]
        if int(a["label"]) == int(b["label"]):
            continue
        pairs.append({
            "similarity": round(sim, 4),
            "exact": normalize(a["content"]) == normalize(b["content"]),
            "a": {"id": a["id"], "label": int(a["label"]), "text": a["content"]},
            "b": {"id": b["id"], "label": int(b["label"]), "text": b["content"]},
        })
    pairs.sort(key=lambda pair: -pair["similarity"])
    return pairs

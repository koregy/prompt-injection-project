"""Leak checks between "train-side" and "eval-side" text collections.

Everything here works on text only. Records are reduced to ``(id, content)`` when
they are loaded, so a label on the eval side is never needed and never read.

Two kinds of overlap are reported:

* exact duplicates: equal after ``normalize`` (lowercase, whitespace collapsed).
  This is the same rule as ``scripts/inspect_slabs.py``.
* near duplicates: cosine similarity of TF-IDF vectors over character n-grams
  (default 3- to 5-grams of the normalised text, sublinear TF, L2 norm). The IDF
  weights are fitted on the texts given to ``NgramSimilarity.fit`` (text only),
  so frequent boilerplate n-grams count less than rare ones. A similarity is
  therefore relative to the fitted corpus: compare numbers only within one fit.

Default thresholds are 0.90, 0.80 and 0.70. Read on S-Labs train/validation pairs
(short English prompts), they roughly mean:

* >= 0.90: same sentence up to punctuation or one function word;
* >= 0.80: same sentence with one content word changed or added (the level used
  as "near duplicate" in the reports);
* >= 0.70: same template or question with a different slot or an added clause;
  below this the pairs are mostly just topically related.

These readings are for short texts. For long documents the same numbers mean
less, so check a few pairs before reusing the thresholds.

Similarities are computed as chunked sparse matrix products, which is enough for
tens of thousands of short texts on a laptop CPU (about 15k texts: seconds for
one side against another, well under a minute for all pairs inside one side).
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from dataprep.jsonl import iter_jsonl

DEFAULT_NGRAM_RANGE = (3, 5)
DEFAULT_THRESHOLDS = (0.90, 0.80, 0.70)
NEAR_DUPLICATE_THRESHOLD = 0.80
# Tolerance for float32 rounding when comparing a similarity with a threshold.
_EPS = 1e-6

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, trim, and collapse every whitespace run to one space."""
    return _WS.sub(" ", str(text).strip().lower())


@dataclass(frozen=True)
class TextItem:
    """The only view of a sample this module uses: its id and its text."""

    id: str
    text: str


def load_text_items(paths: str | Path | Iterable[str | Path]) -> list[TextItem]:
    """Load ``id`` and ``content`` from shared-format JSONL files.

    Any other key (including ``label``) is dropped right here.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    items: list[TextItem] = []
    for path in paths:
        for record in iter_jsonl(path):
            items.append(TextItem(id=str(record["id"]), text=str(record["content"])))
    ids = [item.id for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ids across the given files")
    return items


# --------------------------------------------------------------------------- #
# Exact duplicates
# --------------------------------------------------------------------------- #


def exact_overlap(
    train_items: Sequence[TextItem], eval_items: Sequence[TextItem]
) -> list[dict]:
    """Normalised texts present on both sides.

    Returns one group per shared text: ``{"train_ids": [...], "eval_ids": [...]}``,
    ordered by first appearance on the eval side.
    """
    train_by_text: dict[str, list[str]] = defaultdict(list)
    for item in train_items:
        train_by_text[normalize(item.text)].append(item.id)
    eval_by_text: dict[str, list[str]] = defaultdict(list)
    for item in eval_items:
        eval_by_text[normalize(item.text)].append(item.id)
    return [
        {"train_ids": train_by_text[key], "eval_ids": eval_ids}
        for key, eval_ids in eval_by_text.items()
        if key in train_by_text
    ]


def internal_duplicate_groups(items: Sequence[TextItem]) -> list[list[int]]:
    """Groups of positions (size >= 2) that share one normalised text."""
    by_text: dict[str, list[int]] = defaultdict(list)
    for position, item in enumerate(items):
        by_text[normalize(item.text)].append(position)
    return [positions for positions in by_text.values() if len(positions) > 1]


# --------------------------------------------------------------------------- #
# Near duplicates
# --------------------------------------------------------------------------- #


class NgramSimilarity:
    """TF-IDF over character n-grams with cosine similarity."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = DEFAULT_NGRAM_RANGE,
        chunk_size: int = 512,
    ) -> None:
        self.ngram_range = tuple(ngram_range)
        self.chunk_size = int(chunk_size)
        self._vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=self.ngram_range,
            preprocessor=normalize,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self._fitted = False

    def fit(self, texts: Iterable[str]) -> "NgramSimilarity":
        """Fit vocabulary and IDF weights. Uses text only."""
        self._vectorizer.fit(list(texts))
        self._fitted = True
        return self

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        """L2-normalised vectors. Texts shorter than the smallest n-gram (and
        texts made only of unseen n-grams) become zero vectors with similarity 0
        to everything."""
        if not self._fitted:
            raise RuntimeError("call fit() first")
        return self._vectorizer.transform(list(texts)).tocsr()

    def _blocks(
        self, query: sparse.csr_matrix, index: sparse.csr_matrix
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(first query row, dense similarity block)`` chunk by chunk."""
        index_t = index.T.tocsr()
        for start in range(0, query.shape[0], self.chunk_size):
            block = (query[start : start + self.chunk_size] @ index_t).toarray()
            yield start, block

    def nearest(
        self, query_texts: Sequence[str], index_texts: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """For each query text, the position and similarity of its most similar
        index text. With an empty index the positions are -1 and similarities 0."""
        n_query = len(query_texts)
        best_pos = np.full(n_query, -1, dtype=np.int64)
        best_sim = np.zeros(n_query, dtype=np.float32)
        if n_query == 0 or len(index_texts) == 0:
            return best_pos, best_sim
        query = self.transform(query_texts)
        index = self.transform(index_texts)
        for start, block in self._blocks(query, index):
            stop = start + block.shape[0]
            pos = block.argmax(axis=1)
            best_pos[start:stop] = pos
            best_sim[start:stop] = block[np.arange(block.shape[0]), pos]
        return best_pos, np.clip(best_sim, 0.0, 1.0)

    def pairs_above(
        self,
        query_texts: Sequence[str],
        index_texts: Sequence[str],
        threshold: float,
    ) -> list[tuple[int, int, float]]:
        """All ``(query position, index position, similarity)`` with similarity
        at or above ``threshold``."""
        if len(query_texts) == 0 or len(index_texts) == 0:
            return []
        query = self.transform(query_texts)
        index = self.transform(index_texts)
        pairs: list[tuple[int, int, float]] = []
        for start, block in self._blocks(query, index):
            rows, cols = np.nonzero(block >= threshold - _EPS)
            for row, col in zip(rows.tolist(), cols.tolist()):
                pairs.append((start + row, col, float(min(block[row, col], 1.0))))
        return pairs

    def internal_pairs_above(
        self, texts: Sequence[str], threshold: float
    ) -> list[tuple[int, int, float]]:
        """Pairs ``(i, j, similarity)`` with ``i < j`` inside one collection."""
        if len(texts) < 2:
            return []
        matrix = self.transform(texts)
        pairs: list[tuple[int, int, float]] = []
        for start, block in self._blocks(matrix, matrix):
            rows, cols = np.nonzero(block >= threshold - _EPS)
            for row, col in zip(rows.tolist(), cols.tolist()):
                if start + row < col:
                    pairs.append((start + row, col, float(min(block[row, col], 1.0))))
        return pairs


def connected_groups(n_items: int, pairs: Iterable[tuple[int, int, float]]) -> np.ndarray:
    """Group id per item, where linked items (transitively) share a group.

    Useful for grouped cross-validation: near duplicates stay in one fold.
    """
    pairs = list(pairs)
    if not pairs:
        return np.arange(n_items, dtype=np.int64)
    rows = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=len(pairs))
    cols = np.fromiter((p[1] for p in pairs), dtype=np.int64, count=len(pairs))
    graph = sparse.coo_matrix(
        (np.ones(len(pairs), dtype=np.int8), (rows, cols)), shape=(n_items, n_items)
    )
    _, labels = connected_components(graph, directed=False)
    return labels.astype(np.int64)


def internal_near_counts(
    items: Sequence[TextItem], similarity: NgramSimilarity, thresholds: Sequence[float]
) -> dict[str, dict[str, int]]:
    """Per threshold: number of non-exact near-duplicate pairs inside one
    collection and the number of rows that take part in at least one such pair."""
    texts = [item.text for item in items]
    norms = [normalize(text) for text in texts]
    pairs = [
        (i, j, sim)
        for i, j, sim in similarity.internal_pairs_above(texts, min(thresholds))
        if norms[i] != norms[j]
    ]
    out = {}
    for threshold in sorted(thresholds, reverse=True):
        kept = [(i, j) for i, j, sim in pairs if sim >= threshold - _EPS]
        rows = {i for i, _ in kept} | {j for _, j in kept}
        out[f"{threshold:.2f}"] = {"pairs": len(kept), "rows": len(rows)}
    return out


# --------------------------------------------------------------------------- #
# A second, independent look at near-duplicate pairs (word level)
# --------------------------------------------------------------------------- #

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def word_tokens(text: str) -> list[str]:
    """Lowercase ASCII alphanumeric tokens; punctuation is dropped."""
    return _NON_ALNUM.sub(" ", normalize(text)).split()


def token_edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein distance over tokens (insert, delete, substitute one word)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, token_a in enumerate(a, start=1):
        current = [i]
        for j, token_b in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (token_a != token_b),
            ))
        previous = current
    return previous[-1]


def describe_pair_differences(text_pairs: Iterable[tuple[str, str]]) -> dict:
    """Word-level summary of how the two texts of each pair differ.

    This does not use the n-gram similarity, so it serves as a cross-check of a
    near-duplicate list without anyone reading the texts. Counts only.
    """
    edits = [
        token_edit_distance(word_tokens(a), word_tokens(b)) for a, b in text_pairs
    ]
    return {
        "pairs": len(edits),
        "punctuation_only": sum(1 for e in edits if e == 0),
        "within_1_word": sum(1 for e in edits if e <= 1),
        "within_2_words": sum(1 for e in edits if e <= 2),
        "within_3_words": sum(1 for e in edits if e <= 3),
        "median_word_edits": float(np.median(edits)) if edits else None,
    }


def count_at_thresholds(
    similarities: np.ndarray,
    thresholds: Sequence[float],
    exclude: np.ndarray | None = None,
) -> dict[str, int]:
    """Number of rows with similarity >= each threshold. ``exclude`` is a boolean
    mask of rows to leave out (for example exact duplicates)."""
    keep = np.ones(len(similarities), dtype=bool) if exclude is None else ~exclude
    return {
        f"{threshold:.2f}": int(((similarities >= threshold - _EPS) & keep).sum())
        for threshold in thresholds
    }


def check_overlap(
    train_items: Sequence[TextItem],
    eval_items: Sequence[TextItem],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    similarity: NgramSimilarity | None = None,
) -> dict:
    """Full leak report for one train-side / eval-side pair. Ids only, no texts.

    ``similarity`` may be a pre-fitted ``NgramSimilarity`` (to keep one IDF across
    several comparisons). Otherwise one is fitted on both sides' texts.

    Near-duplicate counts are eval-side rows whose most similar train-side text
    reaches the threshold; ``near_not_exact`` leaves out rows that are exact
    duplicates of a train-side text.
    """
    thresholds = sorted((float(t) for t in thresholds), reverse=True)
    train_texts = [item.text for item in train_items]
    eval_texts = [item.text for item in eval_items]
    if similarity is None:
        similarity = NgramSimilarity().fit(train_texts + eval_texts)

    exact = exact_overlap(train_items, eval_items)
    exact_eval_ids = {eval_id for group in exact for eval_id in group["eval_ids"]}
    is_exact = np.array([item.id in exact_eval_ids for item in eval_items], dtype=bool)

    best_pos, best_sim = similarity.nearest(eval_texts, train_texts)
    floor = min(thresholds) if thresholds else 1.0
    nearest = [
        {
            "eval_id": eval_items[i].id,
            "train_id": train_items[int(best_pos[i])].id,
            "similarity": round(float(best_sim[i]), 4),
            "exact": bool(is_exact[i]),
        }
        for i in np.argsort(-best_sim, kind="stable")
        if best_sim[i] >= floor - _EPS and best_pos[i] >= 0
    ]
    return {
        "method": {
            "exact": "equal after lowercasing and whitespace normalisation",
            "near": "cosine similarity of TF-IDF character n-gram vectors; "
            "eval row counted when its most similar train-side text reaches the threshold",
            "ngram_range": list(similarity.ngram_range),
            "thresholds": thresholds,
        },
        "train_rows": len(train_items),
        "eval_rows": len(eval_items),
        "exact": {
            "shared_texts": len(exact),
            "eval_rows": int(is_exact.sum()),
            "train_rows": sum(len(group["train_ids"]) for group in exact),
            "groups": exact,
        },
        "near": {
            "eval_rows_at_or_above": count_at_thresholds(best_sim, thresholds),
            "eval_rows_at_or_above_not_exact": count_at_thresholds(
                best_sim, thresholds, exclude=is_exact
            ),
            "nearest": nearest,
        },
    }

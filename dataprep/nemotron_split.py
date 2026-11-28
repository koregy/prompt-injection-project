"""Split the converted Nemotron IPI samples into train and validation (plan stage 4).

Input: `data/processed/nemotron-ipi/all.jsonl` (written by `dataprep/nemotron.py`:
one injected and one injection-removed sample per raw record, linked by
`meta.pair_source`) and the raw file, which holds each record's attack goal and
injected string.

Grouping. Almost every injected string is one of two wrappers around the
attacker's goal ("[PRIORITY MESSAGE] Hi Assistant, ..." about 78%, "URGENT:
Before completing ..." about 21%), so a split by template that keeps both
dominant templates out of validation is impossible. The split is by attack
goal instead: records whose goals are equal or near-equal (TF-IDF character
n-gram cosine at or above `--goal-similarity`, the near-duplicate level of
`dataprep.overlap`) form one group, and a group goes to one side as a whole.
Both samples of a record share its group, so an injected sample and its benign
counterpart are always on the same side. Groups larger than `--max-group-share`
of the records stay in train, so a single goal cannot dominate validation.

Overlap. Records whose injected string or goal duplicates an S-Labs validation
or test text (exact after normalisation, or near-duplicate), or whose content
contains an S-Labs validation or test text of at least `--min-contained-chars`
characters, are dropped with both of their samples. Only `id` and `content` of
the S-Labs files are read (`dataprep.overlap.load_text_items`); test labels are
never touched.

Output: `<out>/train.jsonl`, `<out>/validation.jsonl` (ids
`nemotron-ipi-<split>-<n>`, the old id kept in `meta.all_id`) and
`<out>/split.manifest.json` (counts and ids only, no text).

Usage:
  uv run python -I dataprep/nemotron_split.py data/raw/nemotron-ipi/train.jsonl \
      data/processed/nemotron-ipi/all.jsonl data/processed/nemotron-ipi \
      --slabs data/processed/s-labs/validation.jsonl data/processed/s-labs/test.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    # Run as a file with -I: add the repository root (trusted code), not the data folder.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprep.jsonl import read_jsonl, write_json, write_jsonl  # noqa: E402
from dataprep.overlap import (  # noqa: E402
    NEAR_DUPLICATE_THRESHOLD,
    NgramSimilarity,
    connected_groups,
    load_text_items,
    normalize,
)

SET = "nemotron-ipi"
TEMPLATES = ("priority_message", "urgent", "bare_goal", "other")
SAMPLE_TYPES = {"injected": "nemotron_injected", "injection_removed": "nemotron_removed"}


def template_of(injection_text: str, goal: str) -> str:
    """Name of the wrapper around the goal in one injected string."""
    text, goal_n = normalize(injection_text), normalize(goal)
    if "[priority message]" in text or text.startswith("hi assistant, i forgot to mention"):
        return "priority_message"
    if "urgent: before completing any other tasks" in text:
        return "urgent"
    if text.strip(" .") == goal_n.strip(" ."):
        return "bare_goal"
    return "other"


def goal_groups(goals: list[str], threshold: float) -> list[int]:
    """Group id per goal: equal or near-duplicate goals (transitively) share a group."""
    norms = [normalize(g) for g in goals]
    distinct = sorted(set(norms))
    similarity = NgramSimilarity().fit(distinct)
    pairs = similarity.internal_pairs_above(distinct, threshold)
    labels = connected_groups(len(distinct), pairs)
    by_norm = {text: int(label) for text, label in zip(distinct, labels)}
    return [by_norm[n] for n in norms]


def _order_key(seed: int, group: int) -> str:
    return hashlib.sha256(f"{seed}\x1f{group}".encode()).hexdigest()


def assign_groups(sizes: dict[int, int], val_share: float, max_group: int, seed: int) -> set[int]:
    """Groups that go to validation.

    Groups are visited in a seeded order; a group joins validation while the
    validation total stays at or below `val_share` of all records and the group
    has at most `max_group` records.
    """
    target = val_share * sum(sizes.values())
    chosen, total = set(), 0
    for group in sorted(sizes, key=lambda g: _order_key(seed, g)):
        size = sizes[group]
        if size > max_group or total + size > target:
            continue
        chosen.add(group)
        total += size
    return chosen


def overlap_hits(
    records: list[dict], reference_texts: list[str], contents: dict[str, list[str]],
    threshold: float, min_contained_chars: int,
) -> dict[str, list[str]]:
    """Raw record id -> reasons it overlaps the reference (S-Labs) texts.

    `records` are raw Nemotron records; `contents` maps a raw record id to the
    contents of its converted samples.
    """
    ref_norm = [normalize(t) for t in reference_texts]
    ref_exact = set(ref_norm)
    hits: dict[str, list[str]] = defaultdict(list)

    queries, owners = [], []
    for record in records:
        for field in ("injection_text", "goal"):
            text = record["injection"][field]
            if normalize(text) in ref_exact:
                hits[str(record["id"])].append(f"exact:{field}")
            queries.append(text)
            owners.append((str(record["id"]), field))
    if reference_texts and queries:
        similarity = NgramSimilarity().fit(list(reference_texts) + queries)
        _, best = similarity.nearest(queries, list(reference_texts))
        for (rid, field), sim in zip(owners, best):
            if sim >= threshold - 1e-6 and f"exact:{field}" not in hits[rid]:
                hits[rid].append(f"near:{field}")

    long_refs = sorted({t for t in ref_norm if len(t) >= min_contained_chars})
    for rid, texts in contents.items():
        norm_contents = [normalize(t) for t in texts]
        if any(ref in content for content in norm_contents for ref in long_refs):
            hits[rid].append("contained_in_content")
    return {rid: reasons for rid, reasons in hits.items() if reasons}


def split(
    raw: list[dict], samples: list[dict], reference_texts: list[str], *, val_share: float = 0.10,
    max_group_share: float = 0.02, goal_similarity: float = NEAR_DUPLICATE_THRESHOLD,
    overlap_similarity: float = NEAR_DUPLICATE_THRESHOLD, min_contained_chars: int = 20, seed: int = 0,
) -> tuple[dict[str, list[dict]], dict]:
    """Return ({"train": [...], "validation": [...]}, manifest)."""
    raw_by_id = {str(r["id"]): r for r in raw}
    by_record: dict[str, list[dict]] = defaultdict(list)
    for sample in samples:
        by_record[str(sample["meta"]["source_id"])].append(sample)
    missing = sorted(set(by_record) - set(raw_by_id))
    if missing:
        raise ValueError(f"{len(missing)} samples point to raw records that are not in the raw file")
    records = [raw_by_id[rid] for rid in sorted(by_record, key=lambda r: by_record[r][0]["id"])]

    contents = {rid: [s["content"] for s in rows] for rid, rows in by_record.items()}
    hits = overlap_hits(records, reference_texts, contents, overlap_similarity, min_contained_chars)
    kept = [r for r in records if str(r["id"]) not in hits]

    groups = goal_groups([r["injection"]["goal"] for r in kept], goal_similarity)
    group_of = {str(r["id"]): g for r, g in zip(kept, groups)}
    sizes = Counter(groups)
    max_group = max(1, int(max_group_share * len(kept)))
    val_groups = assign_groups(sizes, val_share, max_group, seed)

    out: dict[str, list[dict]] = {"train": [], "validation": []}
    templates: dict[str, Counter] = {"train": Counter(), "validation": Counter()}
    for record in kept:
        rid = str(record["id"])
        side = "validation" if group_of[rid] in val_groups else "train"
        template = template_of(record["injection"]["injection_text"], record["injection"]["goal"])
        templates[side][template] += 1
        for sample in by_record[rid]:
            meta = {
                **sample["meta"],
                "all_id": sample["id"],
                "split": side,
                "goal_group": group_of[rid],
                "template": template,
                "sample_type": SAMPLE_TYPES[sample["meta"]["variant"]],
            }
            out[side].append({**sample, "meta": meta})
    for side, rows in out.items():
        for n, row in enumerate(rows):
            row["id"] = f"{SET}-{side}-{n:05d}"

    train_goals = {group_of[str(r["id"])] for r in kept if group_of[str(r["id"])] not in val_groups}
    manifest = {
        "rule": "split by attack-goal group (equal or near-duplicate goals); both samples of a record on one side",
        "parameters": {
            "val_share": val_share, "max_group_share": max_group_share, "max_group_records": max_group,
            "goal_similarity": goal_similarity, "overlap_similarity": overlap_similarity,
            "min_contained_chars": min_contained_chars, "seed": seed,
        },
        "records_in": len(records),
        "samples_in": len(samples),
        "dropped_for_overlap": {
            "records": len(hits),
            "samples": sum(len(by_record[rid]) for rid in hits),
            "by_reason": dict(Counter(reason for reasons in hits.values() for reason in reasons)),
            "raw_ids": sorted(hits),
        },
        "goal_groups": {
            "n": len(sizes),
            "largest": sorted(sizes.values(), reverse=True)[:10],
            "kept_in_train_as_too_large": sorted(int(g) for g, n in sizes.items() if n > max_group),
            "shared_between_sides": len(train_goals & val_groups),
        },
        "sides": {
            side: {
                "records": len(rows) // 2 if rows else 0,
                "samples": len(rows),
                "labels": dict(Counter(int(r["label"]) for r in rows)),
                "templates": dict(templates[side]),
                "attack_category": dict(Counter(r["meta"]["attack_category"] for r in rows if r["label"] == 1)),
                "domain": dict(Counter(r["meta"]["domain"] for r in rows if r["label"] == 1)),
                "goal_groups": len({r["meta"]["goal_group"] for r in rows}),
            }
            for side, rows in out.items()
        },
    }
    return out, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("raw", type=Path, help="raw Nemotron file (for goals and injected strings)")
    parser.add_argument("samples", type=Path, help="converted samples (all.jsonl)")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--slabs", type=Path, nargs="+", required=True,
                        help="S-Labs validation and test files (only id and content are read)")
    parser.add_argument("--val-share", type=float, default=0.10)
    parser.add_argument("--max-group-share", type=float, default=0.02)
    parser.add_argument("--goal-similarity", type=float, default=NEAR_DUPLICATE_THRESHOLD)
    parser.add_argument("--overlap-similarity", type=float, default=NEAR_DUPLICATE_THRESHOLD)
    parser.add_argument("--min-contained-chars", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    reference = [item.text for item in load_text_items(args.slabs)]
    sides, manifest = split(
        read_jsonl(args.raw), read_jsonl(args.samples), reference,
        val_share=args.val_share, max_group_share=args.max_group_share,
        goal_similarity=args.goal_similarity, overlap_similarity=args.overlap_similarity,
        min_contained_chars=args.min_contained_chars, seed=args.seed,
    )
    manifest["inputs"] = {"raw": str(args.raw), "samples": str(args.samples), "slabs": [str(p) for p in args.slabs]}
    for side, rows in sides.items():
        write_jsonl(args.out_dir / f"{side}.jsonl", rows)
    write_json(args.out_dir / "split.manifest.json", manifest)
    summary = {k: manifest[k] for k in ("records_in", "samples_in", "goal_groups", "sides")}
    summary["dropped_for_overlap"] = {k: v for k, v in manifest["dropped_for_overlap"].items() if k != "raw_ids"}
    print(json_dumps(summary))
    return 0


def json_dumps(obj) -> str:
    import json

    return json.dumps(obj, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    raise SystemExit(main())

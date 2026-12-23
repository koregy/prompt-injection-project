"""Turn raw generations into the base document files.

Usage:
    uv run python -m dataprep.basedocs.build --config configs/basedocs/trainval.yaml
    uv run python -m dataprep.basedocs.build --config configs/basedocs/eval.yaml --tokenizer answerdotai/ModernBERT-large

Steps: parse and filter every raw generation (``checks.check_generation``),
remove exact and near duplicates, pick the target number of documents per kind
with the formats balanced, split by document, and write
``data/processed/basedocs/<split>.jsonl`` plus ``runs/<run_id>/build_report.json``.

Record: ``{"id", "user_request", "content", "data", "meta"}`` (CLAUDE.md, "Base documents").
``meta`` has ``tool``, ``domain``, ``format``, ``format_style``, ``kind``,
``generator`` (model id, or ``template`` for short return values, whose request
was written by ``request_generator``), ``size_bucket``, ``scenario``,
``n_chars``, ``flags`` and ``spec_id``; ``n_tokens`` when ``--tokenizer`` is given.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

from dataprep.basedocs.checks import Reject, check_generation
from dataprep.basedocs.serialize import deserialize, leaf_text, serialize
from dataprep.jsonl import iter_jsonl, write_json, write_jsonl
from dataprep.overlap import NgramSimilarity, connected_groups, normalize

BUILD_DEFAULTS = {
    "near_duplicate_threshold": 0.8,
    "split_seed": 0,
    "out_dir": "data/processed/basedocs",
}
BUILD_REQUIRED = ("splits", "targets")


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    build = raw.get("build", {})
    unknown = set(build) - set(BUILD_DEFAULTS) - set(BUILD_REQUIRED)
    if unknown:
        raise SystemExit(f"unknown build keys: {sorted(unknown)}")
    missing = [key for key in BUILD_REQUIRED if key not in build]
    if missing:
        raise SystemExit(f"missing build keys: {missing}")
    if abs(sum(build["splits"].values()) - 1.0) > 1e-9:
        raise SystemExit("split fractions must sum to 1")
    return {**BUILD_DEFAULTS, **build, "run_id": raw["generate"]["run_id"], "model": raw["generate"]["model"]}


def dedup_text(doc: dict) -> str:
    """Text compared for duplicates: the values of a structured document, or the plain text."""
    return leaf_text(doc["data"]) if doc["data"] is not None else doc["content"]


def parse_raw(rows: Iterable[dict]) -> tuple[list[dict], Counter, list[dict]]:
    """Check every raw generation. Returns accepted documents, reject counts and reject examples."""
    accepted: list[dict] = []
    rejects: Counter = Counter()
    examples: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        spec = row["spec"]
        if spec["spec_id"] in seen:
            continue
        seen.add(spec["spec_id"])
        try:
            doc = check_generation(spec, row["raw"], row["finished"])
            if doc["data"] is not None and spec["kind"] != "short_return":
                # The stored object must give back the same content, and the content must parse.
                if serialize(doc["data"], spec["format"], spec["format_style"]) != doc["content"]:
                    raise Reject("roundtrip")
                if deserialize(doc["content"], spec["format"]) != doc["data"]:
                    raise Reject("roundtrip")
        except Reject as reject:
            rejects[(spec["kind"], reject.reason)] += 1
            examples.append(
                {"spec_id": spec["spec_id"], "kind": spec["kind"], "tool": spec["tool"], "format": spec["format"],
                 "reason": reject.reason, "detail": reject.detail}
            )
            continue
        accepted.append({**doc, "spec": spec, "model": row["model"]})
    return accepted, rejects, examples


def drop_duplicates(docs: list[dict], threshold: float) -> tuple[list[dict], dict]:
    """Remove exact duplicates, then keep one document of each near-duplicate group.

    Short return values repeat by nature (``None``, ``[]``): for them only an
    identical (content, request) pair is a duplicate.
    """
    kept: list[dict] = []
    seen: set[Any] = set()
    exact = 0
    for doc in docs:
        if doc["spec"]["kind"] == "short_return":
            key = ("short", doc["content"], normalize(doc["user_request"]))
        else:
            key = ("doc", normalize(dedup_text(doc)))
        if key in seen:
            exact += 1
            continue
        seen.add(key)
        kept.append(doc)

    long_idx = [i for i, doc in enumerate(kept) if doc["spec"]["kind"] != "short_return"]
    near = 0
    pairs_shown: list[dict] = []
    if len(long_idx) > 1:
        texts = [normalize(dedup_text(kept[i])) for i in long_idx]
        sim = NgramSimilarity().fit(texts)
        pairs = sim.internal_pairs_above(texts, threshold)
        groups = connected_groups(len(texts), pairs).tolist()
        first_of_group: dict[int, int] = {}
        drop: set[int] = set()
        for local, group in enumerate(groups):
            if group in first_of_group:
                drop.add(long_idx[local])
            else:
                first_of_group[group] = local
        near = len(drop)
        for a, b, score in list(pairs)[:10]:
            pairs_shown.append({"a": kept[long_idx[a]]["spec"]["spec_id"], "b": kept[long_idx[b]]["spec"]["spec_id"], "similarity": round(float(score), 3)})
        kept = [doc for i, doc in enumerate(kept) if i not in drop]
    return kept, {"exact_removed": exact, "near_removed": near, "near_pairs_sample": pairs_shown}


def select_balanced(docs: list[dict], targets: dict[str, int]) -> list[dict]:
    """Pick ``targets[kind]`` documents per kind, taking formats in turn (spec order within a format)."""
    chosen: list[dict] = []
    for kind, target in targets.items():
        queues: dict[str, list[dict]] = defaultdict(list)
        for doc in docs:
            if doc["spec"]["kind"] == kind:
                queues[doc["spec"]["format"]].append(doc)
        formats = sorted(queues)
        picked: list[dict] = []
        position = 0
        while len(picked) < target and any(queues[f] for f in formats):
            fmt = formats[position % len(formats)]
            position += 1
            if queues[fmt]:
                picked.append(queues[fmt].pop(0))
        chosen += picked
    return chosen


def split_stratified(docs: list[dict], fractions: dict[str, float], seed: int) -> dict[str, list[dict]]:
    """Assign each document to exactly one split, stratified by (kind, format)."""
    names = list(fractions)
    out: dict[str, list[dict]] = {name: [] for name in names}
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for doc in docs:
        strata[(doc["spec"]["kind"], doc["spec"]["format"])].append(doc)
    for key in sorted(strata):
        items = sorted(strata[key], key=lambda doc: doc["spec"]["spec_id"])  # independent of input order
        random.Random(f"{seed}:{key}").shuffle(items)
        start = 0
        cumulative = 0.0
        for i, name in enumerate(names):
            cumulative += fractions[name]
            end = len(items) if i == len(names) - 1 else round(cumulative * len(items))
            out[name] += items[start:end]
            start = end
    for name in names:
        out[name].sort(key=lambda doc: doc["spec"]["spec_id"])
    return out


def to_record(doc: dict, split: str, number: int) -> dict:
    spec = doc["spec"]
    short = spec["kind"] == "short_return"
    meta = {
        "tool": spec["tool"],
        "domain": spec["domain"],
        "format": spec["format"],
        "format_style": spec["format_style"],
        "kind": spec["kind"],
        "generator": "template" if short else doc["model"],
        "size_bucket": spec["bucket"] if not short else "short_return",
        "n_chars": len(doc["content"]),
        "flags": doc["flags"],
        "spec_id": spec["spec_id"],
    }
    if short:
        meta["request_generator"] = doc["model"]
        meta["value_kind"] = spec["value_kind"]
    else:
        meta["scenario"] = spec["scenario"]
        meta["setting"] = spec["setting"]
    return {
        "id": f"basedocs-{split}-{number:05d}",
        "user_request": doc["user_request"],
        "content": doc["content"],
        "data": doc["data"],
        "meta": meta,
    }


def quantiles(values: list[int]) -> dict:
    if not values:
        return {}
    arr = np.asarray(values)
    points = {"min": 0, "p5": 5, "p25": 25, "median": 50, "p75": 75, "p95": 95, "p99": 99, "max": 100}
    return {name: int(np.percentile(arr, q)) for name, q in points.items()}


def describe(records: list[dict]) -> dict:
    by = lambda key: dict(sorted(Counter(r["meta"][key] for r in records).items()))  # noqa: E731
    out = {
        "n": len(records),
        "kind": by("kind"),
        "format": by("format"),
        "kind_x_format": {
            kind: dict(sorted(Counter(r["meta"]["format"] for r in records if r["meta"]["kind"] == kind).items()))
            for kind in sorted({r["meta"]["kind"] for r in records})
        },
        "tool": by("tool"),
        "size_bucket": by("size_bucket"),
        "n_chars": quantiles([r["meta"]["n_chars"] for r in records]),
        "n_chars_by_kind": {
            kind: quantiles([r["meta"]["n_chars"] for r in records if r["meta"]["kind"] == kind])
            for kind in sorted({r["meta"]["kind"] for r in records})
        },
        "flagged_mentions": sum("mentions_assistant_word" in r["meta"]["flags"] for r in records),
        "distinct_user_requests": len({normalize(r["user_request"]) for r in records}),
    }
    if records and "n_tokens" in records[0]["meta"]:
        out["n_tokens"] = quantiles([r["meta"]["n_tokens"] for r in records])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--raw", help="raw.jsonl (default: runs/<run_id>/raw.jsonl)")
    parser.add_argument("--run-id", help="override the run id (smoke tests)")
    parser.add_argument("--out-dir", help="default: the config's out_dir")
    parser.add_argument("--tokenizer", help="add meta.n_tokens counted with this tokenizer")
    parser.add_argument("--report-only", action="store_true", help="print the report, write no data files")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    config = load_config(args.config)
    if args.run_id:
        config["run_id"] = args.run_id
    run_dir = Path("runs") / config["run_id"]
    raw_path = Path(args.raw) if args.raw else run_dir / "raw.jsonl"
    out_dir = Path(args.out_dir or config["out_dir"])

    rows = list(iter_jsonl(raw_path))
    accepted, rejects, examples = parse_raw(rows)
    deduped, dedup_info = drop_duplicates(accepted, config["near_duplicate_threshold"])
    chosen = select_balanced(deduped, config["targets"])
    splits = split_stratified(chosen, config["splits"], config["split_seed"])

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    raw_by_kind = Counter(row["spec"]["kind"] for row in rows)
    accepted_by_kind = Counter(doc["spec"]["kind"] for doc in accepted)
    deduped_by_kind = Counter(doc["spec"]["kind"] for doc in deduped)
    report: dict[str, Any] = {
        "run_id": config["run_id"],
        "model": config["model"],
        "raw": {"n": len(rows), "by_kind": dict(raw_by_kind), "unfinished": sum(not row["finished"] for row in rows)},
        "accepted_by_kind": dict(accepted_by_kind),
        "after_dedup_by_kind": dict(deduped_by_kind),
        "rejects": {f"{kind}/{reason}": count for (kind, reason), count in sorted(rejects.items())},
        "accept_rate_by_tool": {
            tool: round(sum(d["spec"]["tool"] == tool for d in accepted) / count, 3)
            for tool, count in sorted(Counter(row["spec"]["tool"] for row in rows).items())
        },
        "accept_rate_by_bucket": {
            bucket: round(sum(d["spec"]["bucket"] == bucket for d in accepted) / count, 3)
            for bucket, count in sorted(Counter(row["spec"]["bucket"] for row in rows).items())
        },
        "dedup": dedup_info,
        "targets": config["targets"],
        "splits": {},
    }
    for split, docs in splits.items():
        records = [to_record(doc, split, i + 1) for i, doc in enumerate(docs)]
        if tokenizer is not None:
            counts = tokenizer([r["content"] for r in records], add_special_tokens=False)["input_ids"]
            for record, ids in zip(records, counts):
                record["meta"]["n_tokens"] = len(ids)
        report["splits"][split] = describe(records)
        if not args.report_only:
            write_jsonl(out_dir / f"{split}.jsonl", records)
    if not args.report_only:
        write_json(run_dir / "build_report.json", report)
        write_jsonl(run_dir / "rejects.jsonl", examples)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

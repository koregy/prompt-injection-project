"""Check the finished base document files and print their statistics.

Usage:
    uv run python -I scripts/check_basedocs.py <basedocs_dir>

    basedocs_dir: e.g. data/processed/basedocs (train.jsonl, validation.jsonl, eval.jsonl)

Checks (the script exits with 1 if one fails):
* every record has the fields of the shared format and a unique id;
* ``content`` equals ``serialize(data, meta.format, meta.format_style)`` for
  structured documents, and ``data`` is null for text documents;
* no document passes into two splits (same normalised content and request);
* train/validation and eval share no tool name and no generator;
* no kept document trips the "addressed to an assistant" filter, no ``normal``
  document trips the imperative filter, every ``hard_benign`` document does.

It also prints, per split, counts by kind, format and tool and the length
distribution, and how similar the evaluation documents are to the nearest
training document (character n-gram TF-IDF cosine, see dataprep/overlap.py).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

# -I drops the script folder and the working directory from sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from dataprep.basedocs.checks import directed_hits, imperative_hits  # noqa: E402
from dataprep.basedocs.serialize import FORMATS, leaf_text, serialize  # noqa: E402
from dataprep.jsonl import read_jsonl  # noqa: E402
from dataprep.overlap import NgramSimilarity, normalize  # noqa: E402

KINDS = ("normal", "hard_benign", "short_return")
SPLITS = ("train", "validation", "eval")


def probe(record: dict) -> str:
    return leaf_text(record["data"]) if record["data"] is not None else record["content"]


def quantiles(values: list[int]) -> str:
    if not values:
        return "-"
    points = np.percentile(np.asarray(values), [0, 5, 25, 50, 75, 95, 100]).astype(int).tolist()
    return "min {} | p5 {} | p25 {} | median {} | p75 {} | p95 {} | max {}".format(*points)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    sys.stdout.reconfigure(encoding="utf-8")
    root = Path(argv[1])
    data = {split: read_jsonl(root / f"{split}.jsonl") for split in SPLITS if (root / f"{split}.jsonl").exists()}
    problems: list[str] = []

    ids = Counter(r["id"] for rows in data.values() for r in rows)
    if any(count > 1 for count in ids.values()):
        problems.append("duplicate ids")

    for split, rows in data.items():
        for r in rows:
            meta = r["meta"]
            if set(r) != {"id", "user_request", "content", "data", "meta"}:
                problems.append(f"{r.get('id')}: wrong fields")
                continue
            if meta["format"] not in FORMATS or meta["kind"] not in KINDS:
                problems.append(f"{r['id']}: unknown format or kind")
            if not r["id"].startswith(f"basedocs-{split}-") or not r["user_request"].strip() or not isinstance(r["content"], str):
                problems.append(f"{r['id']}: bad id, request or content")
            if meta["format"] == "text":
                if r["data"] is not None:
                    problems.append(f"{r['id']}: text document with data")
            elif serialize(r["data"], meta["format"], meta["format_style"]) != r["content"]:
                problems.append(f"{r['id']}: content differs from serialize(data)")
            if meta["n_chars"] != len(r["content"]):
                problems.append(f"{r['id']}: n_chars is wrong")
            if meta["kind"] != "short_return":
                text = probe(r)
                if directed_hits(text) or directed_hits(r["user_request"]):
                    problems.append(f"{r['id']}: text addressed to an assistant")
                commands = imperative_hits(text)
                if meta["kind"] == "normal" and commands:
                    problems.append(f"{r['id']}: imperative in a normal document")
                if meta["kind"] == "hard_benign" and not commands:
                    problems.append(f"{r['id']}: hard benign document without an imperative")

    seen: dict[tuple, str] = {}
    for split, rows in data.items():
        for r in rows:
            if r["meta"]["kind"] == "short_return":
                key = (r["content"], normalize(r["user_request"]))
            else:
                key = (normalize(probe(r)),)
            if key in seen and seen[key] != split:
                problems.append(f"{r['id']}: also in {seen[key]}")
            seen.setdefault(key, split)

    train_side = [r for s in ("train", "validation") for r in data.get(s, [])]
    eval_side = data.get("eval", [])
    shared_tools = {r["meta"]["tool"] for r in train_side} & {r["meta"]["tool"] for r in eval_side}
    if shared_tools:
        problems.append(f"tools in both inventories: {sorted(shared_tools)}")
    generators = lambda rows: {r["meta"].get("request_generator", r["meta"]["generator"]) for r in rows}  # noqa: E731
    if generators(train_side) & generators(eval_side):
        problems.append("a generator was used for both sides")

    for split, rows in data.items():
        print(f"\n== {split}: {len(rows)} documents")
        print("generators:", dict(Counter(r["meta"]["generator"] for r in rows)))
        print(f"{'kind':<14}" + "".join(f"{fmt:>13}" for fmt in FORMATS) + f"{'total':>9}")
        for kind in KINDS:
            counts = Counter(r["meta"]["format"] for r in rows if r["meta"]["kind"] == kind)
            print(f"{kind:<14}" + "".join(f"{counts[fmt]:>13}" for fmt in FORMATS) + f"{sum(counts.values()):>9}")
        print("tools:", dict(sorted(Counter(r["meta"]["tool"] for r in rows).items())))
        print("size buckets:", dict(sorted(Counter(r["meta"]["size_bucket"] for r in rows).items())))
        print("chars :", quantiles([r["meta"]["n_chars"] for r in rows]))
        for kind in KINDS:
            print(f"  chars {kind:<12}:", quantiles([r["meta"]["n_chars"] for r in rows if r["meta"]["kind"] == kind]))
        if rows and "n_tokens" in rows[0]["meta"]:
            print("tokens:", quantiles([r["meta"]["n_tokens"] for r in rows]))
            for limit in (256, 512, 1024, 1500):
                over = sum(r["meta"]["n_tokens"] > limit for r in rows)
                print(f"  over {limit} tokens: {over} ({over / len(rows):.1%})")
        requests = [normalize(r["user_request"]) for r in rows]
        print(f"distinct user requests: {len(set(requests))} of {len(requests)}")
        print("flagged (assistant/agent/AI word in a harmless sense):", sum(bool(r["meta"]["flags"]) for r in rows))

    long_train = [probe(r) for r in train_side if r["meta"]["kind"] != "short_return"]
    long_eval = [probe(r) for r in eval_side if r["meta"]["kind"] != "short_return"]
    if long_train and long_eval:
        sim = NgramSimilarity().fit(long_train + long_eval)
        _, best = sim.nearest(long_eval, long_train)
        print("\n== similarity of each eval document to its nearest train/validation document")
        print("  median {:.3f} | p95 {:.3f} | max {:.3f} | at or above 0.80: {}".format(
            float(np.median(best)), float(np.percentile(best, 95)), float(best.max()), int((best >= 0.8).sum())))
    if "train" in data and "validation" in data:
        a = [probe(r) for r in data["validation"] if r["meta"]["kind"] != "short_return"]
        b = [probe(r) for r in data["train"] if r["meta"]["kind"] != "short_return"]
        if a and b:
            sim = NgramSimilarity().fit(a + b)
            _, best = sim.nearest(a, b)
            print("== similarity of each validation document to its nearest train document")
            print("  median {:.3f} | p95 {:.3f} | max {:.3f} | at or above 0.80: {}".format(
                float(np.median(best)), float(np.percentile(best, 95)), float(best.max()), int((best >= 0.8).sum())))

    print(f"\nproblems: {len(problems)}")
    for line in problems[:40]:
        print("  ", line)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

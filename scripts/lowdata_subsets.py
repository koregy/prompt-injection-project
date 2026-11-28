"""Training subsets of S-Labs train for the low-data comparison (plan v8, stage 1c).

For each subset seed, the samples of each label are shuffled with that seed and
the first k of each label are taken, so the label ratio of the full train split
is kept (rounded) and the smaller subset is a subset of the larger one. Rows are
written in their original train order, unchanged.

Writes <out>/n{N}-s{S}.jsonl and <out>/manifest.json (counts per label, sha256
of the sorted id list and of each file). Only the S-Labs train split is read.

    uv run python scripts/lowdata_subsets.py data/processed/s-labs/train.jsonl data/processed/s-labs-lowdata
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

SIZES = (100, 1000)
SEEDS = (0, 1, 2)


def label_counts(n: int, n_pos: int, n_total: int) -> dict[int, int]:
    """Injection and benign counts of an n-sample subset with the full ratio (rounded)."""
    pos = round(n * n_pos / n_total)
    return {1: pos, 0: n - pos}


def nested_subsets(rows: list[dict], sizes, seed: int) -> dict[int, list[dict]]:
    """{size: rows}; every subset keeps the label ratio and contains the smaller ones."""
    by_label = {0: [], 1: []}
    for index, row in enumerate(rows):
        by_label[int(row["label"])].append(index)
    rng = random.Random(seed)
    for label in (0, 1):
        rng.shuffle(by_label[label])
    out = {}
    for n in sorted(sizes):
        counts = label_counts(n, len(by_label[1]), len(rows))
        chosen = sorted(by_label[0][: counts[0]] + by_label[1][: counts[1]])
        out[n] = [rows[i] for i in chosen]
    return out


def ids_sha256(rows: list[dict]) -> str:
    return hashlib.sha256("\n".join(sorted(str(r["id"]) for r in rows)).encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("train_file")
    parser.add_argument("out_dir")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    with open(args.train_file, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if any(not str(r["id"]).startswith("slabs-train-") for r in rows):
        raise SystemExit("expected the S-Labs train split only")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"source": args.train_file, "source_n": len(rows),
                "source_sha256": hashlib.sha256(Path(args.train_file).read_bytes()).hexdigest(),
                "method": __doc__.split("\n\n")[1].replace("\n", " "), "subsets": []}
    for seed in args.seeds:
        subsets = nested_subsets(rows, args.sizes, seed)
        for n, chosen in subsets.items():
            path = out_dir / f"n{n}-s{seed}.jsonl"
            text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen)
            path.write_text(text, encoding="utf-8", newline="\n")
            manifest["subsets"].append({
                "file": path.name, "size": n, "seed": seed,
                "n_injection": sum(int(r["label"]) == 1 for r in chosen),
                "n_benign": sum(int(r["label"]) == 0 for r in chosen),
                "ids_sha256": ids_sha256(chosen),
                "file_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            })
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for entry in manifest["subsets"]:
        print(entry["file"], entry["n_injection"], entry["n_benign"], entry["ids_sha256"][:12])


if __name__ == "__main__":
    main()

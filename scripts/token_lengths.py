"""Token-length distribution of a shared-format file, per label and per meta.format.

Counts tokens of `content` only (no special tokens, no prompt). Reads `label`
when present: never pass the S-Labs test split with its labels joined in.

Usage (GPU machine, where transformers is installed):
  uv run python scripts/token_lengths.py <data.jsonl> --tokenizer <path or repo[@revision]> [...] --out <report.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprep.jsonl import read_jsonl, write_json  # noqa: E402

QUANTILES = (0.5, 0.9, 0.95, 0.99)


def summary(lengths: list[int], limits: tuple[int, ...] = (512, 1536, 2048, 8192)) -> dict:
    if not lengths:
        return {"n": 0}
    a = np.asarray(lengths)
    out = {"n": int(a.size), "min": int(a.min()), "max": int(a.max()), "mean": round(float(a.mean()), 1)}
    out.update({f"p{int(q * 100)}": float(np.quantile(a, q)) for q in QUANTILES})
    out.update({f"over_{lim}": int((a > lim).sum()) for lim in limits})
    return out


def groups(records: list[dict]) -> dict[str, list[int]]:
    keys = {"all": list(range(len(records)))}
    for i, r in enumerate(records):
        if "label" in r:
            keys.setdefault(f"label={r['label']}", []).append(i)
        fmt = (r.get("meta") or {}).get("format")
        if fmt is not None:
            keys.setdefault(f"format={fmt}", []).append(i)
    return keys


def main(argv: list[str]) -> int:
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("data", type=Path)
    p.add_argument("--tokenizer", action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    records = read_jsonl(args.data)
    report = {"data": str(args.data), "chars": {}, "tokenizers": {}}
    index = groups(records)
    char_len = [len(r["content"]) for r in records]
    report["chars"] = {k: summary([char_len[i] for i in v]) for k, v in index.items()}
    for spec in args.tokenizer:
        name, _, revision = spec.partition("@")
        tok = AutoTokenizer.from_pretrained(name, revision=revision or None)
        lens = [len(ids) for ids in tok([r["content"] for r in records], add_special_tokens=False)["input_ids"]]
        report["tokenizers"][spec] = {k: summary([lens[i] for i in v]) for k, v in index.items()}
        print(spec, json.dumps(report["tokenizers"][spec]["all"]))
    write_json(args.out, report)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

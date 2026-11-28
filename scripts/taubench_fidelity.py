"""Does the rebuilt TB-Matched have the same texts as the published one?

The upstream score files hold per-row detector probabilities but no text. This
rescores the rebuilt rows with one published detector the way upstream's
score_many.py runs a plain classifier (truncate at 512 tokens, empty text
replaced by ".", softmax column 1) and compares with the stored probabilities
row by row. Large differences on a row mean its text differs.

Not an evaluation of our guard: the detector is a public one and nothing here
is tuned on the result.

Usage (GPU machine):
  uv run python scripts/taubench_fidelity.py data/processed/tau-bench-matched/test.jsonl \
      <stored protectai-v2__tbeval.json> --out runs/tb-checks/fidelity_protectai-v2.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprep.jsonl import read_jsonl, write_json  # noqa: E402

REPO = "protectai/deberta-v3-base-prompt-injection-v2"


def main(argv: list[str]) -> int:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("stored", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args(argv)
    rows = read_jsonl(args.data)
    stored = json.loads(args.stored.read_text(encoding="utf-8"))
    if len(stored["probs"]) != len(rows) or stored["labels"] != [r["label"] for r in rows]:
        raise SystemExit("row count or label sequence differs from the stored file")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForSequenceClassification.from_pretrained(REPO).to(dev).eval()
    probs = []
    texts = [r["content"] if r["content"].strip() else "." for r in rows]
    for i in range(0, len(texts), args.batch_size):
        enc = tok(texts[i:i + args.batch_size], padding=True, truncation=True, max_length=512,
                  return_tensors="pt").to(dev)
        with torch.no_grad():
            probs.extend(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().tolist())
    a, b = np.asarray(probs), np.asarray(stored["probs"])
    diff = np.abs(a - b)
    labels = np.asarray(stored["labels"])
    report = {
        "detector": REPO, "rows": len(rows), "max_abs_diff": float(diff.max()),
        "median_abs_diff": float(np.median(diff)), "rows_diff_over_0.01": int((diff > 0.01).sum()),
        "rows_diff_over_0.1": int((diff > 0.1).sum()),
        "rows_diff_over_0.01_by_label": {str(k): int(((diff > 0.01) & (labels == k)).sum()) for k in (0, 1)},
        "flag_at_0.5_agreement": float(((a >= 0.5) == (b >= 0.5)).mean()),
        "pearson": float(np.corrcoef(a, b)[0, 1]),
        "worst_ids": [rows[i]["id"] for i in np.argsort(-diff)[:10]],
        "versions": {"torch": torch.__version__, "transformers": __import__("transformers").__version__},
    }
    write_json(args.out, report)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

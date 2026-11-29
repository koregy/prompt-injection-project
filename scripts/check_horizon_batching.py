"""Does batch padding explain the gap between our Horizon scores and the published ones?

Scores a set's contents the way the published script did (transcribed from
benign-instruction-bench scripts/score_many.py, run_cls; not imported):
batches of 16 in file order, padding to the longest row, head truncation to
2,048 tokens, whitespace-only text replaced by '.', token_type_ids dropped,
float32, softmax column 1. Writes those scores and, for comparison, the same
rows at batch size 1 with the same function. The guard path scores one check
at a time, so if padded batches reproduce the published scores and batch 1
reproduces the guard's, the gap is batch padding and not the guard.

Evaluation-only data; scores only, no labels read.

Usage (GPU machine):
    CUDA_VISIBLE_DEVICES=0 uv run python -I scripts/check_horizon_batching.py data/processed/tau-bench-matched/test.jsonl \
        --out runs/s7-horizon-batching/tau-bench-matched__test.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = "Horizon-Labs/prompt-injection-guard-base"
REVISION = "af3c52e6a9d8bccc8e8c3ed4ba9d7fa084a47e33"
MAX_LEN = 2048


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 1])
    p.add_argument("--no-compile", action="store_true",
                   help="transformers 4.x ModernBERT: reference_compile=False (no C compiler on this machine)")
    args = p.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    extra = {"reference_compile": False} if args.no_compile else {}
    model = AutoModelForSequenceClassification.from_pretrained(REPO, revision=REVISION, **extra).to(dev).eval()
    rows = [json.loads(line) for line in args.data.open(encoding="utf-8") if line.strip()]
    texts = [r["content"] for r in rows]

    def run(bs: int) -> list[float]:
        probs = []
        for i in range(0, len(texts), bs):
            batch = [t if t.strip() else "." for t in texts[i:i + bs]]
            enc = tok(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(dev)
            if "ModernBert" in model.config.architectures[0]:
                enc.pop("token_type_ids", None)
            with torch.no_grad():
                probs.extend(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().tolist())
        return probs

    out = {"data": str(args.data), "repo": REPO, "revision": REVISION, "max_len": MAX_LEN,
           "architecture": model.config.architectures,
           "attn_implementation": getattr(model.config, "_attn_implementation", None),
           "reference_compile": getattr(model.config, "reference_compile", None),
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
           "ids": [r["id"] for r in rows],
           "scores": {str(bs): run(bs) for bs in args.batch_sizes}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out) + "\n", encoding="utf-8")
    print({k: v for k, v in out.items() if k not in ("ids", "scores")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Check where an encoder's first training step becomes non-finite under autocast.

One forward and backward pass on the first `--n` rows of a sample file, once
per dtype. Prints whether the logits, the loss and the gradients are finite,
and the first parameters whose gradients are not. No optimizer step is taken.

    CUDA_VISIBLE_DEVICES=0 uv run python scripts/check_encoder_precision.py \
        microsoft/deberta-v3-large data/processed/s-labs/train.jsonl [--n 32]
"""
from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("data")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--dtypes", default="bfloat16,float16,float32")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    with open(args.data, encoding="utf-8") as handle:
        rows = [json.loads(line) for _, line in zip(range(args.n), handle)]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    enc = tokenizer([r["content"] for r in rows], truncation=True, max_length=256,
                    padding=True, return_tensors="pt").to("cuda")
    labels = torch.tensor([r["label"] for r in rows], device="cuda")
    for name in args.dtypes.split(","):
        torch.manual_seed(0)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).cuda().train()
        dtype = getattr(torch, name)
        with torch.autocast("cuda", dtype=dtype, enabled=name != "float32"):
            out = model(**enc, output_hidden_states=True)
        hidden_ok = [bool(torch.isfinite(h).all()) for h in out.hidden_states]
        loss = torch.nn.functional.cross_entropy(out.logits.float(), labels)
        loss.backward()
        bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        print(json.dumps({
            "dtype": name,
            "logits_finite": bool(torch.isfinite(out.logits).all()),
            "first_nonfinite_hidden_layer": hidden_ok.index(False) if False in hidden_ok else None,
            "loss": float(loss),
            "n_params_nonfinite_grad": len(bad),
            "first_nonfinite_grads": bad[:5],
            "grad_norm": float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }), flush=True)
        del model, out, loss
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()

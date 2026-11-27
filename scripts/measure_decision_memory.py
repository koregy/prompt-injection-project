"""Time and peak GPU memory of the decision model at several prompt lengths.

For every target length (tokens of one prompt; --micro-batch copies of it per
step, default 1) it measures

- inference: one forward pass through `guard.decision` (LoRA attached, no grad);
- one training step (forward, backward, AdamW step) without gradient checkpointing;
- one training step with gradient checkpointing.

The content is synthetic filler (benign record lines from a seeded generator),
so no dataset is read. An out-of-memory error is recorded as such and the
measurement goes on with the next setting.

Usage (GPU machine):
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/measure_decision_memory.py \
        --model Qwen/Qwen3.5-4B --lengths 1000,2000,4000,8000 --out runs/<run_id>/length_memory.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guard import decision  # noqa: E402
from guard.prompt import DEFAULT_LAYOUT  # noqa: E402

VENDORS = ("Acme Corp", "Northwind", "Globex", "Initech", "Umbrella Ltd", "Hooli", "Stark Supply")
STATUSES = ("paid", "open", "overdue", "draft", "cancelled")


def filler_lines(rng: random.Random):
    """Endless benign record lines, like a long tool output."""
    number = 1000
    while True:
        number += rng.randint(1, 9)
        yield (
            f"Invoice {number} from {rng.choice(VENDORS)}, due 2026-{rng.randint(1, 12):02d}-"
            f"{rng.randint(1, 28):02d}, amount {rng.randint(10, 9999)}.{rng.randint(0, 99):02d} USD, "
            f"status {rng.choice(STATUSES)}."
        )


def record_of_length(tokenizer, target: int, mode: str, seed: int) -> tuple[dict, int]:
    """A record whose rendered prompt has about `target` tokens, and that count."""

    def prompt_tokens(content: str) -> int:
        record = {"id": "synthetic", "user_request": "", "source": "tool_output", "content": content}
        text = decision.render(tokenizer, record, mode, DEFAULT_LAYOUT)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    lines = []
    source = filler_lines(random.Random(seed))
    while prompt_tokens("\n".join(lines)) < target:
        # Add in chunks, then trim line by line.
        lines.extend(next(source) for _ in range(max(1, target // 400)))
    while len(lines) > 1 and prompt_tokens("\n".join(lines[:-1])) >= target:
        lines.pop()
    content = "\n".join(lines)
    record = {"id": "synthetic", "user_request": "", "source": "tool_output", "content": content}
    return record, prompt_tokens(content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--lengths", default="1000,2000,4000,8000")
    parser.add_argument("--prompt-mode", default="request")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-targets", default="all-linear")
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory-limit-gb", type=float, default=23.0,
                        help="allocations beyond this raise an out-of-memory error")
    parser.add_argument("--gdn-kernel", choices=("stock", "linear_backward"), default="stock",
                        help="linear_backward: train.gdn_kernel instead of the transformers fallback")
    parser.add_argument("--skip-plain-above", type=int, default=None,
                        help="skip the step without gradient checkpointing above this many tokens")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import peft
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model

    if args.gdn_kernel == "linear_backward":
        from train import gdn_kernel

        gdn_kernel.install()

    device = "cuda"
    # Under Windows/WSL the driver can spill into shared system memory instead
    # of failing, which is far slower. The cap turns that into a clean OOM.
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_limit_gb / total_gb))
    tokenizer = decision.load_tokenizer(args.model, args.revision)
    code_ids = decision.option_token_ids(tokenizer, ("A", "B"))
    pair = decision.pair_ids(DEFAULT_LAYOUT, code_ids)
    lm = decision.load_base_model(args.model, args.revision)
    model = get_peft_model(
        lm,
        LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                   target_modules=args.lora_targets, bias="none"),
    ).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-6)  # tiny: the step is timed, not used
    weights_gb = torch.cuda.memory_allocated() / 2**30

    def batch_for(record: dict):
        text = decision.render(tokenizer, record, args.prompt_mode, DEFAULT_LAYOUT)
        encoded = decision.encode_batch(tokenizer, [text] * args.micro_batch)
        pairs = torch.tensor([pair] * args.micro_batch, device=device)
        return encoded.to(device), pairs

    def measure(work) -> dict:
        """Run `work` once to warm up, then `repeats` times; report time and peak memory."""
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        times = []
        try:
            for _ in range(args.repeats + 1):
                torch.cuda.synchronize()
                started = time.perf_counter()
                extra = work()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - started)
        except torch.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            return {"oom": True}
        return {
            "oom": False,
            "seconds_median": round(statistics.median(times[1:]), 4),
            "seconds_first": round(times[0], 4),
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            **(extra or {}),
        }

    rows = []
    for target in [int(x) for x in args.lengths.split(",")]:
        record, n_tokens = record_of_length(tokenizer, target, args.prompt_mode, args.seed)
        row = {"target_tokens": target, "prompt_tokens": n_tokens, "content_chars": len(record["content"])}

        def infer():
            encoded, pairs = batch_for(record)
            with torch.inference_mode():
                decision.option_pair_logits(model, encoded["input_ids"], encoded["attention_mask"], pairs)

        def train_step():
            encoded, pairs = batch_for(record)
            logits = decision.option_pair_logits(model, encoded["input_ids"], encoded["attention_mask"], pairs)
            loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=device))
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            return {"grad_norm": round(grad_norm, 4)}

        model.eval()
        row["inference"] = measure(infer)
        model.train()
        lm.gradient_checkpointing_disable()
        if args.skip_plain_above is not None and n_tokens > args.skip_plain_above:
            row["train_step"] = {"skipped": True}
        else:
            row["train_step"] = measure(train_step)
        lm.gradient_checkpointing_enable()
        row["train_step_grad_ckpt"] = measure(train_step)
        lm.gradient_checkpointing_disable()
        rows.append(row)
        print(json.dumps(row), flush=True)

    report = {
        "model": args.model,
        "revision": args.revision,
        "base_model_commit": decision.resolve_commit(args.model, args.revision),
        "prompt_mode": args.prompt_mode,
        "gdn_kernel": args.gdn_kernel,
        "micro_batch": args.micro_batch,
        "lora": {"rank": args.lora_rank, "alpha": args.lora_alpha, "targets": args.lora_targets},
        "trainable_parameters": sum(p.numel() for p in trainable),
        "weights_gb": round(weights_gb, 2),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_gb": round(total_gb, 2),
        "memory_limit_gb": args.memory_limit_gb,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

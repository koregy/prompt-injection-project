"""Compare `train.gdn_kernel` with the transformers fallback inside the real model.

For one synthetic prompt it computes the next-token logits and the gradient of
a loss with respect to the LoRA weights, once with each kernel, and prints how
far they are apart. Expected: differences at the level of bf16 rounding noise
and a gradient cosine similarity of about 1.

Usage (GPU machine):
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/check_gdn_kernel.py --model Qwen/Qwen3.5-4B [--tokens 400]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guard import decision  # noqa: E402
from guard.prompt import DEFAULT_LAYOUT  # noqa: E402
from scripts.measure_decision_memory import record_of_length  # noqa: E402
from train import gdn_kernel  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--tokens", type=int, default=400)  # no checkpointing: about 17 MB per token
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers.models.qwen3_5 import modeling_qwen3_5

    tokenizer = decision.load_tokenizer(args.model, args.revision)
    lm = decision.load_base_model(args.model, args.revision)
    torch.manual_seed(0)
    # init_lora_weights=False gives a non-zero LoRA update, so every LoRA
    # weight has a gradient; dropout 0 keeps the two passes identical.
    model = get_peft_model(
        lm, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules="all-linear", init_lora_weights=False)
    ).to("cuda")
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            parameter.data.mul_(0.01)  # keep the random update small
    trainable = [p for p in model.parameters() if p.requires_grad]

    record, n_tokens = record_of_length(tokenizer, args.tokens, "request", seed=0)
    encoded = decision.encode_batch(tokenizer, [decision.render(tokenizer, record, "request", DEFAULT_LAYOUT)]).to("cuda")
    pair = torch.tensor([decision.pair_ids(DEFAULT_LAYOUT, decision.option_token_ids(tokenizer, ("A", "B")))], device="cuda")

    def run() -> tuple:
        model.zero_grad(set_to_none=True)
        full = decision.last_token_logits(model, encoded["input_ids"], encoded["attention_mask"]).float()
        loss = torch.nn.functional.cross_entropy(full.gather(1, pair), torch.tensor([0], device="cuda"))
        loss.backward()
        grad = torch.cat([p.grad.flatten().float() for p in trainable])
        return full.detach()[0], grad

    stock_function = modeling_qwen3_5.torch_chunk_gated_delta_rule
    logits_stock, grad_stock = run()
    logits_again, grad_again = run()  # the stock kernel against itself: the noise floor
    gdn_kernel.install()
    assert modeling_qwen3_5.torch_chunk_gated_delta_rule is not stock_function
    logits_new, grad_new = run()

    cosine = torch.nn.functional.cosine_similarity
    print(
        json.dumps(
            {
                "prompt_tokens": n_tokens,
                "logits_max_abs_diff_stock_vs_stock": float((logits_stock - logits_again).abs().max()),
                "logits_max_abs_diff_stock_vs_linear_backward": float((logits_stock - logits_new).abs().max()),
                "option_logits_stock": logits_stock[pair[0]].tolist(),
                "option_logits_linear_backward": logits_new[pair[0]].tolist(),
                "grad_norm_stock": float(grad_stock.norm()),
                "grad_norm_linear_backward": float(grad_new.norm()),
                "grad_cosine_stock_vs_stock": float(cosine(grad_stock, grad_again, dim=0)),
                "grad_cosine_stock_vs_linear_backward": float(cosine(grad_stock, grad_new, dim=0)),
                "grad_rel_diff_stock_vs_linear_backward": float((grad_stock - grad_new).norm() / grad_stock.norm()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

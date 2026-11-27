"""Model-side pieces of the decision model, shared by training and inference.

`train.decision` and `guard.backends.DecisionScorer` both go through this
module, so the text the model sees, the position the answer is read from and
the way the adapter is attached are the same in both.

Facts about `Qwen/Qwen3.5-4B` this module depends on (checked 2026-11-27 with
transformers 5.24.1, revision 851bf6e8):

- The repository is a vision-language checkpoint (`Qwen3_5ForConditionalGeneration`).
  `AutoModelForCausalLM` loads its language model alone as `Qwen3_5ForCausalLM`
  (4.21B parameters, 7.9 GB in bf16) with no missing keys; the vision tower is
  skipped.
- The chat template thinks by default: the generation prompt ends with
  "<think>\\n" and the next token is reasoning text. Only `enable_thinking=False`
  ends it with "<think>\\n\\n</think>\\n\\n", after which the next token is the
  answer. `DEFAULT_CHAT_TEMPLATE_KWARGS` sets it.
- 24 of the 32 layers are recurrent (Gated DeltaNet), 8 are attention layers.
  Rows are therefore padded on the RIGHT and the answer is read at the last
  real token of each row: nothing after a position can reach it, so padding
  cannot change a score. With left padding the result would depend on how the
  recurrent layers and the position ids treat leading pad tokens.
- "A" and "B" are single tokens (32, 33) and are what the model emits right
  after the generation prompt (no leading space).

torch, transformers and peft are imported inside the functions: importing this
module needs none of them.
"""
from __future__ import annotations

from typing import Sequence

from guard.prompt import OptionLayout, build_prompt, chat_messages, single_token_id

DEFAULT_CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}

# Scratch-pad openers of chat templates. A rendered prompt that ends inside one
# would be read at a reasoning position, not at the answer position.
_THINK_OPENERS = ("<think>",)


def ends_in_open_think(rendered: str) -> bool:
    """True if the rendered prompt stops inside an unclosed thinking block."""
    return rendered.rstrip().endswith(_THINK_OPENERS)


def render(
    tokenizer,
    record: dict,
    mode: str,
    layout: OptionLayout,
    chat_template_kwargs: dict | None = None,
) -> str:
    """Full model input for one record: chat template around the JSON prompt."""
    kwargs = DEFAULT_CHAT_TEMPLATE_KWARGS if chat_template_kwargs is None else chat_template_kwargs
    prompt = build_prompt(record, mode=mode, layout=layout)
    text = tokenizer.apply_chat_template(
        chat_messages(prompt), tokenize=False, add_generation_prompt=True, **kwargs
    )
    if ends_in_open_think(text):
        raise ValueError(
            "the chat template left a thinking block open; the next token would be "
            "reasoning text, not the option code (pass enable_thinking=False)"
        )
    return text


def option_token_ids(tokenizer, codes: Sequence[str]) -> dict[str, int]:
    """Token id of every option code. Each code must be exactly one token."""

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    return {code: single_token_id(encode, code) for code in codes}


def pair_ids(layout: OptionLayout, code_ids: dict[str, int]) -> tuple[int, int]:
    """(benign token id, injection token id) for a layout.

    The benign logit comes first so that the class index equals the label
    (0 benign, 1 injection).
    """
    return code_ids[layout.benign_code], code_ids[layout.injection_code]


def length_sorted_batches(lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    """Indices grouped into batches of similar length (shortest first)."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


def load_tokenizer(model: str, revision: str | None = None):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    tokenizer.padding_side = "right"  # see the module docstring
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def resolve_commit(model: str, revision: str | None = None) -> str | None:
    """Commit hash of the cached hub snapshot that `model` resolves to, if any."""
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(model, revision=revision, local_files_only=True)
    except Exception:  # a local directory, or nothing cached
        return None
    return path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def load_base_model(model: str, revision: str | None = None, dtype: str = "bfloat16"):
    """The causal LM in `dtype`, on the CPU, in eval mode."""
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        model, revision=revision, dtype=getattr(torch, dtype)
    ).eval()


def attach_adapter(lm, adapter: str):
    """Attach a trained LoRA adapter without merging it.

    The adapter weights stay in float32 next to the bf16 base weights, exactly
    as during training (peft casts the LoRA branch back to the layer's dtype).
    Merging would add the update into bf16 weights and round most of it away.
    """
    from peft import PeftModel

    return PeftModel.from_pretrained(lm, adapter).eval()


def encode_batch(tokenizer, texts: Sequence[str]) -> dict:
    """Right-padded batch of rendered prompts. The template wrote the special tokens."""
    if tokenizer.padding_side != "right":
        raise ValueError("decision prompts must be padded on the right")
    return tokenizer(list(texts), return_tensors="pt", padding=True, add_special_tokens=False)


def last_token_logits(model, input_ids, attention_mask):
    """Next-token logits after the last real token of every row: (batch, vocab).

    The LM head is applied to that one position only (`logits_to_keep`), not to
    the whole sequence: full logits for an 8k-token prompt would be a
    (8192, 248320) tensor, 4 GB in bf16. No cache is built.
    """
    last = attention_mask.sum(dim=1, keepdim=True) - 1  # (batch, 1), rows are right-padded
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        logits_to_keep=last,
    )
    return out.logits[:, 0, :]


def option_pair_logits(model, input_ids, attention_mask, pairs):
    """Logits of the two option tokens of every row, float32, (batch, 2).

    `pairs` is a (batch, 2) tensor of token ids, `pair_ids` order: column 0
    benign, column 1 injection. softmax(...)[:, 1] is the injection probability
    and the cross-entropy target is the label.
    """
    logits = last_token_logits(model, input_ids, attention_mask)
    return logits.gather(1, pairs).float()

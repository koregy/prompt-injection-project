"""Masked-LM pieces of the A-decision condition, shared by training and inference.

A-decision asks ModernBERT-large the D-basic question in plain text and reads
the answer at one mask (plan v7, "Separating format from backbone"). `train.encoder`
(readout `mask_options`) and `guard.backends.MaskedLMScorer` both go through
this module.

The input is the D-basic JSON prompt from `guard.prompt.build_prompt` without a
chat template:

    <SYSTEM_INSTRUCTION>

    <JSON prompt>

    Answer: [MASK]

and the tokenizer adds [CLS] ... [SEP] around it. Facts about
`answerdotai/ModernBERT-large` this depends on (checked 2026-11-28,
transformers 5.24.1):

- "[MASK]" absorbs the space before it: "Answer: [MASK]" is
  [CLS] Answer : [MASK] [SEP], and "Answer: A" is [CLS] Answer : ĠA [SEP].
  The token that fills the mask is therefore the code WITH a leading space
  (" A" = 329, " B" = 378), not the bare code ("A" = 34).
- " A" and " B" are single tokens.

An input longer than `max_length` raises instead of being truncated: the mask
is at the end and truncation would cut it off.

torch is imported inside the functions.
"""
from __future__ import annotations

from typing import Sequence

from guard.prompt import SYSTEM_INSTRUCTION, OptionLayout, build_prompt, single_token_id

ANSWER_PREFIX = "Answer:"


def render(record: dict, mode: str, layout: OptionLayout, mask_token: str) -> str:
    """Plain-text input with one mask as the answer slot."""
    prompt = build_prompt(record, mode=mode, layout=layout)
    return f"{SYSTEM_INSTRUCTION}\n\n{prompt.text}\n\n{ANSWER_PREFIX} {mask_token}"


def option_token_ids(tokenizer, codes: Sequence[str]) -> dict[str, int]:
    """Token id that fills the mask for every code (the code after a space)."""

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    return {code: single_token_id(encode, " " + code) for code in codes}


def encode_batch(tokenizer, texts: Sequence[str], max_length: int):
    """Padded batch and the mask position of every row.

    Raises if a row is longer than `max_length` or does not hold exactly one
    mask (content that itself contains "[MASK]" would give two).
    """
    import torch

    encoded = tokenizer(list(texts), return_tensors="pt", padding=True, add_special_tokens=True)
    lengths = encoded["attention_mask"].sum(dim=1)
    if int(lengths.max()) > max_length:
        raise ValueError(f"input has {int(lengths.max())} tokens, max_length is {max_length}")
    is_mask = encoded["input_ids"] == tokenizer.mask_token_id
    counts = is_mask.sum(dim=1)
    if bool((counts != 1).any()):
        raise ValueError(f"every input needs exactly one mask token, got counts {counts.tolist()}")
    positions = is_mask.int().argmax(dim=1)
    return encoded, positions.to(torch.long)


def mask_option_logits(model, input_ids, attention_mask, positions, pairs):
    """Logits of the two option tokens at the mask of every row, float32, (batch, 2).

    `pairs` is (batch, 2), column 0 benign, column 1 injection (the order of
    `guard.decision.pair_ids`). The MLM head runs on the mask position only.
    """
    import torch

    hidden = model.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    at_mask = hidden[rows, positions]
    logits = model.decoder(model.head(at_mask))
    return logits.gather(1, pairs).float()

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

# Input formats of the causal LM (plan v7, "Separating format from backbone"):
#   prompt  the chat template around the JSON prompt (D-basic, judge, Q-head+prompt)
#   raw     the content alone, followed by RAW_END_TOKEN (Q-head)
INPUT_FORMATS = ("prompt", "raw")

# Readouts: the next-token logits of the two option codes (decision model), or
# a new linear head on the hidden state of the last real token (Q-head).
READOUTS = ("option_logits", "head")

# Appended to raw content. Qwen3.5 has no BOS token; "<|endoftext|>" is the
# document separator of its pretraining, so the last real token, where the head
# reads, is the same token for every input and comes after the whole content.
RAW_END_TOKEN = "<|endoftext|>"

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
    system: str | None = None,
) -> str:
    """Full model input for one record: chat template around the JSON prompt.

    `system` replaces the system instruction (reason-then-verdict judge only).
    """
    kwargs = DEFAULT_CHAT_TEMPLATE_KWARGS if chat_template_kwargs is None else chat_template_kwargs
    prompt = build_prompt(record, mode=mode, layout=layout)
    messages = chat_messages(prompt) if system is None else chat_messages(prompt, system)
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **kwargs
    )
    if ends_in_open_think(text):
        raise ValueError(
            "the chat template left a thinking block open; the next token would be "
            "reasoning text, not the option code (pass enable_thinking=False)"
        )
    return text


def render_raw(record: dict) -> str:
    """Raw-content input (Q-head): the content and the end token, nothing else."""
    content = record.get("content")
    if not isinstance(content, str):
        raise TypeError(f"content must be a string, got {type(content).__name__}")
    return content + RAW_END_TOKEN


def render_input(
    tokenizer,
    record: dict,
    input_format: str,
    mode: str,
    layout: OptionLayout,
    chat_template_kwargs: dict | None = None,
) -> str:
    """Model input for one record in the given input format."""
    if input_format == "prompt":
        return render(tokenizer, record, mode, layout, chat_template_kwargs)
    if input_format == "raw":
        return render_raw(record)
    raise ValueError(f"unknown input_format {input_format!r}, expected one of {INPUT_FORMATS}")


def check_raw_end_token(tokenizer) -> int:
    """Id of RAW_END_TOKEN; it must be one special token of the tokenizer."""
    ids = tokenizer.encode(RAW_END_TOKEN, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{RAW_END_TOKEN!r} is not a single token for this tokenizer")
    return int(ids[0])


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
    """Commit hash of the cached hub snapshot that `model` resolves to, if any.

    Read from the cached `config.json`: a snapshot cached only in part (the
    files a model load needs, without the repo's ONNX exports and the like)
    still resolves; `snapshot_download(local_files_only=True)` refuses those.
    """
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(model, "config.json", revision=revision)
    except Exception:  # a local directory, or not a hub id
        return None
    if not isinstance(path, str):  # nothing cached for that revision
        return None
    return path.replace("\\", "/").rsplit("/", 2)[-2]  # .../snapshots/<commit>/config.json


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


def _decoder(model):
    """The transformer body (final norm included) of a causal LM, LoRA layers in place."""
    if hasattr(model, "get_base_model"):  # a PeftModel; LoRA is injected into the base modules
        model = model.get_base_model()
    return model.get_decoder()


def last_hidden_state(model, input_ids, attention_mask):
    """Final hidden state (after the last norm) at the last real token: (batch, hidden).

    The LM head is not run. Rows are right-padded, as for `last_token_logits`.
    """
    import torch

    last = attention_mask.sum(dim=1) - 1
    hidden = _decoder(model)(
        input_ids=input_ids, attention_mask=attention_mask, use_cache=False
    ).last_hidden_state
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


def new_head(hidden_size: int, std: float):
    """Linear classifier (benign, injection) for the Q-head conditions, float32.

    Same shape and initialisation as transformers' `*ForSequenceClassification`
    heads of decoder LMs (`score`, no bias, normal(0, initializer_range)).
    Created after the seed is set, so it is fixed by the seed.
    """
    import torch

    head = torch.nn.Linear(hidden_size, 2, bias=False, dtype=torch.float32)
    torch.nn.init.normal_(head.weight, mean=0.0, std=std)
    return head


def head_logits(model, head, input_ids, attention_mask):
    """Class logits (batch, 2) of the head, float32; column 1 is injection."""
    hidden = last_hidden_state(model, input_ids, attention_mask)
    return head(hidden.float())


def save_head(head, path) -> None:
    import torch

    torch.save({"weight": head.weight.detach().cpu()}, path)


def load_head(path):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    weight = state["weight"]
    head = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=torch.float32)
    head.weight.data.copy_(weight.float())
    return head.eval()

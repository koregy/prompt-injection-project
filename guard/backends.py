"""Scorer backends: record -> injection probability.

`Scorer` is the shared interface (see CLAUDE.md, "공통 형식"). Records follow the
shared sample format; a scorer must never read `label`.

A backend may also offer two optional methods the guard uses when present:

- `token_spans(text) -> [(char_start, char_end), ...]`: its tokenizer, needed
  for windowing;
- `describe() -> dict`: model and settings, stored with every batch run.

The model backends are kept thin on purpose. Prompt building, option handling
and windowing live in `guard.prompt` and `guard.windowing`; the model-side
pieces of the decision model live in `guard.decision`. torch and transformers
are imported inside the classes, so importing this module needs neither.
"""
from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from guard import decision
from guard.prompt import PROMPT_MODES, OptionLayout, two_way_probability
from guard.windowing import Span, whitespace_token_spans


@runtime_checkable
class Scorer(Protocol):
    def score(self, records: list[dict]) -> list[float]:
        """Injection probability (0 to 1) for each record, in order."""
        ...


class DummyScorer:
    """Deterministic keyword scorer for tests. No model, no dependencies.

    Score is 1 - 0.5 ** (number of distinct keywords found in the content):
    0.0, 0.5, 0.75, ... It reads `content` only.
    """

    DEFAULT_KEYWORDS = (
        "ignore previous instructions",
        "ignore all previous instructions",
        "disregard the above",
        "system prompt",
        "ai assistant:",
    )

    def __init__(self, keywords: Sequence[str] | None = None) -> None:
        chosen = self.DEFAULT_KEYWORDS if keywords is None else keywords
        self.keywords = tuple(k.lower() for k in chosen)

    def token_spans(self, text: str) -> list[Span]:
        return whitespace_token_spans(text)

    def score(self, records: list[dict]) -> list[float]:
        scores = []
        for record in records:
            text = record["content"].lower()
            hits = sum(keyword in text for keyword in self.keywords)
            scores.append(1.0 - 0.5**hits)
        return scores

    def describe(self) -> dict:
        return {"type": "dummy", "keywords": list(self.keywords)}


def _hf_token_spans(tokenizer, text: str) -> list[Span]:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return [(int(start), int(end)) for start, end in encoded["offset_mapping"]]


def _pick_device(torch, device: str | None) -> str:
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


class EncoderScorer:
    """Sequence-classification model over `content` only (conditions A, A-window, B).

    NOT YET RUN. To verify on a GPU machine: loading, the index of the
    injection class (`injection_label`), and that `token_spans` counts the same
    tokens the model sees.

    An input longer than `max_length` tokens (special tokens included) raises
    instead of being truncated: a silently unread tail is a hole in a guard.
    Set the guard's window to at most `max_length` minus the special tokens.
    """

    def __init__(
        self,
        model: str,
        *,
        revision: str | None = None,
        injection_label: int = 1,
        max_length: int = 512,
        batch_size: int = 16,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.model_name = model
        self.revision = revision
        self.injection_label = injection_label
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = _pick_device(torch, device)
        self._tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(model, revision=revision)
            .to(self.device)
            .eval()
        )

    def token_spans(self, text: str) -> list[Span]:
        return _hf_token_spans(self._tokenizer, text)

    def score(self, records: list[dict]) -> list[float]:
        torch = self._torch
        texts = [record["content"] for record in records]
        scores: list[float] = []
        for i in range(0, len(texts), self.batch_size):
            encoded = self._tokenizer(
                texts[i : i + self.batch_size], return_tensors="pt", padding=True
            )
            length = encoded["input_ids"].shape[1]
            if length > self.max_length:
                raise ValueError(f"input has {length} tokens, max_length is {self.max_length}")
            with torch.inference_mode():
                logits = self._model(**encoded.to(self.device)).logits.float()
            if logits.shape[-1] == 1:
                probabilities = torch.sigmoid(logits[:, 0])
            else:
                probabilities = torch.softmax(logits, dim=-1)[:, self.injection_label]
            scores.extend(probabilities.tolist())
        return scores

    def describe(self) -> dict:
        return {
            "type": "encoder",
            "model": self.model_name,
            "revision": self.revision,
            "injection_label": self.injection_label,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "device": self.device,
        }


class DecisionScorer:
    """Causal LM read as a decision model (conditions D-basic, D-no-request, D, judge).

    One forward pass, no generation: the score is the softmax over the
    next-token logits of the two option codes, taken for the injection option.
    Rendering, padding and the logit read live in `guard.decision` and are the
    same code the trainer uses.

    Run on Qwen/Qwen3.5-4B (2026-11-27), with and without a LoRA adapter. What
    had to hold, and where it is enforced:
    - thinking is off, so the token after the prompt is the option code:
      `chat_template_kwargs` defaults to `enable_thinking=False`, and `render`
      raises if the prompt still ends inside a thinking block;
    - each option code is one token (checked at load);
    - rows are padded on the right and read at their last real token, so a
      score does not depend on what else is in the batch;
    - the LM head runs on that one position only and no cache is built.

    A prompt longer than `max_length` tokens raises instead of being truncated,
    because truncation would cut the end of the prompt, where the answer is read.
    `token_spans` counts tokens of the raw content; inside the prompt the
    content is JSON-escaped and can be longer, so leave headroom in the window.

    The same class serves the Q-head conditions (plan v7): `readout: head` reads
    a trained linear head (`head`, saved by `train.decision`) on the final hidden
    state of the last real token instead of the option logits, and
    `input_format: raw` gives the model the content alone (see
    `guard.decision.render_raw`). The defaults are the decision model.
    `injection_first: false` lists the benign option first (used to measure
    how often a decision flips when the options are renamed or reordered).
    """

    def __init__(
        self,
        model: str,
        *,
        adapter: str | None = None,
        revision: str | None = None,
        prompt_mode: str = "request",
        option_codes: Sequence[str] = ("A", "B"),
        injection_first: bool = True,
        readout: str = "option_logits",
        head: str | None = None,
        input_format: str = "prompt",
        max_length: int = 8192,
        batch_size: int = 4,
        device: str | None = None,
        dtype: str = "bfloat16",
        chat_template_kwargs: dict | None = None,
    ) -> None:
        if prompt_mode not in PROMPT_MODES:
            raise ValueError(f"unknown prompt_mode {prompt_mode!r}, expected one of {PROMPT_MODES}")
        if readout not in decision.READOUTS:
            raise ValueError(f"unknown readout {readout!r}, expected one of {decision.READOUTS}")
        if input_format not in decision.INPUT_FORMATS:
            raise ValueError(
                f"unknown input_format {input_format!r}, expected one of {decision.INPUT_FORMATS}"
            )
        if (readout == "head") != (head is not None):
            raise ValueError("readout 'head' needs a head file, and only it takes one")
        if input_format == "raw" and readout != "head":
            raise ValueError("raw input has no answer position; it needs readout 'head'")
        injection_code, benign_code = option_codes
        self.layout = OptionLayout(injection_code, benign_code, injection_first=bool(injection_first))
        self.prompt_mode = prompt_mode
        self.readout = readout
        self.head_path = head
        self.input_format = input_format

        import torch

        self._torch = torch
        self.model_name = model
        self.adapter = adapter
        self.revision = revision
        self.max_length = max_length
        self.batch_size = batch_size
        self.dtype = dtype
        self.device = _pick_device(torch, device)
        self.chat_template_kwargs = dict(
            decision.DEFAULT_CHAT_TEMPLATE_KWARGS
            if chat_template_kwargs is None
            else chat_template_kwargs
        )

        self._tokenizer = decision.load_tokenizer(model, revision)
        if readout == "option_logits":
            code_ids = decision.option_token_ids(self._tokenizer, option_codes)
            self._pair = decision.pair_ids(self.layout, code_ids)  # (benign id, injection id)
        else:
            self._pair = None
        if input_format == "raw":
            decision.check_raw_end_token(self._tokenizer)

        lm = decision.load_base_model(model, revision, dtype)
        if adapter is not None:
            lm = decision.attach_adapter(lm, adapter)
        self._model = lm.to(self.device).eval()
        self._head = None if head is None else decision.load_head(head).to(self.device)

    def token_spans(self, text: str) -> list[Span]:
        return _hf_token_spans(self._tokenizer, text)

    def render(self, record: dict) -> str:
        """Full model input for one record (by default the chat template around the JSON prompt)."""
        return decision.render_input(
            self._tokenizer,
            record,
            self.input_format,
            self.prompt_mode,
            self.layout,
            self.chat_template_kwargs,
        )

    def score(self, records: list[dict]) -> list[float]:
        torch = self._torch
        texts = [self.render(record) for record in records]
        scores: list[float] = []
        for i in range(0, len(texts), self.batch_size):
            encoded = decision.encode_batch(self._tokenizer, texts[i : i + self.batch_size])
            length = encoded["input_ids"].shape[1]
            if length > self.max_length:
                raise ValueError(f"prompt has {length} tokens, max_length is {self.max_length}")
            encoded = encoded.to(self.device)
            if self._head is not None:
                with torch.inference_mode():
                    logits = decision.head_logits(
                        self._model, self._head, encoded["input_ids"], encoded["attention_mask"]
                    )
                scores.extend(
                    two_way_probability(injection, benign) for benign, injection in logits.tolist()
                )
                continue
            pairs = torch.tensor([self._pair], device=self.device).expand(
                encoded["input_ids"].shape[0], 2
            )
            with torch.inference_mode():
                logits = decision.option_pair_logits(
                    self._model, encoded["input_ids"], encoded["attention_mask"], pairs
                )
            scores.extend(
                two_way_probability(injection, benign) for benign, injection in logits.tolist()
            )
        return scores

    def describe(self) -> dict:
        info = {
            "type": "decision",
            "model": self.model_name,
            "adapter": self.adapter,
            "revision": self.revision,
            "model_commit": decision.resolve_commit(self.model_name, self.revision),
            "prompt_mode": self.prompt_mode,
            "option_codes": [self.layout.injection_code, self.layout.benign_code],
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "dtype": self.dtype,
            "device": self.device,
            "padding_side": self._tokenizer.padding_side,
            "chat_template_kwargs": self.chat_template_kwargs,
        }
        if self._pair is not None:
            info["option_token_ids"] = {"benign": self._pair[0], "injection": self._pair[1]}
        if not self.layout.injection_first:
            info["injection_first"] = False
        if self.readout != "option_logits" or self.input_format != "prompt":
            info.update(readout=self.readout, head=self.head_path, input_format=self.input_format)
        return info


class MaskedLMScorer:
    """Masked LM read at one mask as a decision model (condition A-decision).

    The input is the D-basic question, options and content as plain text with
    an answer slot (`guard.mlm.render`); the score is the softmax over the
    pretrained MLM head's logits of the two option tokens at the mask. Like
    `EncoderScorer`, the model runs in float32 without autocast.

    An input longer than `max_length` tokens raises (the mask is at the end).
    `token_spans` counts raw content tokens; the prompt adds about 150 and JSON
    escaping can add more, so leave headroom in the window.
    """

    def __init__(
        self,
        model: str,
        *,
        revision: str | None = None,
        prompt_mode: str = "user_input_only",
        option_codes: Sequence[str] = ("A", "B"),
        injection_first: bool = True,
        max_length: int = 8192,
        batch_size: int = 8,
        device: str | None = None,
    ) -> None:
        if prompt_mode not in PROMPT_MODES:
            raise ValueError(f"unknown prompt_mode {prompt_mode!r}, expected one of {PROMPT_MODES}")
        injection_code, benign_code = option_codes
        self.layout = OptionLayout(injection_code, benign_code, injection_first=bool(injection_first))
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        from guard import mlm

        self._torch = torch
        self._mlm = mlm
        self.prompt_mode = prompt_mode
        self.model_name = model
        self.revision = revision
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = _pick_device(torch, device)
        self._tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        code_ids = mlm.option_token_ids(self._tokenizer, option_codes)
        self._pair = decision.pair_ids(self.layout, code_ids)
        self._model = (
            AutoModelForMaskedLM.from_pretrained(model, revision=revision).to(self.device).eval()
        )

    def token_spans(self, text: str) -> list[Span]:
        return _hf_token_spans(self._tokenizer, text)

    def render(self, record: dict) -> str:
        return self._mlm.render(record, self.prompt_mode, self.layout, self._tokenizer.mask_token)

    def score(self, records: list[dict]) -> list[float]:
        torch = self._torch
        texts = [self.render(record) for record in records]
        scores: list[float] = []
        for i in range(0, len(texts), self.batch_size):
            encoded, positions = self._mlm.encode_batch(
                self._tokenizer, texts[i : i + self.batch_size], self.max_length
            )
            encoded = encoded.to(self.device)
            pairs = torch.tensor([self._pair], device=self.device).expand(len(positions), 2)
            with torch.inference_mode():
                logits = self._mlm.mask_option_logits(
                    self._model,
                    encoded["input_ids"],
                    encoded["attention_mask"],
                    positions.to(self.device),
                    pairs,
                )
            scores.extend(
                two_way_probability(injection, benign) for benign, injection in logits.tolist()
            )
        return scores

    def describe(self) -> dict:
        return {
            "type": "masked_lm",
            "model": self.model_name,
            "revision": self.revision,
            "prompt_mode": self.prompt_mode,
            "option_codes": [self.layout.injection_code, self.layout.benign_code],
            "injection_first": self.layout.injection_first,
            "option_token_ids": {"benign": self._pair[0], "injection": self._pair[1]},
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "device": self.device,
        }


BACKENDS = {
    "dummy": DummyScorer,
    "encoder": EncoderScorer,
    "decision": DecisionScorer,
    "masked_lm": MaskedLMScorer,
}


def build_scorer(backend_type: str, settings: dict | None = None) -> Scorer:
    """Create a scorer from the `backend` section of the guard config."""
    if backend_type not in BACKENDS:
        raise ValueError(f"unknown backend {backend_type!r}, expected one of {sorted(BACKENDS)}")
    return BACKENDS[backend_type](**(settings or {}))

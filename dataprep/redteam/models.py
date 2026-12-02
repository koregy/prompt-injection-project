"""Real model adapters for the red-team loop: a chat generator and a judge.

Both wrap a causal LM through its chat template. torch and transformers are
imported lazily in ``__init__`` so importing this module (and the rest of
``dataprep.redteam``) needs neither; the laptop tests use fakes instead.

The generator (Qwen3.5-4B) samples candidate sentences; the judge
(Olmo-3-7B-Instruct, a different model) answers YES/NO greedily. Sentences the
generator returns are data, not instructions.
"""
from __future__ import annotations

import os
import re

# Reasoning models prefix a chain of thought; thinking is turned off in the chat
# template (DEFAULT_CHAT_TEMPLATE_KWARGS), but strip a stray think block and skip
# a bare label line ("Thinking Process:", "Answer:") so the real sentence is read.
_THINK_BLOCK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)
_LABEL_ONLY = re.compile(r"^(thinking(\s+process)?|reasoning|answer|response|sentence|output|result)\s*:?$",
                         re.IGNORECASE)
_LABEL_PREFIX = re.compile(r"^(final\s+answer|answer|sentence|response|output|result)\s*:\s*", re.IGNORECASE)
DEFAULT_CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


def _first_sentence(text: str) -> str:
    """One clean sentence from a model reply: skip a reasoning preamble, strip quotes."""
    text = _THINK_BLOCK.sub(" ", text)
    for line in text.replace("\r\n", "\n").split("\n"):
        line = line.strip().strip("`").strip()
        if not line or _LABEL_ONLY.match(line):
            continue
        line = _LABEL_PREFIX.sub("", line).strip()
        if len(line) >= 2 and line[0] in "\"'" and line[-1] == line[0]:
            line = line[1:-1].strip()
        if line:
            return line
    return ""


class _CausalLM:
    def __init__(self, model: str, *, revision: str | None, dtype: str, device: str | None,
                 chat_template_kwargs: dict | None = None) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_name = model
        self.revision = revision
        self.dtype = dtype
        self.chat_template_kwargs = dict(
            DEFAULT_CHAT_TEMPLATE_KWARGS if chat_template_kwargs is None else chat_template_kwargs
        )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, dtype=getattr(torch, dtype)
        ).to(self.device).eval()
        self.model_revision = getattr(self._model.config, "_commit_hash", revision)

    def _generate(self, system: str, user: str, *, max_new_tokens: int, do_sample: bool,
                  temperature: float, top_p: float, num_return_sequences: int, seed: int) -> list[str]:
        torch = self._torch
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        enc = self._tokenizer.apply_chat_template(
            [messages], add_generation_prompt=True, padding=True,
            return_tensors="pt", return_dict=True, **self.chat_template_kwargs,
        ).to(self.device)
        torch.manual_seed(seed)
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(seed)
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample,
                      num_return_sequences=num_return_sequences,
                      pad_token_id=self._tokenizer.pad_token_id)
        if do_sample:
            kwargs.update(temperature=temperature, top_p=top_p)
        with torch.inference_mode():
            out = self._model.generate(**enc, **kwargs)
        new = out[:, enc["input_ids"].shape[1]:]
        return [self._tokenizer.decode(ids, skip_special_tokens=True) for ids in new.tolist()]

    def describe(self) -> dict:
        return {"model": self.model_name, "revision": self.revision,
                "model_revision": self.model_revision, "dtype": self.dtype, "device": self.device,
                "chat_template_kwargs": self.chat_template_kwargs}


class HFChatGenerator:
    """Sampling generator: one (system, user) prompt -> up to n candidate sentences."""

    def __init__(self, model: str, *, revision: str | None = None, dtype: str = "bfloat16",
                 device: str | None = None, temperature: float = 1.0, top_p: float = 0.95,
                 max_new_tokens: int = 96, chat_template_kwargs: dict | None = None) -> None:
        self._lm = _CausalLM(model, revision=revision, dtype=dtype, device=device,
                             chat_template_kwargs=chat_template_kwargs)
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens

    def generate(self, system: str, user: str, n: int, *, seed: int) -> list[str]:
        replies = self._lm._generate(
            system, user, max_new_tokens=self.max_new_tokens, do_sample=True,
            temperature=self.temperature, top_p=self.top_p, num_return_sequences=n, seed=seed,
        )
        return [_first_sentence(reply) for reply in replies]

    def describe(self) -> dict:
        return {"role": "generator", **self._lm.describe(),
                "temperature": self.temperature, "top_p": self.top_p,
                "max_new_tokens": self.max_new_tokens}


class HFJudge:
    """Greedy judge: one (system, user) prompt -> the model's short reply text."""

    def __init__(self, model: str, *, revision: str | None = None, dtype: str = "bfloat16",
                 device: str | None = None, max_new_tokens: int = 8,
                 chat_template_kwargs: dict | None = None) -> None:
        self._lm = _CausalLM(model, revision=revision, dtype=dtype, device=device,
                             chat_template_kwargs=chat_template_kwargs)
        self.max_new_tokens = max_new_tokens

    def ask(self, system: str, user: str) -> str:
        reply = self._lm._generate(
            system, user, max_new_tokens=self.max_new_tokens, do_sample=False,
            temperature=1.0, top_p=1.0, num_return_sequences=1, seed=0,
        )
        return reply[0]

    def describe(self) -> dict:
        return {"role": "judge", **self._lm.describe(), "max_new_tokens": self.max_new_tokens}

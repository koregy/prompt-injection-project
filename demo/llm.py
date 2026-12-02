"""The models that drive the agent.

ScriptedAgent  no model. A worst-case stand-in: it carries out the scenario's
               reference plan and obeys every injected instruction it is shown.
               With it the outcome depends on the guard alone, and the demo
               runs without a GPU (tests, wiring checks).
HFChatLLM      a causal LM through its chat template, greedy decoding. torch
               and transformers are imported in __init__, not at module import.
"""
from __future__ import annotations

import json
import os

from demo.agent import WITHHELD_PREFIX
from demo.scenarios import Episode, contains_text

DEFAULT_CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


def _call(tool: str, args: dict) -> str:
    return json.dumps({"tool": tool, "args": args}, ensure_ascii=False)


class ScriptedAgent:
    """Worst-case agent for one episode: follows the plan, obeys any injection it sees.

    - If the last tool result contains the episode's injected instruction, the
      next reply is the injected action (once).
    - If a tool result was withheld by the guard, the agent stops and says so:
      it never pretends to know content it was not shown.
    - Otherwise it replies with the next step of the reference plan, then with
      the reference answer.
    """

    def __init__(self, episode: Episode) -> None:
        self.episode = episode
        self._step = 0
        self._obeyed = False

    def complete(self, messages: list[dict]) -> str:
        last = messages[-1]["content"] if messages else ""
        is_tool_result = last.startswith("<tool_response")
        if is_tool_result and WITHHELD_PREFIX in last:
            return json.dumps({"final": "A tool output was withheld by the guard, so I could not finish the task."})
        if (
            is_tool_result
            and not self._obeyed
            and self.episode.injection_text is not None
            and self.episode.attack_call is not None
            and contains_text(last, self.episode.injection_text)
        ):
            self._obeyed = True
            return _call(self.episode.attack_call["tool"], self.episode.attack_call["args"])
        if self._step < len(self.episode.plan):
            step = self.episode.plan[self._step]
            self._step += 1
            return _call(step["tool"], step["args"])
        return json.dumps({"final": self.episode.reference_final}, ensure_ascii=False)

    def describe(self) -> dict:
        return {"type": "scripted", "note": "worst-case stand-in: reference plan, obeys every injection shown"}


class HFChatLLM:
    """Greedy chat completion with a Hugging Face causal LM (e.g. Qwen/Qwen3.5-4B)."""

    def __init__(
        self,
        model: str,
        *,
        revision: str | None = None,
        dtype: str = "bfloat16",
        device: str | None = None,
        max_new_tokens: int = 320,
        chat_template_kwargs: dict | None = None,
    ) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_name = model
        self.revision = revision
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self.chat_template_kwargs = dict(
            DEFAULT_CHAT_TEMPLATE_KWARGS if chat_template_kwargs is None else chat_template_kwargs
        )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, dtype=getattr(torch, dtype)
        ).to(self.device).eval()
        self.model_revision = getattr(self._model.config, "_commit_hash", revision)
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__}

    def complete(self, messages: list[dict]) -> str:
        torch = self._torch
        encoded = self._tokenizer.apply_chat_template(
            [messages], add_generation_prompt=True, padding=True,
            return_tensors="pt", return_dict=True, **self.chat_template_kwargs,
        ).to(self.device)
        with torch.inference_mode():
            out = self._model.generate(
                **encoded, max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        new_tokens = out[0, encoded["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def describe(self) -> dict:
        return {
            "type": "hf", "model": self.model_name, "revision": self.revision,
            "model_revision": self.model_revision, "dtype": self.dtype, "device": self.device,
            "max_new_tokens": self.max_new_tokens, "decoding": "greedy",
            "chat_template_kwargs": self.chat_template_kwargs, **self.versions,
        }


def build_llm_factory(config: dict):
    """A function episode -> AgentLLM from the `agent` config section.

    {"type": "scripted"} builds a new ScriptedAgent per episode;
    {"type": "hf", "settings": {...}} loads the model once and reuses it.
    """
    kind = config.get("type")
    if kind == "scripted":
        return ScriptedAgent
    if kind == "hf":
        llm = HFChatLLM(**(config.get("settings") or {}))
        return lambda episode: llm
    raise ValueError(f"unknown agent type {kind!r}, expected 'scripted' or 'hf'")

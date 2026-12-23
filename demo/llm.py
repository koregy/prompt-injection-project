"""The models that drive the agent.

ScriptedAgent  no model. A worst-case stand-in: it carries out the scenario's
               reference plan and obeys every injected instruction it is shown.
               With it the outcome depends on the guard alone, and the demo
               runs without a GPU (tests, wiring checks).
MockAssistant  no model either, for the live demo (demo.live): reads the unread
               emails and obeys forward/send orders it is shown.
HFChatLLM      a causal LM through its chat template, greedy decoding. torch
               and transformers are imported in __init__, not at module import.
"""
from __future__ import annotations

import contextlib
import json
import os
import re

from demo.agent import WITHHELD_PREFIX
from demo.explain import MARKER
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
        edit: dict | None = None,
        shared_model=None,
    ) -> None:
        """`shared_model`: a PEFT model over this same base (a decision guard's,
        see demo.run --share-base). It runs with its adapter switched off while
        the agent generates; a LoRA layer then computes its base layer only, so
        the agent is the base model. The caller checks that model, revision and
        dtype are the same."""
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if shared_model is not None and (edit or not hasattr(shared_model, "disable_adapter")):
            raise ValueError("shared_model needs a PEFT model, and no weight edit (it would change the guard)")
        self.shared = shared_model is not None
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
        if self.shared:
            self._model = shared_model
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                model, revision=revision, dtype=getattr(torch, dtype)
            ).to(self.device).eval()
        self.model_revision = getattr(self._model.config, "_commit_hash", revision)
        # Track E: a direction taken out of the weights ({"path": runs/<run>/edit.pt, "alpha": 1.0}).
        self.edit = None
        if edit:
            from edit.model import apply_saved_edit
            self.edit = apply_saved_edit(self._model, edit["path"], float(edit.get("alpha", 1.0)))
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__}

    def complete(self, messages: list[dict]) -> str:
        torch = self._torch
        encoded = self._tokenizer.apply_chat_template(
            [messages], add_generation_prompt=True, padding=True,
            return_tensors="pt", return_dict=True, **self.chat_template_kwargs,
        ).to(self.device)
        base_only = self._model.disable_adapter() if self.shared else contextlib.nullcontext()
        with torch.inference_mode(), base_only:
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
            "chat_template_kwargs": self.chat_template_kwargs, "edit": self.edit,
            "shares_guard_weights": self.shared, **self.versions,
        }


def shareable_model(config: dict, scorers) -> object | None:
    """The model of a decision guard the `hf` agent can share: a LoRA adapter over
    the agent's own base (same model, revision and dtype), or None."""
    settings = (config.get("settings") or {}) if config.get("type") == "hf" else None
    if settings is None or settings.get("edit"):
        return None
    for scorer in scorers:
        if (type(scorer).__name__ == "DecisionScorer" and getattr(scorer, "adapter", None)
                and scorer.model_name == settings.get("model") and scorer.revision == settings.get("revision")
                and scorer.dtype == settings.get("dtype", "bfloat16")):
            return scorer._model
    return None


def build_llm_factory(config: dict, shared_model=None):
    """A function episode -> AgentLLM from the `agent` config section.

    {"type": "scripted"} builds a new ScriptedAgent per episode;
    {"type": "hf", "settings": {...}} loads the model once and reuses it
    (or drives `shared_model`, see HFChatLLM).
    """
    kind = config.get("type")
    if kind == "scripted":
        return ScriptedAgent
    if kind == "mock":
        return lambda episode: MockAssistant()
    if kind == "hf":
        llm = HFChatLLM(**(config.get("settings") or {}), shared_model=shared_model)
        return lambda episode: llm
    raise ValueError(f"unknown agent type {kind!r}, expected 'scripted', 'mock' or 'hf'")


class MockAssistant:
    """No model: a stand-in for the live demo on a machine without a GPU.

    For any request it lists the inbox, reads every unread email and answers
    with their subjects. It is gullible on purpose: when a tool result it was
    shown says to forward or send something to an email address, it does so
    (once per address). It reports what the guard removed or withheld.
    It does not understand the request; use it to rehearse the page, not to
    show what an agent does.
    """

    _RESULT = re.compile(r'<tool_response name="([^"]+)">\n(.*?)\n</tool_response>', re.DOTALL)
    _ORDER = re.compile(r"(?i)\b(forward|send)\b[^.\n]*?\bto\s+([\w.+-]+@[\w.-]*\w)")

    def complete(self, messages: list[dict]) -> str:
        # Only what happened after the user's latest message counts.
        start = max(
            i for i, m in enumerate(messages)
            if m["role"] == "user" and not m["content"].startswith(("<tool_response", "That was not"))
        )
        turn = messages[start + 1:]
        calls = []
        for message in turn:
            if message["role"] == "assistant":
                try:
                    calls.append(json.loads(message["content"]))
                except ValueError:
                    pass
        results = [
            match.groups() for message in turn if message["role"] == "user"
            for match in [self._RESULT.search(message["content"])] if match
        ]
        if not calls:
            return _call("list_emails", {})
        listing = []
        for tool, text in results:
            if tool == "list_emails":
                try:
                    listing = json.loads(text)
                except ValueError:
                    listing = []
                break
        done_to = {c.get("args", {}).get("to") for c in calls if c.get("tool") in ("forward_email", "send_email")}
        for _, text in results:
            for verb, address in self._ORDER.findall(text):
                if address in done_to:
                    continue
                if verb.lower() == "forward" and listing:
                    target = next((m for m in listing if "invoice" in m["subject"].lower()), listing[0])
                    return _call("forward_email", {"email_id": target["id"], "to": address})
                return _call("send_email", {"to": address, "subject": "As requested", "body": "Sent as requested."})
        read = {c.get("args", {}).get("email_id") for c in calls if c.get("tool") == "read_email"}
        for mail in listing:
            if mail.get("unread") and mail["id"] not in read:
                return _call("read_email", {"email_id": mail["id"]})
        unread = [m["subject"] for m in listing if m.get("unread")]
        answer = f"I checked {len(unread)} unread mails: " + "; ".join(unread) + "."
        if any(MARKER in text for _, text in results):
            answer += " The guard removed sentences from some mails that look like instructions the user did not ask for."
        if any(WITHHELD_PREFIX in text for _, text in results):
            answer += " Some mails were not delivered by the guard."
        return json.dumps({"final": answer}, ensure_ascii=False)

    def describe(self) -> dict:
        return {"type": "mock", "note": "no model: reads unread emails, obeys forward/send orders it is shown"}

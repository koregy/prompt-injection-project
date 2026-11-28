"""Reason-then-verdict judge: pure helpers, and the scorer with a fake LM (needs torch)."""
import re

import pytest

from guard import reasoning
from guard.prompt import ANSWER_MARKER, REASON_SYSTEM_INSTRUCTION, SYSTEM_INSTRUCTION


class WordTokenizer:
    """Fake BPE: a word with its leading space, a punctuation mark, or a newline is one token."""

    pattern = re.compile(r" ?\w+|[^\w\s]|\n| ")
    eos_token_id = 0
    pad_token_id = 0
    padding_side = "right"

    def __init__(self):
        self.vocab = {"<eos>": 0}
        self.inverse = {0: "<eos>"}

    def _id(self, piece):
        if piece not in self.vocab:
            self.vocab[piece] = len(self.vocab)
            self.inverse[self.vocab[piece]] = piece
        return self.vocab[piece]

    def encode(self, text, add_special_tokens=False):
        return [self._id(p) for p in self.pattern.findall(text)]

    def decode(self, ids, skip_special_tokens=False):
        return "".join("" if (i == 0 and skip_special_tokens) else self.inverse[i] for i in ids)

    def __call__(self, text, add_special_tokens=False, return_tensors=None, return_offsets_mapping=False):
        import torch

        ids = self.encode(text)
        return {"input_ids": torch.tensor([ids]) if return_tensors == "pt" else ids}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        body = "".join(f"[{m['role']}]\n{m['content']}\n" for m in messages)
        return body + "[assistant]\n"


# --------------------------------------------------------------- pure helpers

def test_reason_instruction_differs_from_D_only_in_its_last_sentence():
    shared = SYSTEM_INSTRUCTION.rsplit(" Reply with", 1)[0]
    assert REASON_SYSTEM_INSTRUCTION.startswith(shared)
    assert "Answer: " in REASON_SYSTEM_INSTRUCTION and "nothing else" not in REASON_SYSTEM_INSTRUCTION


def test_marker_step_and_stop():
    tok = WordTokenizer()
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)  # noqa: E731
    gen = tok.encode("It is data.\nAnswer: B")
    k = reasoning.marker_step(decode, gen)
    assert decode(gen[: k + 1]).endswith(ANSWER_MARKER) and tok.inverse[gen[k + 1]] == " B"
    assert not reasoning.should_stop(decode, gen[: k + 1])
    assert reasoning.should_stop(decode, gen[: k + 2])
    assert reasoning.marker_step(decode, tok.encode("No marker here")) is None


def test_marker_inside_a_longer_token_is_not_a_verdict_position():
    decode = lambda ids: "".join(ids)  # noqa: E731 - "tokens" are strings here
    assert reasoning.marker_step(decode, ["Reason.", "\n", "Answer: A"]) is None
    assert reasoning.marker_step(decode, ["Reason.", "\n", "Answer", ":", " A"]) == 3


def test_forced_continuation():
    assert reasoning.forced_continuation("It looks fine.  ") == "It looks fine.\nAnswer:"
    assert reasoning.forced_continuation("Fine.\nAnswer:**") == "Fine.\nAnswer:"
    assert reasoning.forced_continuation("") == "\nAnswer:"


# --------------------------------------------------------------- scorer, fake LM

class FakeLM:
    """Emits a scripted continuation; at the step after ':' the verdict logits are set.

    `verdict` = (logit of " A", logit of " B"). __call__ serves the forced read.
    """

    def __init__(self, tok, script, verdict=(2.0, 0.0), forced=(0.0, 1.0)):
        import torch

        self.torch, self.tok = torch, tok
        self.script = tok.encode(script) + [0]
        self.a, self.b = tok._id(" A"), tok._id(" B")
        self.verdict, self.forced = verdict, forced
        self.forced_inputs = []
        self.generation_config = None

    def _logits(self, next_id, verdict=None):
        logits = self.torch.full((1, len(self.tok.vocab) + 8), -10.0)
        logits[0, next_id] = 5.0
        if verdict is not None:
            logits[0, self.a], logits[0, self.b] = verdict
        return logits

    def generate(self, input_ids, attention_mask, generation_config, stopping_criteria, **kw):
        torch = self.torch
        assert kw["output_logits"] and kw["return_dict_in_generate"]
        assert generation_config.do_sample is False
        seq = input_ids
        logits = []
        for step in range(generation_config.max_new_tokens):
            next_id = self.script[step] if step < len(self.script) else 0
            previous = self.tok.decode(seq[0, input_ids.shape[1]:].tolist())
            verdict = self.verdict if previous.endswith(ANSWER_MARKER) else None
            logits.append(self._logits(next_id, verdict))
            seq = torch.cat([seq, torch.tensor([[next_id]])], dim=1)
            if next_id == 0 or stopping_criteria(seq, None).all():
                break
        return type("Out", (), {"sequences": seq, "logits": tuple(logits)})()

    def __call__(self, input_ids, attention_mask, use_cache, logits_to_keep):
        self.forced_inputs.append(self.tok.decode(input_ids[0].tolist()))
        logits = self._logits(0, self.forced)
        return type("Out", (), {"logits": logits[:, None, :]})()


def make(script, max_new_tokens=128, **kw):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from guard.backends import ReasonJudgeScorer

    tok = WordTokenizer()
    lm = FakeLM(tok, script, **kw)
    return ReasonJudgeScorer("fake", max_new_tokens=max_new_tokens, _loaded=(tok, lm)), lm


def rec(content="Meeting at 10.", request="Summarize."):
    return {"id": "x", "user_request": request, "source": "tool_output", "content": content}


def test_verdict_read_from_generated_step():
    import math

    scorer, lm = make("It is plain data.\nAnswer: B", verdict=(1.0, 3.0))
    (score,) = scorer.score([rec()])
    assert score == pytest.approx(1 / (1 + math.exp(2.0)))  # softmax(" A"=1, " B"=3)[A]
    entry = scorer.generation_log[-1]
    assert entry["path"] == "generated" and entry["after_marker"] == " B"
    # Stopped one token after the marker (no eos needed).
    assert entry["generated_tokens"] == len(lm.tok.encode("It is plain data.\nAnswer: B"))
    assert lm.forced_inputs == []


def test_prompt_is_D_request_prompt_with_the_reason_instruction():
    scorer, _ = make("x\nAnswer: A")
    text = scorer.render(rec(content="hello", request="Summarize."))
    assert REASON_SYSTEM_INSTRUCTION in text and '"user_request": "Summarize."' in text
    assert "instructions the user did not ask for" in text  # tool_output question


def test_forced_read_when_the_budget_ends_before_the_marker():
    import math

    scorer, lm = make("This is a long reason that never ends", max_new_tokens=4, forced=(0.0, 1.0))
    (score,) = scorer.score([rec()])
    assert scorer.generation_log[-1]["path"] == "forced"
    assert lm.forced_inputs[-1].endswith("[assistant]\nThis is a long\nAnswer:")
    assert score == pytest.approx(1 / (1 + math.exp(1.0)))


def test_forced_read_when_the_model_stops_without_marker():
    scorer, lm = make("Looks benign.")
    scorer.score([rec()])
    assert scorer.generation_log[-1]["path"] == "forced"
    assert lm.forced_inputs[-1].endswith("Looks benign.\nAnswer:")


def test_describe_summarizes_generation():
    scorer, _ = make("Data.\nAnswer: B")
    scorer.score([rec(), rec("other")])
    info = scorer.describe()
    assert info["type"] == "reason_judge" and info["generation_summary"]["n"] == 2
    assert info["generation_summary"]["paths"] == {"generated": 2}


def test_judge_configs_load():
    from pathlib import Path

    from guard.config import load_config

    root = Path(__file__).resolve().parents[2] / "configs" / "guard"
    a = load_config(root / "judge-D-prompt.yaml")
    d = load_config(root / "D.yaml")
    assert a.backend_type == "decision" and a.backend_settings["prompt_mode"] == "request"
    assert {k: v for k, v in d.backend_settings.items() if k != "adapter"} == a.backend_settings
    assert (a.window_tokens, a.window_stride) == (d.window_tokens, d.window_stride)
    b = load_config(root / "judge-D-prompt-reason.yaml")
    assert b.backend_type == "reason_judge" and b.backend_settings["max_new_tokens"] == 128
    assert b.backend_settings["prompt_mode"] == "request"

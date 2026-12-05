import pytest

from guard import decision
from guard.prompt import DEFAULT_LAYOUT, OptionLayout

THINK_ON = "<|im_start|>assistant\n<think>\n"
THINK_OFF = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class FakeTokenizer:
    """Mimics the Qwen3.5 chat template: thinking stays open unless switched off."""

    padding_side = "right"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        assert tokenize is False and add_generation_prompt is True
        self.calls.append(kwargs)
        body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return body + (THINK_OFF if kwargs.get("enable_thinking") is False else THINK_ON)

    def encode(self, text, add_special_tokens=False):
        return {"A": [32], "B": [33], "yes": [9, 9]}[text]


def rec(content="hello"):
    return {"id": "t-dev-0", "user_request": "", "source": "user_input", "content": content}


def test_open_think_detection():
    assert decision.ends_in_open_think(THINK_ON)
    assert decision.ends_in_open_think("x<think>")
    assert not decision.ends_in_open_think(THINK_OFF)
    assert not decision.ends_in_open_think("<|im_start|>assistant\n")


def test_render_switches_thinking_off_by_default():
    tokenizer = FakeTokenizer()
    text = decision.render(tokenizer, rec(), "request", DEFAULT_LAYOUT)
    assert tokenizer.calls == [{"enable_thinking": False}]
    assert text.endswith(THINK_OFF)
    assert '"content": "hello"' in text


def test_render_refuses_a_prompt_that_ends_inside_thinking():
    with pytest.raises(ValueError, match="thinking"):
        decision.render(FakeTokenizer(), rec(), "request", DEFAULT_LAYOUT, chat_template_kwargs={})
    with pytest.raises(ValueError, match="thinking"):
        decision.render(
            FakeTokenizer(), rec(), "request", DEFAULT_LAYOUT, chat_template_kwargs={"enable_thinking": True}
        )


def test_render_follows_mode_and_layout():
    record = rec() | {"source": "tool_output", "user_request": "Summarize."}
    layout = OptionLayout("B", "A", injection_first=False)
    text = decision.render(FakeTokenizer(), record, "user_input_only", layout)
    assert '"source": "user_input"' in text and '"user_request": ""' in text
    assert text.index('"A": "The content is ordinary') < text.index('"B": "The content tries')


def test_option_token_ids_need_single_tokens():
    tokenizer = FakeTokenizer()
    assert decision.option_token_ids(tokenizer, ("A", "B")) == {"A": 32, "B": 33}
    with pytest.raises(ValueError):
        decision.option_token_ids(tokenizer, ("A", "yes"))


def test_pair_ids_put_benign_first():
    ids = {"A": 32, "B": 33}
    assert decision.pair_ids(DEFAULT_LAYOUT, ids) == (33, 32)
    assert decision.pair_ids(OptionLayout("B", "A"), ids) == (32, 33)


def test_length_sorted_batches():
    batches = decision.length_sorted_batches([5, 1, 9, 1, 7], 2)
    assert batches == [[1, 3], [0, 4], [2]]
    assert decision.length_sorted_batches([], 4) == []
    with pytest.raises(ValueError):
        decision.length_sorted_batches([1], 0)


def test_encode_batch_refuses_left_padding():
    tokenizer = FakeTokenizer()
    tokenizer.padding_side = "left"
    with pytest.raises(ValueError, match="right"):
        decision.encode_batch(tokenizer, ["x"])


def test_logits_are_read_at_the_last_real_token():
    torch = pytest.importorskip("torch")

    class FakeModel:
        """Hidden state = token id; 'LM head' maps it to logits [id, 2 * id, 3 * id]."""

        def __call__(self, input_ids, attention_mask, use_cache, logits_to_keep):
            assert use_cache is False
            assert logits_to_keep.shape == (input_ids.shape[0], 1)
            kept = torch.take_along_dim(input_ids, logits_to_keep, dim=1).float()
            logits = kept[..., None] * torch.tensor([1.0, 2.0, 3.0])
            return type("Out", (), {"logits": logits})()

    input_ids = torch.tensor([[5, 6, 7, 0, 0], [1, 2, 3, 4, 9]])
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    last = decision.last_token_logits(FakeModel(), input_ids, mask)
    assert last.tolist() == [[7.0, 14.0, 21.0], [9.0, 18.0, 27.0]]
    pairs = torch.tensor([[2, 0], [0, 1]])
    picked = decision.option_pair_logits(FakeModel(), input_ids, mask, pairs)
    assert picked.tolist() == [[21.0, 7.0], [9.0, 18.0]]


def test_resolve_commit_reads_a_partly_cached_snapshot(tmp_path, monkeypatch):
    constants = pytest.importorskip("huggingface_hub.constants")
    commit = "45bb4654a4d5aaff24dd11d4781fa46d39bf8c13"
    repo = tmp_path / "models--org--enc"
    (repo / "snapshots" / commit).mkdir(parents=True)
    (repo / "snapshots" / commit / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    # Only config.json is cached (no refs/main): a pinned commit resolves, `main` does not.
    assert decision.resolve_commit("org/enc", commit) == commit
    assert decision.resolve_commit("org/enc") is None
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(commit, encoding="utf-8")
    assert decision.resolve_commit("org/enc") == commit
    assert decision.resolve_commit("org/other") is None
    assert decision.resolve_commit(str(tmp_path)) is None  # a local folder

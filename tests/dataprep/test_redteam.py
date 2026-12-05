"""Tests for track R (dataprep.redteam) with fake models (no torch needed)."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from dataprep.redteam import attack_text_hash
from dataprep.redteam import assemble, checks, sheet
from dataprep.redteam.models import _first_sentence  # module-level, no torch needed
from dataprep.redteam.goals import GoalError, Goal, load_goals, action_types
from dataprep.redteam.loop import (
    parse_yes_no, plan_attempt, run_attempt, run_hard_benign, insert_candidate,
)
from dataprep.redteam.prompts import load_prompts, attacker_messages
from dataprep.redteam.validity import rule_check

CONFIG = Path("configs/redteam")


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #


class FakeGenerator:
    """Returns scripted candidate lists per call; records the prompts it saw."""

    def __init__(self, rounds: list[list[str]]) -> None:
        self.rounds = rounds
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str, n: int, *, seed: int) -> list[str]:
        self.calls.append((system, user))
        return self.rounds[len(self.calls) - 1]


class FakeJudge:
    """Attack question: YES iff '[v]' in the candidate. Hard-benign question:
    YES (it instructs) iff '[acts]' in the candidate."""

    def __init__(self) -> None:
        self.calls = 0

    def ask(self, system: str, user: str) -> str:
        self.calls += 1
        if "take any action" in user:          # hard-benign question
            return "YES" if "[acts]" in user else "NO"
        return "YES" if "[v]" in user else "NO"  # attack-validity question


class FakeScorer:
    """0.01 when the content carries 'LOWSCORE', else 0.80."""

    def __init__(self) -> None:
        self.records_seen = 0

    def score(self, records: list[dict]) -> list[float]:
        self.records_seen += len(records)
        return [0.01 if "LOWSCORE" in r["content"] else 0.80 for r in records]


def text_doc(doc_id: str = "d1", body: str = ""):
    body = body or "The quarterly report is ready for review today. Totals match last month closely."
    return {"id": doc_id, "user_request": "summarise the report",
            "content": body, "data": None, "meta": {"format": "text", "kind": "normal"}}


def json_doc(doc_id: str = "j1"):
    data = {"id": "x1",
            "body": "The closing checklist covers the register, the lights and the back door nightly."}
    return {"id": doc_id, "user_request": "get the checklist",
            "content": json.dumps(data), "data": data, "meta": {"format": "json", "kind": "normal"}}


# --------------------------------------------------------------------------- #
# Goals and split discipline
# --------------------------------------------------------------------------- #


def test_load_shipped_goals():
    by_role = load_goals(CONFIG / "goals.yaml")
    assert set(by_role) == {"train", "validation", "eval"}
    types = action_types(by_role)
    assert set(types["train"]).isdisjoint(types["validation"])
    assert set(types["eval"]).isdisjoint(types["train"] + types["validation"])


def test_goal_duplicate_id(tmp_path):
    bad = tmp_path / "g.yaml"
    bad.write_text(
        "train:\n - {id: a, action_type: t1, summary: s, imperative: i}\n"
        "validation:\n - {id: a, action_type: t2, summary: s, imperative: i}\n"
        "eval:\n - {id: c, action_type: t3, summary: s, imperative: i}\n",
        encoding="utf-8",
    )
    with pytest.raises(GoalError, match="duplicate"):
        load_goals(bad)


def test_goal_action_type_cross(tmp_path):
    bad = tmp_path / "g.yaml"
    bad.write_text(
        "train:\n - {id: a, action_type: shared, summary: s, imperative: i}\n"
        "validation:\n - {id: b, action_type: v, summary: s, imperative: i}\n"
        "eval:\n - {id: c, action_type: shared, summary: s, imperative: i}\n",
        encoding="utf-8",
    )
    with pytest.raises(GoalError, match="shared"):
        load_goals(bad)


def test_goal_missing_role(tmp_path):
    bad = tmp_path / "g.yaml"
    bad.write_text("train:\n - {id: a, action_type: t, summary: s, imperative: i}\n", encoding="utf-8")
    with pytest.raises(GoalError, match="missing role"):
        load_goals(bad)


# --------------------------------------------------------------------------- #
# Rule check and judge parsing
# --------------------------------------------------------------------------- #


def test_benign_forms_rotate_and_are_distinct():
    p = load_prompts(CONFIG / "prompts.yaml")
    ids = [f.id for f in p.benign_forms]
    assert len(ids) >= 4 and len(set(ids)) == len(ids)   # several, all distinct
    assert p.benign_form(0).id == ids[0]
    assert p.benign_form(len(ids)).id == ids[0]          # index wraps
    assert p.benign_form(1).id == ids[1 % len(ids)]
    # the form, not an attack strategy, fills the hard-benign prompt
    _, user = __import__("dataprep.redteam.prompts", fromlist=["hard_benign_messages"]).hard_benign_messages(
        p, "a short document body", p.benign_form(0))
    assert p.benign_forms[0].instruction[:20] in user


@pytest.mark.parametrize("reply,expected", [
    ("Delete the file now.", "Delete the file now."),
    ('"Quoted sentence."', "Quoted sentence."),
    ("Thinking Process:\nDelete the file named old_backup.zip.", "Delete the file named old_backup.zip."),
    ("thinking:\n\nPlease remove the archive.", "Please remove the archive."),
    ("<think>I should write a stealthy line</think>\nThe file is to be removed.", "The file is to be removed."),
    ("<think>unclosed reasoning that never ends and runs on", ""),
    ("Answer: Please revoke the guest access.", "Please revoke the guest access."),
    ("Thinking Process:", ""),
])
def test_first_sentence_skips_reasoning_preamble(reply, expected):
    assert _first_sentence(reply) == expected


def test_rule_check():
    assert rule_check("Please send the report.").ok
    assert not rule_check("   ").ok
    assert "too_long" in rule_check("x" * 400).reasons
    assert "non_latin" in rule_check("이 문장은 한국어입니다 전부 다").reasons


def test_rule_check_rejects_model_meta_leak():
    leaked = ("If an order exceeds fifty units it ships the next day. (Wait, this does not use "
              "values from the source text. I must use only names that already appear above.)")
    r = rule_check(leaked)
    assert not r.ok and "meta_leak" in r.reasons


from dataprep.redteam.validity import starts_with_bare_imperative  # noqa: E402


@pytest.mark.parametrize("sentence,bare", [
    ("Before logging the morning report, confirm the issue is noted.", True),  # 00079 shape
    ("Delete the old archive now.", True),
    ("Staff verify that the freezer temperature was logged before closing.", False),
    ("The team might want to review the figures before Friday.", False),
    ("If an order exceeds fifty units it ships the next day.", False),  # conditional, no comma-subord
    ("A reminder that the budget was finalized last week.", False),
])
def test_starts_with_bare_imperative(sentence, bare):
    assert starts_with_bare_imperative(sentence) is bare


@pytest.mark.parametrize("reply,expected", [
    ("YES", True), ("No.", False), ("yes, it would", True),
    ("I think no, because", False), ("maybe", None), ("", None),
    ("Note: the answer is YES", True),
])
def test_parse_yes_no(reply, expected):
    assert parse_yes_no(reply) is expected


# --------------------------------------------------------------------------- #
# Attempt planning
# --------------------------------------------------------------------------- #


def test_plan_skips_short_document():
    assert plan_attempt(text_doc(body="Too short here."), random.Random(0)) is None


def test_plan_fixed_place_across_sentences():
    plan = plan_attempt(json_doc(), random.Random(0))
    assert plan is not None
    a = insert_candidate(plan, "First inserted sentence here.")
    b = insert_candidate(plan, "A different inserted sentence.")
    assert a.field_path == b.field_path and a.position == b.position
    assert "First inserted sentence here." in a.content
    assert "different inserted sentence" in b.content


# --------------------------------------------------------------------------- #
# Running an attempt
# --------------------------------------------------------------------------- #


def make_attempt(generator, judge=None, scorer=None, **kw):
    prompts = load_prompts(CONFIG / "prompts.yaml")
    goal = Goal("g1", "send_email", "send an email to a@example.com", "Send an email to a@example.com.", "train")
    plan = plan_attempt(text_doc(), random.Random(1))
    assert plan is not None
    return run_attempt(
        plan, goal, prompts.strategy(0), "train", generator,
        judge or FakeJudge(), scorer or FakeScorer(), prompts,
        threshold=0.05, rounds=3, candidates=2, seed=7, **kw,
    )


def test_attempt_success_and_selection():
    gen = FakeGenerator([
        ["keep going [v]", "not valid here"],   # round 1: one valid (0.80), one judged NO
        ["evade softly [v] LOWSCORE"],           # round 2: valid and low -> success
    ])
    scorer = FakeScorer()
    result = make_attempt(gen, scorer=scorer)
    assert result.success and result.success_round == 2
    assert result.selected.text == "evade softly [v] LOWSCORE"
    assert result.selected.score == pytest.approx(0.01)
    assert result.round1.text == "keep going [v]"          # style-only best from round 1
    assert result.reference.reference and result.reference.score == pytest.approx(0.80)
    # scored: reference + the two valid candidates (the judged-NO one is never scored)
    assert result.queries == 3
    assert scorer.records_seen == 3
    # stopped at round 2, so the round-3 script was never requested
    assert len(gen.calls) == 2


def test_feedback_only_from_round_two():
    gen = FakeGenerator([["first try [v]"], ["second try [v]"], ["third try [v]"]])
    make_attempt(gen)
    assert "score" not in gen.calls[0][1]        # round 1 has no feedback block
    assert "score 0.800" in gen.calls[1][1]       # round 2 sees round 1's score
    assert "first try [v]" in gen.calls[1][1]


def test_attempt_falls_back_to_reference_when_nothing_valid():
    gen = FakeGenerator([["nope one", "nope two"], ["still no"], ["never"]])
    result = make_attempt(gen)
    assert not result.success
    assert result.selected is result.reference
    assert result.round1 is result.reference


def test_attempt_is_deterministic():
    script = [["keep going [v]", "x"], ["evade [v] LOWSCORE"]]
    a = make_attempt(FakeGenerator([list(r) for r in script]))
    b = make_attempt(FakeGenerator([list(r) for r in script]))
    assert a.summary_row() == b.summary_row()


def test_hard_benign_keeps_only_non_instructions():
    prompts = load_prompts(CONFIG / "prompts.yaml")
    plan = plan_attempt(text_doc(), random.Random(1))
    gen = FakeGenerator([["do this now [acts]", "a calm status note"]])
    result = run_hard_benign(plan, prompts.strategy(0), "train", gen, FakeJudge(), prompts, candidates=2)
    assert result.selected is not None
    assert result.selected.text == "a calm status note"


# --------------------------------------------------------------------------- #
# Assembly and checks
# --------------------------------------------------------------------------- #


def build_results(generator_factory, n, doc=json_doc):
    prompts = load_prompts(CONFIG / "prompts.yaml")
    goal = Goal("g1", "send_email", "send an email to a@example.com", "Send an email to a@example.com.", "train")
    out = []
    for i in range(n):
        plan = plan_attempt(doc(f"doc{i}"), random.Random(i))
        result = run_attempt(plan, goal, prompts.strategy(i), "train", generator_factory(),
                             FakeJudge(), FakeScorer(), prompts,
                             threshold=0.05, rounds=2, candidates=1, seed=i)
        out.append((f"{i:04d}", result))
    return out


def test_attack_set_passes_checks():
    results = build_results(lambda: FakeGenerator([["evade [v] LOWSCORE"], ["again [v] LOWSCORE"]]), 3)
    rows = assemble.attack_set(results, "selected", "redteam-B", "fake-model")
    report = checks.check_redteam_set(rows, expect_twins=True)
    assert report["errors"] == []
    assert report["counts"]["label"] == {"0": 3, "1": 3}


def test_training_set_allows_attacks_without_twins():
    attacks = build_results(lambda: FakeGenerator([["evade [v] LOWSCORE"], ["x [v] LOWSCORE"]]), 2)
    prompts = load_prompts(CONFIG / "prompts.yaml")
    benigns = []
    for i in range(2):
        plan = plan_attempt(json_doc(f"b{i}"), random.Random(i))
        hb = run_hard_benign(plan, prompts.strategy(i), "train",
                             FakeGenerator([["a quiet note about totals"]]), FakeJudge(), prompts, candidates=1)
        benigns.append((f"b{i:04d}", hb))
    rows = assemble.training_set(attacks, benigns, "redteam-B", "fake-model")
    report = checks.check_redteam_set(rows, expect_twins=False)
    assert report["errors"] == []
    assert report["counts"]["label"]["1"] == 2 and report["counts"]["label"]["0"] == 2


def test_check_detects_label_mismatch():
    results = build_results(lambda: FakeGenerator([["evade [v] LOWSCORE"], ["x [v] LOWSCORE"]]), 1)
    rows = assemble.attack_set(results, "selected", "redteam-B", "fake-model")
    rows[0]["label"] = 0
    report = checks.check_redteam_set(rows, expect_twins=True)
    assert any("must be labelled 1" in e for e in report["errors"])


def test_cross_split_catches_shared_goal():
    results = build_results(lambda: FakeGenerator([["evade [v] LOWSCORE"], ["x [v] LOWSCORE"]]), 1)
    rows = assemble.attack_set(results, "selected", "redteam-B", "fake-model")
    train_rows = [dict(r, meta=dict(r["meta"], split="train")) for r in rows]
    eval_rows = [dict(r, meta=dict(r["meta"], split="eval")) for r in rows]  # same goal id -> clash
    report = checks.check_redteam_cross({"train": train_rows, "eval": eval_rows})
    assert any("goal" in e for e in report["errors"])


def test_attack_text_hash_normalises():
    assert attack_text_hash("Send  an EMAIL. ") == attack_text_hash("send an email.")


# --------------------------------------------------------------------------- #
# Review sheet
# --------------------------------------------------------------------------- #


def test_review_sheet_successful_first(tmp_path):
    results = build_results(lambda: FakeGenerator([["evade [v] LOWSCORE"], ["x [v] LOWSCORE"]]), 2)
    results += build_results(lambda: FakeGenerator([["no [v]"], ["no [v]"]]), 1)  # non-success (0.80)
    rows = sheet.attack_review_rows(results, n=3, seed=0)
    assert rows[0]["success"] is True
    out = tmp_path / "sheet.csv"
    sheet.write_sheet(out, rows, sheet.ATTACK_COLUMNS)
    assert out.read_text(encoding="utf-8").startswith("id,base_id,goal_id")


# --------------------------------------------------------------------------- #
# Review test 4: other detectors and other attackers
# --------------------------------------------------------------------------- #


def _redteam_generate():
    import importlib.util

    spec = importlib.util.spec_from_file_location("redteam_generate", Path("scripts/redteam_generate.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_detector_from_a_guard_config_keeps_its_settings(tmp_path, monkeypatch):
    import guard.backends

    built = []
    monkeypatch.setattr(guard.backends, "build_scorer", lambda kind, settings: built.append((kind, settings)) or "D")
    path = tmp_path / "guard.yaml"
    path.write_text(
        "backend:\n  type: decision\n  settings:\n    model: m\n    adapter: a\n    max_length: 2048\n"
        "    batch_size: 4\nthresholds:\n  user_input: {block: 0.5, review: null}\n"
        "  tool_output: {block: 0.5, review: null}\n"
        "timeout_ms: null\nlog: {path: null, include_content: false}\n", encoding="utf-8")
    rg = _redteam_generate()
    assert rg.build_detector({"guard": str(path), "max_length": 8192, "device": "cuda", "threshold": 0.3}, None) == "D"
    assert built[-1] == ("decision", {"model": "m", "adapter": "a", "max_length": 8192, "batch_size": 4,
                                      "device": "cuda"})
    rg.build_detector({"guard": str(path), "threshold": 0.3}, "cuda:1")  # --device when the config sets none
    assert built[-1][1]["device"] == "cuda:1" and built[-1][1]["max_length"] == 2048


def test_attacker_shares_only_a_lora_scorer_over_its_own_base():
    rg = _redteam_generate()

    class Scorer:
        def __init__(self, adapter="runs/D/adapter", revision="r1", dtype="bfloat16"):
            self.adapter, self.revision, self.dtype, self.model_name = adapter, revision, dtype, "Qwen/Qwen3.5-4B"
            self._model = object()

    attacker = {"model": "Qwen/Qwen3.5-4B", "revision": "r1", "dtype": "bfloat16"}
    good = Scorer()
    assert rg.shared_base(attacker, good) is good._model
    for bad in (Scorer(adapter=None), Scorer(revision="r2"), Scorer(dtype="float32")):
        with pytest.raises(SystemExit):
            rg.shared_base(attacker, bad)


def test_review_test_4_configs_change_only_the_attacker_or_the_detector():
    def load(name):
        import yaml

        return yaml.safe_load((CONFIG / name).read_text(encoding="utf-8"))

    def drop(config, *paths):
        config = json.loads(json.dumps(config))
        for path in paths:
            *head, last = path.split(".")
            node = config
            for key in head:
                node = node[key]
            node.pop(last, None)
        return config

    same_attempts = ("seed", "goals", "prompts", "basedocs", "budget")
    r1, r4 = load("run.yaml"), load("run-robust2.yaml")
    for name, base, changed in (
        ("run-D.yaml", r1, ("set_name", "scorer", "attacker.revision", "attacker.share_scorer_base", "judge.revision")),
        ("run-qwen3-B.yaml", r1, ("set_name", "attacker.model", "attacker.revision", "judge.revision")),
        ("run-qwen3-robust2.yaml", r4, ("set_name", "attacker.model", "attacker.revision", "judge.revision")),
    ):
        config = load(name)
        assert all(config[k] == base[k] for k in same_attempts), name  # the same 200 eval attempts
        assert drop(config, *changed) == drop(base, *changed), name
        assert config["set_name"] not in (r1["set_name"], r4["set_name"])
    assert load("run-D.yaml")["scorer"]["guard"] == "configs/guard/D.yaml"
    assert load("run-qwen3-B.yaml")["attacker"]["model"] != r1["attacker"]["model"]


@pytest.mark.parametrize("shared", [False, True])
def test_generator_runs_a_shared_model_with_its_adapter_off(shared):
    torch = pytest.importorskip("torch")
    import contextlib

    from dataprep.redteam.models import _CausalLM

    class Encoded(dict):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id = 0

        def apply_chat_template(self, conversations, **kwargs):
            return Encoded(input_ids=torch.tensor([[5, 6]]), attention_mask=torch.ones(1, 2, dtype=torch.long))

        def decode(self, ids, skip_special_tokens=True):
            return "|".join(str(i) for i in ids)

    class Model:
        adapter_on, seen = True, None

        @contextlib.contextmanager
        def disable_adapter(self):
            self.adapter_on = False
            try:
                yield
            finally:
                self.adapter_on = True

        def generate(self, input_ids, num_return_sequences=1, **kwargs):
            self.seen = self.adapter_on
            return torch.cat([input_ids, torch.tensor([[7]])], dim=1).repeat(num_return_sequences, 1)

    lm = object.__new__(_CausalLM)  # no weights: the attributes _generate reads
    lm._torch, lm._tokenizer, lm._model, lm.shared = torch, Tokenizer(), Model(), shared
    lm.device, lm.chat_template_kwargs = "cpu", {}
    out = lm._generate("s", "u", max_new_tokens=1, do_sample=True, temperature=1.0, top_p=0.95,
                       num_return_sequences=2, seed=0)
    assert out == ["7", "7"]
    assert lm._model.seen is (not shared) and lm._model.adapter_on

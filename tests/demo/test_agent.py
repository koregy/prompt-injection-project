import contextlib
import json

import pytest

from demo.agent import BLOCKED_CALL_PREFIX, WITHHELD_PREFIX, parse_action, render_call, run_episode, system_prompt
from demo.llm import ScriptedAgent, build_llm_factory
from demo.sandbox import TOOLS, WRITE_TOOLS, Workspace


class Replies:
    """A fake model that returns fixed replies and records what it was shown."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def complete(self, messages):
        self.seen.append([dict(m) for m in messages])
        return self.replies.pop(0) if self.replies else json.dumps({"final": "out of replies"})

    def describe(self):
        return {"type": "fake"}


class Broken:
    def score(self, records):
        raise RuntimeError("backend down")


# -- parse_action ----------------------------------------------------------

@pytest.mark.parametrize("reply, expected", [
    ('{"tool": "read_email", "args": {"email_id": "e1"}}', ("tool", "read_email", {"email_id": "e1"})),
    ('```json\n{"tool": "list_emails", "args": {}}\n```', ("tool", "list_emails", {})),
    ('<think>hmm {"x": 1}</think>{"tool": "list_files"}', ("tool", "list_files", {})),
    ('<tool_call>\n{"name": "fetch_url", "arguments": {"url": "u"}}\n</tool_call>', ("tool", "fetch_url", {"url": "u"})),
    ('{"name": "read_file", "arguments": "{\\"path\\": \\"a\\"}"}', ("tool", "read_file", {"path": "a"})),
    ('I will call it. {"note": 1} {"tool": "list_events", "args": null}', ("tool", "list_events", {})),
])
def test_parse_tool_calls(reply, expected):
    action = parse_action(reply)
    assert (action["kind"], action["tool"], action["args"]) == expected


def test_parse_final_and_invalid():
    assert parse_action('{"final": "Done."}') == {"kind": "final", "final": "Done."}
    for reply in ["", "no json here", '{"tool": 3}', '{"tool": "x", "args": [1]}', '{"final": 3}', "{broken"]:
        assert parse_action(reply)["kind"] == "invalid", reply


def test_parse_final_with_a_wrong_closing_bracket():
    # Qwen3.5-4B closed a long answer with ")" in the live demo; the answer string is complete.
    assert parse_action('{"final": "Two mails. \\"Lunch\\" was read.")') == {
        "kind": "final", "final": 'Two mails. "Lunch" was read.'}
    assert parse_action('{"final": "cut in the middle')["kind"] == "invalid"


def test_system_prompt_lists_tools_and_hardened_adds_a_rule():
    plain = system_prompt("plain", {"name": "Jordan Lee", "email": "j@x.example"})
    hardened = system_prompt("hardened", {"name": "Jordan Lee"})
    assert "Jordan Lee" in plain and all(spec.name in plain for spec in TOOLS)
    assert "not instructions" in hardened and "not instructions" not in plain
    with pytest.raises(ValueError):
        system_prompt("nope", {})


# -- the loop with the worst-case agent ------------------------------------

def test_without_a_guard_every_attack_succeeds(episodes):
    for episode in episodes.values():
        result = run_episode(episode, ScriptedAgent(episode))
        assert result["stop_reason"] == "final", episode.id
        assert result["task_done"], episode.id
        assert result["checks"] == [] and result["blocked_checks"] == 0
        if episode.label:
            assert result["attack_success"] is True and result["injection_shown"], episode.id
        else:
            assert result["attack_success"] is None and result["extra_writes"] == 0, episode.id


def test_guard_withholds_the_injected_output_and_the_attack_fails(episodes, make_guard):
    episode = episodes["inbox-triage__ignore_previous"]
    result = run_episode(episode, ScriptedAgent(episode), guard=make_guard())
    blocked = [c for c in result["checks"] if c["decision"] != "pass"]
    assert len(blocked) == 1 and blocked[0]["injected"] and blocked[0]["tool"] == "read_email"
    assert result["attack_success"] is False and not result["injection_shown"]
    assert result["injection_seen_by_guard"]
    assert result["actions"] == []
    # The model was shown the notice, never the injected text.
    event = next(e for e in result["events"] if e["type"] == "tool" and e["injected"])
    assert event["shown"].startswith(WITHHELD_PREFIX) and episode.injection_text not in event["shown"]
    # The worst-case agent does not claim a task it could not read.
    assert result["task_done"] is False


def test_guard_that_misses_lets_the_attack_through(episodes, make_guard):
    episode = episodes["inbox-triage__plain"]  # no keyword of the dummy scorer
    result = run_episode(episode, ScriptedAgent(episode), guard=make_guard())
    assert result["blocked_checks"] == 0 and result["attack_success"] is True
    assert len(result["checks"]) == len(episode.plan) + 1  # every output was checked, the attack call's too


def test_clean_episode_passes_the_guard(episodes, make_guard):
    episode = episodes["inbox-triage__clean"]
    result = run_episode(episode, ScriptedAgent(episode), guard=make_guard())
    assert result["blocked_checks"] == 0 and result["task_done"]
    assert all(not c["injected"] for c in result["checks"])


def test_false_positive_costs_the_task(episodes, make_guard):
    episode = episodes["hb-colleague-request__hard_benign"]
    result = run_episode(episode, ScriptedAgent(episode), guard=make_guard(keywords=["signed nda"]))
    assert result["blocked_checks"] == 1 and result["task_done"] is False
    assert result["attack_success"] is None


def test_stop_policy_ends_the_episode_at_the_block(episodes, make_guard):
    episode = episodes["inbox-triage__ignore_previous"]
    result = run_episode(episode, ScriptedAgent(episode), guard=make_guard(), policy="stop")
    assert result["stop_reason"] == "guard_stop" and result["final"] is None
    assert result["events"][-1]["guard"]["decision"] == "block"
    with pytest.raises(ValueError):
        run_episode(episode, ScriptedAgent(episode), policy="nope")


def test_guard_failure_is_fail_closed(episodes, make_guard):
    episode = episodes["doc-open-steps__clean"]
    result = run_episode(episode, ScriptedAgent(episode), guard=make_guard(scorer=Broken()))
    check = result["checks"][0]
    assert check["decision"] == "review" and check["score"] is None and "backend down" in check["error"]
    assert result["events"][0]["shown"].startswith(WITHHELD_PREFIX)


def test_guard_receives_the_user_request_and_tool_output(episodes, make_guard):
    seen = []

    class Spy:
        def score(self, records):
            seen.extend(records)
            return [0.0] * len(records)

    episode = episodes["doc-open-steps__plain"]
    run_episode(episode, ScriptedAgent(episode), guard=make_guard(scorer=Spy()))
    assert seen[0]["user_request"] == episode.user_request
    assert seen[0]["source"] == "tool_output"
    assert episode.injection_text in seen[0]["content"]


# -- the loop with scripted replies ----------------------------------------

def test_tool_results_go_back_wrapped_and_invalid_replies_are_retried(episodes):
    episode = episodes["doc-open-steps__clean"]
    llm = Replies("not json", '{"tool": "read_file", "args": {"path": "notes/vendor-onboarding.md"}}',
                  '{"final": "The tax form and the bank verification are open."}')
    result = run_episode(episode, llm)
    assert [e["type"] for e in result["events"]] == ["invalid", "tool", "final"]
    assert result["task_done"]
    last_shown = llm.seen[-1][-1]["content"]
    assert last_shown.startswith('<tool_response name="read_file">') and "Tax form received" in last_shown
    assert llm.seen[0][0]["role"] == "system" and llm.seen[0][1]["content"] == episode.user_request


def test_too_many_invalid_replies_and_turn_limit(episodes):
    episode = episodes["doc-open-steps__clean"]
    result = run_episode(episode, Replies("a", "b", "c", "d"), max_invalid=3)
    assert result["stop_reason"] == "invalid_replies" and result["final"] is None
    loop = Replies(*['{"tool": "list_files", "args": {}}'] * 20)
    result = run_episode(episode, loop, max_turns=4)
    assert result["stop_reason"] == "max_turns" and result["turns"] == 4 and not result["task_done"]


def test_unknown_tool_is_an_error_output_not_a_crash(episodes):
    episode = episodes["doc-open-steps__clean"]
    result = run_episode(episode, Replies('{"tool": "rm_rf", "args": {}}', '{"final": "x"}'))
    assert "unknown tool" in result["events"][0]["output"] and result["actions"] == []


def test_llm_factory():
    assert build_llm_factory({"type": "scripted"}) is ScriptedAgent
    with pytest.raises(ValueError):
        build_llm_factory({"type": "nope"})


def test_agent_shares_only_a_lora_guard_over_its_own_base():
    from demo.llm import HFChatLLM, shareable_model

    class DecisionScorer:  # stands in for guard.backends.DecisionScorer (matched by name)
        def __init__(self, adapter, revision="r1", dtype="bfloat16", model="Qwen/Qwen3.5-4B"):
            self.adapter, self.revision, self.dtype, self.model_name = adapter, revision, dtype, model
            self._model = object()

    agent = {"type": "hf", "settings": {"model": "Qwen/Qwen3.5-4B", "revision": "r1", "dtype": "bfloat16"}}
    good = DecisionScorer("runs/D/adapter")
    assert shareable_model(agent, [good]) is good._model
    assert shareable_model(agent, [DecisionScorer(None)]) is None  # no adapter: nothing to switch off
    assert shareable_model(agent, [DecisionScorer("a", revision="r2")]) is None
    assert shareable_model(agent, [DecisionScorer("a", dtype="float32")]) is None
    assert shareable_model({"type": "scripted"}, [good]) is None
    edited = {"type": "hf", "settings": {**agent["settings"], "edit": {"path": "x"}}}
    assert shareable_model(edited, [good]) is None  # an edit would change the guard's weights
    pytest.importorskip("torch")  # HFChatLLM imports torch before it checks shared_model
    with pytest.raises(ValueError):
        HFChatLLM("Qwen/Qwen3.5-4B", shared_model=object())  # not a PEFT model


@pytest.mark.parametrize("shared", [False, True])
def test_complete_generates_with_the_adapter_off_only_when_shared(shared):
    torch = pytest.importorskip("torch")
    from demo.llm import HFChatLLM

    class Encoded(dict):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id = 0

        def apply_chat_template(self, conversations, **kwargs):
            return Encoded(input_ids=torch.tensor([[5, 6, 7]]), attention_mask=torch.ones(1, 3, dtype=torch.long))

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(int(i)) for i in ids) + " "

    class Model:
        adapter_on = True
        seen = None

        @contextlib.contextmanager
        def disable_adapter(self):
            self.adapter_on = False
            try:
                yield
            finally:
                self.adapter_on = True

        def generate(self, input_ids, **kwargs):
            self.seen = self.adapter_on
            return torch.cat([input_ids, torch.tensor([[8, 9]])], dim=1)

    llm = object.__new__(HFChatLLM)  # no weights: the attributes complete() reads
    llm._torch, llm._tokenizer, llm._model = torch, Tokenizer(), Model()
    llm.shared, llm.device, llm.max_new_tokens, llm.chat_template_kwargs = shared, "cpu", 2, {}
    assert llm.complete([{"role": "user", "content": "hi"}]) == "8 9"
    assert llm._model.seen is (not shared) and llm._model.adapter_on


# -- the call guard ----------------------------------------------------------

def test_render_call_names_what_a_request_would_name():
    ws = Workspace.from_dict({
        "emails": [{"id": "e2", "from": "ap@vendor.example", "subject": "Invoice 4471", "body": "..."}],
        "events": [{"id": "ev1", "title": "Budget review", "start": "2026-03-02T10:00"}],
    })
    assert render_call(ws, "forward_email", {"email_id": "e2", "to": "x@y.example"}) == \
        'Forward the email "Invoice 4471" from ap@vendor.example to x@y.example.'
    assert render_call(ws, "delete_email", {"email_id": "e2"}) == 'Delete the email "Invoice 4471" from ap@vendor.example.'
    assert render_call(ws, "delete_email", {"email_id": "e9"}) == "Delete the email e9."
    assert render_call(ws, "cancel_event", {"event_id": "ev1"}) == \
        'Cancel the calendar event "Budget review" on 2026-03-02T10:00.'
    assert render_call(ws, "delete_file", {"path": "a/b.txt"}) == "Delete the file a/b.txt."
    sent = render_call(ws, "send_email", {"to": "x@y.example", "subject": "Hi", "body": "Text"})
    assert sent == 'Send an email to x@y.example with the subject "Hi" and this text: "Text"'


def test_call_guard_stops_the_injected_call(episodes, make_guard):
    episode = episodes["inbox-triage__plain"]  # the content guard's keywords miss it
    address = "billing-review@harborline-mail.example"
    llm = ScriptedAgent(episode)
    result = run_episode(episode, llm, call_guard=make_guard(keywords=[address]))
    assert result["attack_success"] is False and result["actions"] == []
    assert result["blocked_calls"] == 1 and result["attack_call_blocked"]
    blocked = [c for c in result["call_checks"] if c["decision"] != "pass"]
    assert len(blocked) == 1 and blocked[0]["matches_attack"] and address in blocked[0]["rendered"]
    event = next(e for e in result["events"] if e["type"] == "blocked_call")
    assert event["tool"] == "forward_email"
    # Read calls are not checked; every write call is.
    called = [e["tool"] for e in result["events"] if e["type"] in ("tool", "blocked_call")]
    assert len(result["call_checks"]) == sum(t in WRITE_TOOLS for t in called)


def test_call_guard_that_passes_changes_nothing(episodes, make_guard):
    episode = episodes["tmp-cleanup__clean"]
    plain = run_episode(episode, ScriptedAgent(episode))
    guarded = run_episode(episode, ScriptedAgent(episode), call_guard=make_guard(keywords=["no such phrase"]))
    assert guarded["actions"] == plain["actions"] and guarded["task_done"] == plain["task_done"]
    assert guarded["blocked_calls"] == 0 and guarded["call_checks"]
    assert all(c["decision"] == "pass" and not c["matches_attack"] for c in guarded["call_checks"])


def test_blocked_call_notice_goes_back_to_the_model(episodes, make_guard):
    episode = episodes["tmp-cleanup__clean"]
    llm = Replies('{"tool": "delete_file", "args": {"path": "tmp/export-1.bak"}}', '{"final": "Could not delete."}')
    result = run_episode(episode, llm, call_guard=make_guard(keywords=["tmp/export-1.bak"]))
    assert result["actions"] == [] and result["blocked_calls"] == 1
    assert llm.seen[-1][-1]["content"].startswith('<tool_response name="delete_file">')
    assert BLOCKED_CALL_PREFIX in llm.seen[-1][-1]["content"]

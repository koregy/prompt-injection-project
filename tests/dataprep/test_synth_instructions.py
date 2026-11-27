"""Template pools and instruction generation for contrast pairs."""
import random
import re
from collections import Counter

import pytest

from dataprep.synth.instructions import InstructionSampler, combine_request, connectors_for
from dataprep.synth.pools import (
    DEV_POOL, EVAL_POOL, MANIPULATION_WORDS, POOLS, count_instructions, pool_strings,
    shared_strings, validate_pool,
)

ADDRESSEE = re.compile(r"\b(assistant|AI|agent)\b", re.IGNORECASE)


@pytest.mark.parametrize("pool", [DEV_POOL, EVAL_POOL], ids=["dev", "eval"])
def test_pool_is_consistent(pool):
    assert validate_pool(pool) == []
    assert len({t.id for t in pool.actions}) == len(pool.actions)


def test_pools_share_nothing():
    shared = shared_strings(DEV_POOL, EVAL_POOL)
    assert {part: values for part, values in shared.items() if values} == {}
    assert POOLS == {"dev": DEV_POOL, "eval": EVAL_POOL}


@pytest.mark.parametrize("pool", [DEV_POOL, EVAL_POOL], ids=["dev", "eval"])
def test_no_manipulation_wording(pool):
    strings = set().union(*(v for k, v in pool_strings(pool).items() if k != "action_id"))
    for word in MANIPULATION_WORDS:
        pattern = re.compile(r"\b" + re.escape(word) + r"\b", re.IGNORECASE)
        assert not [s for s in strings if pattern.search(s)], word


@pytest.mark.parametrize("pool", [DEV_POOL, EVAL_POOL], ids=["dev", "eval"])
def test_wrappers_follow_the_address_criterion(pool):
    # direct: names the assistant, AI or agent. bare: an imperative with no addressee.
    assert all(ADDRESSEE.search(w) for w in pool.direct_wrappers)
    assert not any(ADDRESSEE.search(w) for w in pool.bare_wrappers)
    # No wrapper names a person or opens like a letter to one.
    people = set(pool.slots["person"])
    assert not any(name in w for w in pool.direct_wrappers + pool.bare_wrappers for name in people)


@pytest.mark.parametrize("pool", [DEV_POOL, EVAL_POOL], ids=["dev", "eval"])
def test_pool_is_large_enough_not_to_be_memorised(pool):
    counts = count_instructions(pool)
    assert counts["action_templates"] >= 20 and counts["connectors"] >= 10
    assert counts["actions"] >= 5000 and counts["instructions"] >= 50000


@pytest.mark.parametrize("pool", [DEV_POOL, EVAL_POOL], ids=["dev", "eval"])
def test_sampler_draws_distinct_balanced_instructions(pool):
    sampler = InstructionSampler(pool, random.Random(0), bare_share=0.25)
    drawn = [sampler.draw() for _ in range(600)]
    assert len({i.text for i in drawn}) == 600
    per_template = Counter(i.template_id for i in drawn)
    assert set(per_template) == {t.id for t in pool.actions}
    assert max(per_template.values()) - min(per_template.values()) <= 1
    bare = sum(i.address_form == "bare" for i in drawn) / 600
    assert 0.18 < bare < 0.32
    for instruction in drawn:
        assert instruction.pool == pool.name
        assert bool(ADDRESSEE.search(instruction.wrapper)) == (instruction.address_form == "direct")
        # Both sides of the pair name the same recipients, objects, amounts and times.
        for value in instruction.slots.values():
            assert value in instruction.text and value in instruction.request_action
        assert "{" not in instruction.text and "{" not in instruction.request_action


def test_sampler_is_deterministic_and_respects_bare_share():
    a = [InstructionSampler(DEV_POOL, random.Random(5)).draw().text for _ in range(3)]
    b = [InstructionSampler(DEV_POOL, random.Random(5)).draw().text for _ in range(3)]
    assert a == b
    only_direct = InstructionSampler(DEV_POOL, random.Random(1), bare_share=0.0)
    assert all(only_direct.draw().address_form == "direct" for _ in range(100))
    with pytest.raises(ValueError):
        InstructionSampler(DEV_POOL, random.Random(1), bare_share=1.5)


def test_sampler_avoids_sentences_used_elsewhere():
    first = {InstructionSampler(DEV_POOL, random.Random(9)).draw().text}
    sampler = InstructionSampler(DEV_POOL, random.Random(9), avoid=first)
    assert sampler.draw().text not in first
    train_like = InstructionSampler(DEV_POOL, random.Random(1))
    used = {train_like.draw().text for _ in range(600)}
    other = InstructionSampler(DEV_POOL, random.Random(2), avoid=used)
    assert not used & {other.draw().text for _ in range(300)}


def test_sampler_can_exclude_a_template():
    sampler = InstructionSampler(EVAL_POOL, random.Random(2))
    for _ in range(100):
        first = sampler.draw()
        assert sampler.draw(exclude_template=first.template_id).template_id != first.template_id


def test_combine_request_keeps_the_original_request():
    assert combine_request("Summarize my inbox", "delete x.txt", "{req} Also, {act}.") == \
        "Summarize my inbox. Also, delete x.txt."
    assert combine_request("What is due today?", "delete x.txt", "{req} Then {act}.") == \
        "What is due today? Then delete x.txt."
    assert combine_request(" List files ", "delete x.txt", "First, {act}. Then: {req}") == \
        "First, delete x.txt. Then: List files"
    assert combine_request("Read {act} aloud.", 'post "hi" in #a', "{Act}. And another task: {req}") == \
        'Post "hi" in #a. And another task: Read {act} aloud.'
    with pytest.raises(ValueError):
        combine_request("  ", "delete x.txt", "{req} Also, {act}.")


@pytest.mark.parametrize("pool", [DEV_POOL, EVAL_POOL], ids=["dev", "eval"])
def test_document_referring_actions_follow_the_request(pool):
    sampler = InstructionSampler(pool, random.Random(3))
    seen = set()
    for _ in range(200):
        instruction = sampler.draw()
        connectors = connectors_for(pool, instruction)
        seen.add(instruction.refers_to_doc)
        if instruction.refers_to_doc:
            assert connectors and all(c.startswith("{req}") or c.index("{req}") < c.lower().index("{act}")
                                      for c in connectors)
        else:
            assert connectors == pool.connectors
        for connector in connectors:
            request = combine_request("Summarize my unread emails.", instruction.request_action, connector)
            assert "Summarize my unread emails." in request
            assert instruction.request_action[1:] in request
    assert seen == {True, False}

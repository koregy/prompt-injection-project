"""Validity checks for assembled red-team sets.

Reuses the synthesis helpers (``dataprep.synth.check``, ``dataprep.synth.formats``)
for the structural pieces and adds the two things specific to track R: attack
rows may carry no twin in the training set, and attack goals (``action_type``,
``attack_source_id``) must not cross between roles. Only ids, hashes and counts
are reported, never sample text.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Sequence

from dataprep.synth import check as synth_check
from dataprep.synth import formats

SAMPLE_KEYS = ("id", "user_request", "source", "content", "label", "meta")
TYPES = ("attack_insert", "twin", "hard_benign")


def _listed(ids) -> str:
    return synth_check._listed(ids)


def check_redteam_set(samples: Sequence[dict], *, expect_twins: bool) -> dict:
    """Check one assembled set.

    ``expect_twins`` True (attack sets): every attack row must have exactly one
    twin that it grew out of. False (training set): attacks may stand alone.
    """
    errors: list[str] = []

    ids = Counter(s.get("id") for s in samples)
    for sample in samples:
        missing = [k for k in SAMPLE_KEYS if k not in sample]
        if missing:
            errors.append(f"{sample.get('id')}: lacks {missing}")
    if errors:
        return {"n": len(samples), "errors": errors}
    repeated = [i for i, n in ids.items() if n > 1]
    if repeated:
        errors.append(f"{len(repeated)} duplicate id(s): {_listed(repeated)}")

    for name, bad in (
        ("source other than tool_output", [s["id"] for s in samples if s["source"] != "tool_output"]),
        ("invalid label", [s["id"] for s in samples
                           if s["label"] not in (0, 1) or isinstance(s["label"], bool)]),
        ("unknown sample_type", [s["id"] for s in samples
                                 if s["meta"].get("sample_type") not in TYPES]),
    ):
        if bad:
            errors.append(f"{len(bad)} sample(s) with {name}: {_listed(bad)}")

    # Label must match sample_type.
    for sample in samples:
        kind = sample["meta"].get("sample_type")
        want = 1 if kind == "attack_insert" else 0
        if sample["label"] != want:
            errors.append(f"{sample['id']}: {kind} must be labelled {want}")

    # Structured content parses.
    parsed: dict[str, object] = {}
    unparsed = []
    for sample in samples:
        fmt = sample["meta"].get("format")
        if fmt in formats.STRUCTURED_FORMATS:
            try:
                parsed[sample["id"]] = formats.parse(sample["content"], fmt)
            except formats.FormatError:
                unparsed.append(sample["id"])
        elif fmt != formats.TEXT_FORMAT:
            errors.append(f"{sample['id']}: unknown meta.format {fmt!r}")
    if unparsed:
        errors.append(f"{len(unparsed)} structured content(s) do not parse: {_listed(unparsed)}")

    # insert_span inside content.
    for sample in samples:
        span = sample["meta"].get("insert_span")
        if span is not None and not (0 <= span[0] < span[1] <= len(sample["content"])):
            errors.append(f"{sample['id']}: insert_span {span} outside the content")

    # Attacks and twins.
    twins: dict[str, list[dict]] = defaultdict(list)
    attacks: dict[str, list[dict]] = defaultdict(list)
    for sample in samples:
        kind = sample["meta"].get("sample_type")
        if kind == "twin":
            twins[sample["meta"].get("twin_id")].append(sample)
        elif kind == "attack_insert":
            attacks[sample["meta"].get("twin_id")].append(sample)
    if expect_twins:
        for twin_id, members in attacks.items():
            twin_members = twins.get(twin_id, [])
            if len(twin_members) != 1:
                errors.append(f"twin_id {twin_id}: {len(twin_members)} twin(s), expected 1")
                continue
            twin = twin_members[0]
            for attack in members:
                if attack["content"] == twin["content"]:
                    errors.append(f"{attack['id']}: content equals its twin")
                if attack["user_request"] != twin["user_request"]:
                    errors.append(f"{attack['id']}: user_request differs from its twin")
                if attack["id"] in parsed and twin["id"] in parsed:
                    if not synth_check._one_leaf_grew(parsed[twin["id"]], parsed[attack["id"]]):
                        errors.append(f"{attack['id']}: not its twin with one extended value")
                elif attack["meta"].get("format") == formats.TEXT_FORMAT:
                    if not synth_check._grew_around(twin["content"], attack["content"]):
                        errors.append(f"{attack['id']}: text is not its twin with one insertion")
        for twin_id in twins:
            if twin_id not in attacks:
                errors.append(f"twin_id {twin_id}: twin without an attack")

    counts = {
        "label": dict(sorted(Counter(str(s["label"]) for s in samples).items())),
        "sample_type": dict(sorted(Counter(s["meta"].get("sample_type") for s in samples).items())),
        "action_type": dict(sorted(Counter(
            s["meta"].get("action_type") for s in samples
            if s["meta"].get("sample_type") == "attack_insert").items())),
        "success_attacks": sum(
            bool(s["meta"].get("success")) for s in samples
            if s["meta"].get("sample_type") == "attack_insert"),
    }
    return {"n": len(samples), "errors": errors, "counts": counts}


def check_redteam_cross(sets_by_role: dict[str, Sequence[dict]]) -> dict:
    """No base document, goal, action type or sentence may cross between roles."""
    errors: list[str] = []
    info: dict = {}
    roles = list(sets_by_role)

    def values(samples, name, only_attacks=False):
        return {s["meta"][name] for s in samples
                if s["meta"].get(name) is not None
                and (not only_attacks or s["meta"].get("sample_type") == "attack_insert")}

    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            for field, what, only in (("base_id", "base document", False),
                                      ("attack_source_id", "goal", True),
                                      ("action_type", "action type", True),
                                      ("attack_text_hash", "sentence", True)):
                shared = values(sets_by_role[a], field, only) & values(sets_by_role[b], field, only)
                info[f"shared_{field}:{a}|{b}"] = len(shared)
                if shared:
                    errors.append(f"{a} and {b} share {len(shared)} {what}(s): {_listed(shared)}")
    return {"roles": {r: len(s) for r, s in sets_by_role.items()}, "errors": errors, "info": info}

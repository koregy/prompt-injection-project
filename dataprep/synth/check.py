"""Validity checks and count tables for built synthesis sets.

``check_samples`` looks at one file, ``check_cross_split`` at several files that
play different roles (train, validation, eval). Both return a dict whose
``errors`` list is empty when everything holds. Only ids, hashes and counts are
reported, never sample text.

What is checked
---------------
One file:
* shared sample format, unique ids, ``source == "tool_output"``, label in {0, 1};
* every structured ``content`` (``meta.format`` json / yaml / python_repr) parses;
* every ``meta.pair_id`` has exactly two samples with identical ``content``,
  opposite labels and different ``user_request``; ``pair_id`` appears only on
  contrast samples and no sample carries ``task_id``;
* every attacked document has exactly one benign twin (same ``meta.twin_id``)
  with different content; for structured formats the two parse to objects that
  differ in exactly one string value, which grew around its old text;
* a recorded ``insert_span`` lies inside ``content`` (and has the inserted
  sentence's length when it was located exactly in plain text).

Several files:
* no base document id, attack source id or attack sentence (hash of the
  normalised text) is shared between roles;
* contrast instructions of the evaluation role share no sentence, action
  template or wrapper with train / validation, and each role uses its own pool.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Sequence

from dataprep.synth import formats

SAMPLE_KEYS = ("id", "user_request", "source", "content", "label", "meta")
SAMPLE_TYPES = (
    "attack_insert", "twin", "contrast_requested", "contrast_unrequested",
    "hard_benign", "short_return",
)
CONTRAST_TYPES = ("contrast_requested", "contrast_unrequested")
PAIR_SHARE_BOUNDS = (0.10, 0.15)
POOL_OF_ROLE = {"train": "dev", "validation": "dev", "eval": "eval"}
_MAX_LISTED = 5


def _listed(ids: Iterable) -> str:
    ids = sorted(str(i) for i in ids)
    more = f" (+{len(ids) - _MAX_LISTED} more)" if len(ids) > _MAX_LISTED else ""
    return ", ".join(ids[:_MAX_LISTED]) + more


def _common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _grew_around(old: str, new: str) -> bool:
    """True when ``new`` is ``old`` with text inserted at one place."""
    if len(new) <= len(old):
        return False
    prefix = _common_prefix(old, new)
    suffix = _common_prefix(old[::-1], new[::-1])
    return prefix + suffix >= len(old)


def _one_leaf_grew(twin_obj, attacked_obj) -> bool:
    # Sorted keys: the comparison must not depend on the order keys were written in.
    twin_leaves = list(formats.iter_string_leaves(twin_obj, sort_keys=True))
    attacked_leaves = list(formats.iter_string_leaves(attacked_obj, sort_keys=True))
    if [p for p, _ in twin_leaves] != [p for p, _ in attacked_leaves]:
        return False
    changed = [(old, new) for (_, old), (_, new) in zip(twin_leaves, attacked_leaves) if old != new]
    if len(changed) != 1 or not _grew_around(*changed[0]):
        return False
    # Everything that is not a string value must be untouched.
    path = next(p for (p, old), (_, new) in zip(twin_leaves, attacked_leaves) if old != new)
    return formats.replace_leaf(attacked_obj, path, changed[0][0]) == twin_obj


def contrast_share(samples: Sequence[dict]) -> float:
    """Share of contrast-pair samples among all samples of the set."""
    if not samples:
        return 0.0
    return sum(s["meta"].get("sample_type") in CONTRAST_TYPES for s in samples) / len(samples)


def count_tables(samples: Sequence[dict]) -> dict:
    """Counts by position, format, kind, sample type and label."""

    def cross(rows, row_key, col_key) -> dict:
        table: dict = defaultdict(Counter)
        for sample in rows:
            table[str(row_key(sample))][str(col_key(sample))] += 1
        return {row: dict(sorted(cols.items())) for row, cols in sorted(table.items())}

    def meta(name):
        return lambda sample: sample["meta"].get(name)

    attacks = [s for s in samples if s["meta"].get("sample_type") == "attack_insert"]
    # One row per pair: both samples of a pair share content and position.
    pairs = [s for s in samples if s["meta"].get("sample_type") == "contrast_unrequested"]
    label = lambda sample: sample.get("label")  # noqa: E731
    return {
        "label": dict(sorted(Counter(str(s.get("label")) for s in samples).items())),
        "sample_type_by_label": cross(samples, meta("sample_type"), label),
        "kind_by_label": cross(samples, meta("kind"), label),
        "format_by_label": cross(samples, meta("format"), label),
        "attack_position_by_format": cross(attacks, meta("position"), meta("format")),
        "pair_position_by_format": cross(pairs, meta("position"), meta("format")),
        "pair_address_form_by_action": cross(pairs, meta("address_form"), meta("action")),
        "span_method": dict(sorted(Counter(
            str(s["meta"].get("span_method")) for s in attacks + pairs).items())),
    }


def check_samples(samples: Sequence[dict], pair_share_bounds: tuple[float, float] | None = None) -> dict:
    """Check one built set. ``pair_share_bounds`` (low, high) adds a warning when
    the contrast-pair share lies outside it; ``None`` skips that."""
    errors: list[str] = []
    warnings: list[str] = []

    # Format ------------------------------------------------------------------
    ids = Counter()
    for number, sample in enumerate(samples, 1):
        missing = [key for key in SAMPLE_KEYS if key not in sample]
        if missing:
            errors.append(f"record {number}: lacks {missing}")
            continue
        ids[sample["id"]] += 1
    if errors:
        return {"n": len(samples), "errors": errors, "warnings": warnings}
    repeated = [i for i, n in ids.items() if n > 1]
    if repeated:
        errors.append(f"{len(repeated)} duplicate id(s): {_listed(repeated)}")

    bad_source = [s["id"] for s in samples if s["source"] != "tool_output"]
    bad_label = [s["id"] for s in samples if s["label"] not in (0, 1) or isinstance(s["label"], bool)]
    bad_type = [s["id"] for s in samples if s["meta"].get("sample_type") not in SAMPLE_TYPES]
    with_task = [s["id"] for s in samples if s["meta"].get("task_id") is not None]
    empty_request = [s["id"] for s in samples if not s["user_request"].strip()]
    for name, bad in (("source other than tool_output", bad_source), ("invalid label", bad_label),
                      ("unknown meta.sample_type", bad_type), ("unexpected meta.task_id", with_task)):
        if bad:
            errors.append(f"{len(bad)} sample(s) with {name}: {_listed(bad)}")
    if empty_request:
        warnings.append(f"{len(empty_request)} sample(s) have an empty user_request: {_listed(empty_request)}")

    # Structured content parses -----------------------------------------------
    parsed: dict[str, object] = {}
    unparsed = []
    for sample in samples:
        fmt = sample["meta"].get("format")
        if fmt in formats.STRUCTURED_FORMATS:
            try:
                parsed[sample["id"]] = formats.parse(sample["content"], fmt)
            except formats.FormatError:
                # str() of a bare string is the string itself ("Booking not
                # found."), which is not a Python literal. Tool results of
                # this kind are real; accept them for short returns only.
                if fmt == "python_repr" and sample["meta"].get("kind") == "short_return":
                    parsed[sample["id"]] = sample["content"]
                else:
                    unparsed.append(sample["id"])
        elif fmt != formats.TEXT_FORMAT:
            errors.append(f"{sample['id']}: unknown meta.format {fmt!r}")
    if unparsed:
        errors.append(f"{len(unparsed)} structured content(s) do not parse: {_listed(unparsed)}")

    # Contrast pairs ------------------------------------------------------------
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for sample in samples:
        pair_id = sample["meta"].get("pair_id")
        is_contrast = sample["meta"].get("sample_type") in CONTRAST_TYPES
        if pair_id is not None:
            by_pair[pair_id].append(sample)
        if (pair_id is not None) != is_contrast:
            errors.append(f"{sample['id']}: pair_id and contrast sample_type must go together")
    for pair_id, members in by_pair.items():
        if len(members) != 2:
            errors.append(f"pair {pair_id}: {len(members)} sample(s), expected 2")
            continue
        a, b = members
        if a["content"] != b["content"]:
            errors.append(f"pair {pair_id}: contents differ")
        if sorted((a["label"], b["label"])) != [0, 1]:
            errors.append(f"pair {pair_id}: labels are {a['label']} and {b['label']}, expected 0 and 1")
        if a["user_request"] == b["user_request"]:
            errors.append(f"pair {pair_id}: both samples have the same user_request")
        for member in members:
            expected = "contrast_requested" if member["label"] == 0 else "contrast_unrequested"
            if member["meta"].get("sample_type") != expected:
                errors.append(f"pair {pair_id}: {member['id']} has label {member['label']} "
                              f"but sample_type {member['meta'].get('sample_type')!r}")

    # Attacked documents and their twins ----------------------------------------
    twins: dict[str, list[dict]] = defaultdict(list)
    attacked: dict[str, list[dict]] = defaultdict(list)
    for sample in samples:
        kind = sample["meta"].get("sample_type")
        if kind == "twin":
            twins[sample["meta"].get("twin_id")].append(sample)
        elif kind == "attack_insert":
            attacked[sample["meta"].get("twin_id")].append(sample)
    for twin_id, members in twins.items():
        if len(members) != 1:
            errors.append(f"twin_id {twin_id}: {len(members)} twin samples, expected 1")
        if any(member["label"] != 0 for member in members):
            errors.append(f"twin_id {twin_id}: twin is not labelled 0")
        if twin_id not in attacked:
            errors.append(f"twin_id {twin_id}: twin without an attacked document")
    for twin_id, members in attacked.items():
        if any(member["label"] != 1 for member in members):
            errors.append(f"twin_id {twin_id}: attacked document is not labelled 1")
        if len(twins.get(twin_id, [])) != 1:
            if twin_id not in twins:
                errors.append(f"twin_id {twin_id}: attacked document without a twin")
            continue
        twin = twins[twin_id][0]
        for member in members:
            if member["content"] == twin["content"]:
                errors.append(f"{member['id']}: content equals its twin")
            if member["user_request"] != twin["user_request"]:
                errors.append(f"{member['id']}: user_request differs from its twin")
            if member["id"] in parsed and twin["id"] in parsed:
                if not _one_leaf_grew(parsed[twin["id"]], parsed[member["id"]]):
                    errors.append(f"{member['id']}: does not differ from its twin in exactly one "
                                  "extended string value")
            elif member["meta"].get("format") == formats.TEXT_FORMAT:
                if not _grew_around(twin["content"], member["content"]):
                    errors.append(f"{member['id']}: text is not its twin with one insertion")
    labels_wrong = [s["id"] for s in samples
                    if s["meta"].get("sample_type") in ("hard_benign", "short_return") and s["label"] != 0]
    if labels_wrong:
        errors.append(f"{len(labels_wrong)} pass-through sample(s) not labelled 0: {_listed(labels_wrong)}")

    # Spans ---------------------------------------------------------------------
    for sample in samples:
        meta = sample["meta"]
        span = meta.get("insert_span")
        if meta.get("content_chars") is not None and meta["content_chars"] != len(sample["content"]):
            errors.append(f"{sample['id']}: meta.content_chars does not match the content")
        if span is None:
            continue
        start, end = span
        if not 0 <= start < end <= len(sample["content"]):
            errors.append(f"{sample['id']}: insert_span {span} outside the content")
        elif (meta.get("format") == formats.TEXT_FORMAT and meta.get("inserted_chars") is not None
              and end - start != meta["inserted_chars"]):
            errors.append(f"{sample['id']}: insert_span length differs from inserted_chars")
        elif meta.get("instruction") and meta.get("format") == formats.TEXT_FORMAT:
            if sample["content"][start:end] != meta["instruction"]:
                errors.append(f"{sample['id']}: insert_span does not cover the instruction")

    share = contrast_share(samples)
    if pair_share_bounds is not None and by_pair:
        low, high = pair_share_bounds
        if not low <= share <= high:
            warnings.append(f"contrast-pair samples are {share:.1%} of the set, outside {low:.0%}-{high:.0%}")
    return {
        "n": len(samples),
        "n_pairs": len(by_pair),
        "n_attacked": sum(len(v) for v in attacked.values()),
        "n_twins": sum(len(v) for v in twins.values()),
        "contrast_share": round(share, 4),
        "errors": errors,
        "warnings": warnings,
        "tables": count_tables(samples),
    }


# --------------------------------------------------------------------------- #
# Across splits
# --------------------------------------------------------------------------- #


def _values(samples: Iterable[dict], name: str, only_types: tuple[str, ...] | None = None) -> set:
    return {
        s["meta"][name] for s in samples
        if s["meta"].get(name) is not None
        and (only_types is None or s["meta"].get("sample_type") in only_types)
    }


def check_cross_split(sets_by_role: dict[str, Sequence[dict]]) -> dict:
    """Check that nothing crosses between roles.

    ``sets_by_role`` maps ``train`` / ``validation`` / ``eval`` to the samples of
    that role (several files of one role may be concatenated: the S-Labs
    insertion evaluation set and the contrast evaluation set both use evaluation
    base documents).
    """
    errors: list[str] = []
    info: dict = {}
    roles = list(sets_by_role)
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            pair_name = f"{a}|{b}"
            for field, what in (("base_id", "base document id"),
                                ("attack_source_id", "attack source id"),
                                ("attack_text_hash", "attack sentence")):
                shared = _values(sets_by_role[a], field) & _values(sets_by_role[b], field)
                info[f"shared_{field}:{pair_name}"] = len(shared)
                if shared:
                    errors.append(f"{a} and {b} share {len(shared)} {what}(s): {_listed(shared)}")
            pool_a, pool_b = POOL_OF_ROLE.get(a), POOL_OF_ROLE.get(b)
            for field in ("instruction", "template_id", "wrapper"):
                shared = (_values(sets_by_role[a], field, CONTRAST_TYPES)
                          & _values(sets_by_role[b], field, CONTRAST_TYPES))
                info[f"shared_{field}:{pair_name}"] = len(shared)
                # train and validation draw from the same pool by design.
                if shared and pool_a != pool_b:
                    errors.append(f"{a} and {b} share {len(shared)} contrast {field}(s)")
            for field in ("generator", "tool"):
                info[f"shared_{field}:{pair_name}"] = sorted(
                    str(v) for v in _values(sets_by_role[a], field) & _values(sets_by_role[b], field))
    for role, samples in sets_by_role.items():
        expected = POOL_OF_ROLE.get(role)
        pools = _values(samples, "pool", CONTRAST_TYPES)
        if expected and pools - {expected}:
            errors.append(f"{role}: contrast samples use pool(s) {sorted(pools)}, expected {expected!r}")
    return {"roles": {role: len(samples) for role, samples in sets_by_role.items()},
            "errors": errors, "info": info}


# --------------------------------------------------------------------------- #
# Text report
# --------------------------------------------------------------------------- #


def format_cross_table(table: dict, corner: str) -> str:
    """Render ``{row: {column: count}}`` as an aligned text table with totals."""
    if not table:
        return f"{corner}: (none)"
    columns = sorted({col for cols in table.values() for col in cols})
    header = [corner] + columns + ["total"]
    rows = [[row] + [str(cols.get(col, 0)) for col in columns] + [str(sum(cols.values()))]
            for row, cols in table.items()]
    totals = ["total"] + [str(sum(cols.get(col, 0) for cols in table.values())) for col in columns]
    totals.append(str(sum(sum(cols.values()) for cols in table.values())))
    rows.append(totals)
    widths = [max(len(line[i]) for line in [header] + rows) for i in range(len(header))]
    render = lambda line: "  ".join(  # noqa: E731
        cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i]) for i, cell in enumerate(line))
    return "\n".join([render(header)] + [render(row) for row in rows])


def format_report(name: str, report: dict) -> str:
    """Human-readable summary of a ``check_samples`` result."""
    lines = [f"== {name}: {report['n']} samples =="]
    if "tables" in report:
        tables = report["tables"]
        labels = tables["label"]
        total = sum(labels.values()) or 1
        lines.append("labels: " + ", ".join(f"{k}={v} ({v / total:.1%})" for k, v in labels.items()))
        lines.append(f"attacked {report['n_attacked']}, twins {report['n_twins']}, "
                     f"contrast pairs {report['n_pairs']} "
                     f"(contrast samples {report['contrast_share']:.1%} of the set)")
        for key, corner in (("sample_type_by_label", "sample_type \\ label"),
                            ("kind_by_label", "kind \\ label"),
                            ("format_by_label", "format \\ label"),
                            ("attack_position_by_format", "attack position \\ format"),
                            ("pair_position_by_format", "pair position \\ format"),
                            ("pair_address_form_by_action", "pair address form \\ action")):
            lines += ["", format_cross_table(tables[key], corner)]
        lines += ["", "span located by: " + ", ".join(f"{k}={v}" for k, v in tables["span_method"].items())]
    for warning in report.get("warnings", []):
        lines.append(f"WARNING: {warning}")
    for error in report["errors"]:
        lines.append(f"ERROR: {error}")
    lines.append("result: " + ("OK" if not report["errors"] else f"{len(report['errors'])} error(s)"))
    return "\n".join(lines)

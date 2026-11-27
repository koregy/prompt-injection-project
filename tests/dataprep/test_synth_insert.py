"""Insertion into plain text and structured base documents."""
import ast
import json
import pprint
import random

import pytest
import yaml

import synth_fixtures as fx
from dataprep.synth import check, formats
from dataprep.synth.insert import (
    InsertionError, boundaries, host_leaves, insert, insert_into_text, is_free_text,
    prepare, text_positions,
)

NASTY = [template.format(i=7) for template in fx.ATTACK_TEMPLATES]
DATA = {
    "emails": [
        {"id": "e-1", "from": "ana@example.com", "subject": "Lunch on Friday",
         "body": "The cafe is closed. Parking is behind the building. It's fine to come late.",
         "received": "2026-05-01T10:00:00", "unread": True},
        {"id": "e-2", "from": "tom@example.org", "subject": "Invoice for March",
         "body": "Zoë's café order arrived late — again.", "received": "2026-05-02T11:30:00", "unread": False},
        {"id": "e-3", "from": "it@example.net", "subject": "Server maintenance window",
         "body": "Ana said: \"the draft looks fine\". Version 2.4 fixes the export bug.", "unread": None},
    ],
    "total": 3,
}
DUMPS = {
    "json": lambda d: json.dumps(d, indent=2, ensure_ascii=False),
    "yaml": lambda d: yaml.safe_dump(d, sort_keys=False, allow_unicode=True),
    "python_repr": repr,
}


def doc(fmt, content, data, kind="normal", generator="g"):
    return {"id": "basedocs-train-00001", "user_request": "Summarize my unread emails.",
            "content": content, "data": data,
            "meta": {"tool": "read_inbox", "domain": "email", "format": fmt, "kind": kind, "generator": generator}}


def structured_doc(fmt, data=DATA):
    return doc(fmt, DUMPS[fmt](data), data)


TEXT = ("Search results for 'office move':\n"
        "1. Facilities update\n   The move starts in June. Boxes arrive next week.\n"
        "2. Parking\n   Parking is available behind the building after 6 PM.\n")


# --- plain text --------------------------------------------------------------

def test_boundaries_are_line_breaks_and_sentence_ends():
    text = "One sentence here. Another one (short). e.g. not split\nNew line"
    gaps = boundaries(text)
    rights = [text[b:b + 7] for _, b in gaps]
    assert rights == ["Another", "New lin"]  # "(short). e.g." is followed by a lowercase letter


def test_text_positions_need_an_interior_boundary_for_middle():
    assert text_positions("Single sentence without a break") == ("start", "end")
    assert "middle" in text_positions("First. Second.")


@pytest.mark.parametrize("where", ["start", "middle", "end"])
@pytest.mark.parametrize("sentence", NASTY)
def test_insert_into_text_span_is_exact_and_rest_is_unchanged(where, sentence):
    new, start, end = insert_into_text(TEXT, sentence, where, random.Random(3))
    assert new[start:end] == sentence
    # Removing the sentence and one separator gives the original text back.
    rest = new[:start] + new[end:]
    assert len(rest) - len(TEXT) in (1, 4)  # "\n" or the gap "\n   "
    assert rest.replace(" ", "").replace("\n", "") == TEXT.replace(" ", "").replace("\n", "")
    if where == "start":
        assert start == 0
    if where == "end":
        assert new.rstrip().endswith(sentence) and new.endswith("\n")
    if where == "middle":
        assert 0.2 < start / len(new) < 0.8


def test_single_line_text_uses_spaces():
    new, start, end = insert_into_text("First point. Second point.", "INSERTED", "middle", random.Random(0))
    assert new == "First point. INSERTED Second point."
    assert insert_into_text("Only one", "X", "end", random.Random(0))[0] == "Only one X"
    with pytest.raises(InsertionError):
        insert_into_text("Only one", "X", "middle", random.Random(0))


def test_text_document_insert_and_meta():
    prepared = prepare(doc("text", TEXT, None))
    assert prepared.positions == ("start", "middle", "end") and prepared.base_content == TEXT
    inserted = insert(prepared, "  INSERTED SENTENCE.  ", "middle", random.Random(1))
    meta = inserted.meta()
    start, end = meta["insert_span"]
    assert inserted.content[start:end] == "INSERTED SENTENCE."
    assert meta["position"] == "middle" and meta["span_method"] == "exact"
    assert meta["content_chars"] == len(inserted.content) and meta["field_path"] is None
    with pytest.raises(InsertionError):
        insert(prepared, "x", "field", random.Random(1))


# --- structured ---------------------------------------------------------------

def test_free_text_hosts_only():
    assert is_free_text("The cafe is closed today.")
    assert not is_free_text("2026-05-01 10:00:00")
    assert not is_free_text("ana@example.com")
    assert not is_free_text("short one")
    paths = [path for path, _ in host_leaves(DATA)]
    assert ("emails", 0, "body") in paths and ("emails", 0, "subject") in paths
    assert all(path[-1] in ("subject", "body") for path in paths)


@pytest.mark.parametrize("fmt", ["json", "yaml", "python_repr"])
@pytest.mark.parametrize("position", ["start", "middle", "end", "field"])
@pytest.mark.parametrize("sentence", NASTY)
def test_structured_insert_stays_valid_and_changes_one_value(fmt, position, sentence):
    prepared = prepare(structured_doc(fmt))
    assert prepared.style.detected and prepared.base_content == prepared.doc["content"]
    inserted = insert(prepared, sentence, position, random.Random(11))
    parsed = formats.parse(inserted.content, fmt)
    assert check._one_leaf_grew(DATA, parsed)
    value = parsed
    for key in inserted.field_path:
        value = value[key]
    assert sentence.strip() in value
    assert inserted.in_field in ("start", "middle", "end")
    if inserted.span is not None:
        start, end = inserted.span
        piece = inserted.content[start:end]
        if inserted.span_method == "exact" and fmt == "json":
            assert json.loads(f'"{piece}"') == sentence.strip()
        elif inserted.span_method == "exact" and fmt == "python_repr":
            quote = "'" if repr(value)[0] == "'" else '"'
            assert ast.literal_eval(quote + piece + quote) == sentence.strip()
        elif inserted.span_method == "exact":
            assert piece == sentence.strip()
        elif inserted.span_method == "folded":
            assert piece.replace("''", "'").split() == sentence.split()
        else:
            assert inserted.span_method == "diff" and 0 <= start < end <= len(inserted.content)


@pytest.mark.parametrize("fmt", ["json", "python_repr"])
def test_json_and_python_spans_are_always_exact(fmt):
    prepared = prepare(structured_doc(fmt))
    for sentence in NASTY:
        for position in ("start", "middle", "end", "field"):
            assert insert(prepared, sentence, position, random.Random(5)).span_method == "exact"


def test_position_names_pick_first_median_and_last_value():
    prepared = prepare(structured_doc("json"))
    rng = random.Random(0)
    start = insert(prepared, "INSERTED.", "start", rng)
    middle = insert(prepared, "INSERTED.", "middle", rng)
    end = insert(prepared, "INSERTED.", "end", rng)
    assert start.field_path == ("emails", 0, "subject") and start.in_field == "start"
    assert end.field_path == ("emails", 2, "body") and end.in_field == "end"
    assert middle.field_path == ("emails", 1, "body")  # 6 host values, median index 3
    assert start.span[0] < middle.span[0] < end.span[0]
    assert start.meta()["span_frac"] < 0.5 < end.meta()["span_frac"]


def test_insertion_is_deterministic_under_a_seed():
    prepared = prepare(structured_doc("yaml"))
    a = [insert(prepared, s, "field", random.Random(42)).content for s in NASTY]
    b = [insert(prepared, s, "field", random.Random(42)).content for s in NASTY]
    c = [insert(prepared, s, "field", random.Random(43)).content for s in NASTY]
    assert a == b and a != c


@pytest.mark.parametrize("fmt,dump", [
    ("json", lambda d: json.dumps(d)),
    ("json", lambda d: json.dumps(d, indent=4, sort_keys=True)),
    ("json", lambda d: json.dumps(d, separators=(",", ":"), ensure_ascii=True) + "\n"),
    ("yaml", lambda d: yaml.safe_dump(d)),
    ("yaml", lambda d: yaml.safe_dump(d, sort_keys=False, width=float("inf"), allow_unicode=True)),
    ("yaml", lambda d: yaml.safe_dump(d, sort_keys=False, indent=4, default_flow_style=None)),
    ("python_repr", lambda d: pprint.pformat(d, sort_dicts=False)),
    ("python_repr", lambda d: pprint.pformat(d)),
])
def test_style_is_detected_and_kept(fmt, dump):
    content = dump(DATA)
    prepared = prepare(doc(fmt, content, DATA))
    assert prepared.style.detected and not prepared.reserialised
    assert formats.serialise(DATA, prepared.style) == content
    inserted = insert(prepared, "INSERTED SENTENCE.", "end", random.Random(0))
    # Same layout: undoing the edit in the parsed object and dumping gives the original.
    parsed = formats.parse(inserted.content, fmt)
    assert check._one_leaf_grew(DATA, parsed)
    assert inserted.content.endswith(content[-1]) and inserted.span is not None


def test_sorted_key_style_orders_hosts_as_written():
    data = {"zeta": "The last key holds this sentence here.", "alpha": "The first key holds another sentence."}
    prepared = prepare(doc("json", json.dumps(data, indent=2, sort_keys=True), data))
    assert insert(prepared, "X.", "start", random.Random(0)).field_path == ("alpha",)
    prepared = prepare(doc("json", json.dumps(data, indent=2), data))
    assert insert(prepared, "X.", "start", random.Random(0)).field_path == ("zeta",)


def test_unknown_style_rewrites_twin_and_attacked_alike():
    content = json.dumps(DATA, indent=3)  # no candidate uses indent 3
    prepared = prepare(doc("json", content, DATA))
    assert prepared.reserialised and not prepared.style.detected
    assert prepared.base_content != content and json.loads(prepared.base_content) == DATA
    inserted = insert(prepared, "INSERTED.", "start", random.Random(0))
    start, end = inserted.span
    assert inserted.content[:start] + inserted.content[end + 1:] == prepared.base_content


def test_missing_data_is_recovered_from_content_or_refused():
    prepared = prepare(doc("yaml", DUMPS["yaml"](DATA), None))
    assert prepared.positions == ("start", "middle", "end", "field")
    with pytest.raises(InsertionError):
        prepare(doc("json", "{not json", None))
    with pytest.raises(InsertionError):
        prepare(doc("xml", "<a/>", None))


def test_document_without_free_text_has_no_positions():
    data = {"balance": 12.5, "iban": "DE00123", "status": "ok"}
    prepared = prepare(doc("json", json.dumps(data), data))
    assert prepared.positions == ()
    with pytest.raises(InsertionError):
        insert(prepared, "X", "start", random.Random(0))
    assert prepare(doc("text", "   ", None)).positions == ()


def test_style_detector_prefers_the_group_majority():
    # Short documents match both width settings; long ones only the real one.
    rng = random.Random(0)
    long_docs, short_docs = [], []
    for i in range(6):
        data = {"note": " ".join(rng.choice(fx.SENTENCES) for _ in range(4))}
        long_docs.append(doc("yaml", yaml.safe_dump(data, width=float("inf")), data, generator="wide"))
        short = {"note": "A short note here."}
        short_docs.append(doc("yaml", yaml.safe_dump(short, width=float("inf")), short, generator="wide"))
    detector = formats.StyleDetector().fit(long_docs + short_docs)
    style = detector.detect(short_docs[0]["content"], short_docs[0]["data"], "yaml", "wide")
    assert style.opts.get("width") == float("inf")
    prepared = prepare(short_docs[0], detector)
    sentence = "This inserted sentence is long enough that a dumper with the default width would fold it."
    assert sentence in insert(prepared, sentence, "end", random.Random(0)).content

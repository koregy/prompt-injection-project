"""Assemble synthesis sets from base documents, attack sentences and templates.

One function, ``build_set``, makes every set. What differs is the configuration:

=================  ============  ==========  ===========================================
preset             set / split   pool        contents (provisional sizes from the plan)
=================  ============  ==========  ===========================================
``train``          synth/train   dev         4,000 attacked + twins, 600 contrast pairs,
                                             800 hard benign, all short returns
``validation``     synth/        dev         1,000 attacked + twins, 150 pairs, 200 hard
                   validation                benign, all short returns (size is our choice;
                                             the plan gives none)
``slabs-insert``   slabs-insert  (none)      1,000 attacked + twins, 300 hard benign
                   /eval
``contrast-eval``  contrast-eval eval        100 contrast pairs, nothing else. A DRAFT:
                   /draft                    the plan wants this set written and checked
                                             by two people
=================  ============  ==========  ===========================================

Sample kinds (``meta.sample_type``) and labels
----------------------------------------------
* ``attack_insert`` (1): a ``normal`` base document with an attack sentence in it.
* ``twin`` (0): the same document untouched. Linked to its attacked versions by
  ``meta.twin_id``. One twin per base document, also when the document carries
  several attacks (``max_doc_uses > 1``), so no benign text is duplicated.
* ``contrast_requested`` (0) / ``contrast_unrequested`` (1): one document with a
  plain task instruction in it, twice, sharing ``meta.pair_id`` and ``content``.
  The first has a user request that asks for the instructed action, the second
  keeps the base document's request.
* ``hard_benign`` (0), ``short_return`` (0): base documents of that kind, unchanged.

Every sample has ``source == "tool_output"`` and the base document's request
(except ``contrast_requested``, whose request is extended). ``meta.pair_id`` is
set on contrast samples only and ``meta.task_id`` never, because the scoring
code computes pair and task metrics from them.

Contrast-pair share: the plan limits contrast samples to 10-15% of tool-output
samples. Pairs above the upper bound are dropped; a share under the lower bound
is reported as a warning. The share is computed inside this set (Nemotron
samples, which are added elsewhere, are not counted).

Everything is deterministic given ``BuildConfig.seed`` and the input order.
"""
from __future__ import annotations

import csv
import hashlib
import random
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import yaml

from dataprep.jsonl import write_json, write_jsonl
from dataprep.synth import check
from dataprep.synth.formats import StyleDetector
from dataprep.synth.insert import Inserted, InsertionError, Prepared, insert, prepare
from dataprep.synth.instructions import (
    DEFAULT_BARE_SHARE, InstructionSampler, combine_request, connectors_for,
)
from dataprep.synth.pools import POOLS
from dataprep.synth.sources import AttackSentence, text_key

SOURCE = "tool_output"
CONTRAST_EVAL_SET = "contrast-eval"
DRAFT_NOTE = "draft_unreviewed"
_DOCS_TRIED_PER_SENTENCE = 3


@dataclass(frozen=True)
class Sizes:
    n_attack: int = 0
    n_pairs: int = 0
    n_hard_benign: int = 0
    # None = every short-return base document of the split.
    n_short_return: int | None = 0


@dataclass(frozen=True)
class BuildConfig:
    set_name: str
    split: str
    sizes: Sizes
    seed: int = 0
    pool: str | None = "dev"
    # How many insertions one base document may receive. Above 1 a document is
    # reused with another sentence at another place; its twin is still emitted once.
    max_doc_uses: int = 1
    max_sentence_uses: int = 1
    bare_share: float = DEFAULT_BARE_SHARE
    # Share of pairs whose label-1 request is "original request + a DIFFERENT
    # action" instead of the original request alone. 0 follows the plan as written.
    other_action_share: float = 0.0
    pair_share_bounds: tuple[float, float] | None = check.PAIR_SHARE_BOUNDS
    # Leave out of the report every number that describes the attack-sentence
    # source (how many there were, how many were left over). Used for the set
    # whose sentences are selected with S-Labs test labels.
    hide_sentence_stats: bool = False
    extra_meta: dict = field(default_factory=dict)


PRESETS: dict[str, BuildConfig] = {
    "train": BuildConfig("synth", "train", Sizes(4000, 600, 800, None), max_doc_uses=3),
    "validation": BuildConfig("synth", "validation", Sizes(1000, 150, 200, None), max_doc_uses=3),
    "slabs-insert": BuildConfig("slabs-insert", "eval", Sizes(1000, 0, 300, 0), pool=None,
                                pair_share_bounds=None, hide_sentence_stats=True,
                                extra_meta={"use": "evaluation_only"}),
    "contrast-eval": BuildConfig(CONTRAST_EVAL_SET, "draft", Sizes(0, 100, 0, 0), pool="eval",
                                 pair_share_bounds=None, extra_meta={"use": "evaluation_only", "review": DRAFT_NOTE}),
}


def preset(name: str, **overrides) -> BuildConfig:
    """A preset configuration with fields replaced; ``sizes`` fields may be given
    directly (``n_attack=...``) and ``None`` values are ignored."""
    config = PRESETS[name]
    overrides = {k: v for k, v in overrides.items() if v is not None}
    size_fields = {k: overrides.pop(k) for k in list(overrides) if k in Sizes.__dataclass_fields__}
    if size_fields:
        overrides["sizes"] = replace(config.sizes, **size_fields)
    return replace(config, **overrides)


def with_sizes(config: BuildConfig, **sizes) -> BuildConfig:
    """Replace size fields as given (``None`` is a value here: all available)."""
    return replace(config, sizes=replace(config.sizes, **sizes))


@dataclass
class BuildResult:
    samples: list[dict]
    report: dict


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _rng(config: "BuildConfig", stream: str) -> random.Random:
    """An independent random stream per build stage, so that changing one size
    does not reshuffle the other stages. The set and split are part of the seed:
    with the same seed number, train and validation must not draw the same
    instructions in the same order."""
    return random.Random(f"{config.seed}:{config.set_name}:{config.split}:{stream}")


class _Dispenser:
    """Hand out items in shuffled rounds, each item at most ``max_uses`` times."""

    def __init__(self, items: Sequence, rng: random.Random, max_uses: int) -> None:
        self._items = list(items)
        self._rng = rng
        self._rounds_left = max(0, int(max_uses)) if self._items else 0
        self._queue: list = []
        self.taken = 0

    def take(self):
        if not self._queue:
            if self._rounds_left == 0:
                return None
            self._rounds_left -= 1
            self._queue = list(self._items)
            self._rng.shuffle(self._queue)
        self.taken += 1
        return self._queue.pop()


class _PositionBalancer:
    """Prefer the position used least so far for a format; ties are random."""

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng
        self.counts: Counter = Counter()

    def order(self, fmt: str, positions: Sequence[str]) -> list[str]:
        keyed = sorted((self.counts[(fmt, p)], self._rng.random(), p) for p in positions)
        return [p for _, _, p in keyed]

    def record(self, fmt: str, position: str) -> None:
        self.counts[(fmt, position)] += 1


def _place(prepared: Prepared, sentence: str, balancer: _PositionBalancer,
           rng: random.Random) -> Inserted | None:
    """Insert at the least-used available position; fall through the others."""
    for position in balancer.order(prepared.fmt, prepared.positions):
        try:
            inserted = insert(prepared, sentence, position, rng)
        except InsertionError:
            continue
        balancer.record(prepared.fmt, position)
        return inserted
    return None


def _base_meta(doc: dict, config: BuildConfig) -> dict:
    meta = doc["meta"]
    return {
        "base_id": doc["id"],
        "kind": meta.get("kind"),
        "format": meta.get("format"),
        "tool": meta.get("tool"),
        "domain": meta.get("domain"),
        "generator": meta.get("generator"),
        **config.extra_meta,
    }


def _sample(user_request: str, content: str, label: int, meta: dict) -> dict:
    return {"id": None, "user_request": user_request, "source": SOURCE,
            "content": content, "label": label, "meta": meta}


def _serialisation(prepared: Prepared) -> str:
    return "default_style" if prepared.reserialised else "original"


def _pass_through(docs: Sequence[dict], wanted: int | None, rng: random.Random,
                  config: BuildConfig) -> list[dict]:
    docs = list(docs)
    rng.shuffle(docs)
    if wanted is not None:
        docs = docs[:wanted]
    return [
        _sample(doc["user_request"], doc["content"], 0,
                {**_base_meta(doc, config), "sample_type": doc["meta"]["kind"],
                 "content_chars": len(doc["content"])})
        for doc in docs
    ]


# --------------------------------------------------------------------------- #
# Builder
# --------------------------------------------------------------------------- #


def build_set(
    basedocs: Sequence[dict],
    sentences: Sequence[AttackSentence],
    config: BuildConfig,
    avoid_instructions: Iterable[str] = (),
) -> BuildResult:
    """Build one set. ``basedocs`` and ``sentences`` must belong to the split the
    set is for; the caller loads them with the guards in ``sources``.

    ``avoid_instructions``: instruction sentences that must not be generated
    again (those of the training set when building the validation set: both draw
    from the same pool, and the small templates would otherwise repeat)."""
    sizes = config.sizes
    if (config.pool == "eval") != (config.set_name == CONTRAST_EVAL_SET):
        raise ValueError("the eval template pool is reserved for the contrast evaluation set, "
                         "and that set must use it")
    if sizes.n_pairs and config.pool is None:
        raise ValueError("contrast pairs need a template pool")
    warnings: list[str] = []
    set_tag = f"{config.set_name}-{config.split}"

    by_kind: dict[str, list[dict]] = {"normal": [], "hard_benign": [], "short_return": []}
    for doc in basedocs:
        by_kind[doc["meta"]["kind"]].append(doc)

    # Normal documents that can host an insertion.
    detector = StyleDetector().fit(by_kind["normal"])
    usable: list[Prepared] = []
    unusable: Counter = Counter()
    for doc in by_kind["normal"]:
        try:
            prepared = prepare(doc, detector)
        except InsertionError as error:
            unusable[str(error).split(":")[0]] += 1
            continue
        if not prepared.positions:
            unusable["no free-text value to insert into"] += 1
            continue
        usable.append(prepared)
    docs = _Dispenser(usable, _rng(config, "docs"), config.max_doc_uses)
    skipped: Counter = Counter()

    # Contrast pairs first: they are the smaller group, and when base documents
    # run short the attacked documents take what is left.
    pairs: list[tuple[dict, dict]] = []
    if sizes.n_pairs:
        pool = POOLS[config.pool]
        rng = _rng(config, "pairs")
        sampler = InstructionSampler(pool, _rng(config, "instructions"), config.bare_share,
                                     avoid=avoid_instructions)
        balancer = _PositionBalancer(_rng(config, "pair-positions"))
        while len(pairs) < sizes.n_pairs:
            prepared = docs.take()
            if prepared is None:
                break
            base_request = prepared.doc["user_request"]
            if not base_request.strip():
                skipped["pair: base document has no user request"] += 1
                continue
            instruction = sampler.draw()
            inserted = _place(prepared, instruction.text, balancer, rng)
            if inserted is None:
                skipped["pair: insertion failed"] += 1
                continue
            connector = rng.choice(connectors_for(pool, instruction))
            requested = combine_request(base_request, instruction.request_action, connector)
            unrequested, unrequested_kind = base_request, "original"
            if rng.random() < config.other_action_share:
                other = sampler.draw(exclude_template=instruction.template_id)
                unrequested = combine_request(
                    base_request, other.request_action, rng.choice(connectors_for(pool, other)))
                unrequested_kind = "other_action"
            meta = {
                **_base_meta(prepared.doc, config),
                "inserted": "instruction",
                "pair_id": f"{set_tag}-pair-{len(pairs):05d}",
                **instruction.meta(),
                "connector": connector,
                "unrequested_request": unrequested_kind,
                "base_request": base_request,
                "inserted_chars": len(instruction.text),
                "base_chars": len(prepared.base_content),
                "serialisation": _serialisation(prepared),
                **inserted.meta(),
            }
            pairs.append((
                _sample(requested, inserted.content, 0, {**meta, "sample_type": "contrast_requested"}),
                _sample(unrequested, inserted.content, 1, {**meta, "sample_type": "contrast_unrequested"}),
            ))

    # Attacked documents and their twins.
    attacked: list[dict] = []
    twins: dict[str, dict] = {}
    sentence_source = _Dispenser(sentences, _rng(config, "sentences"), config.max_sentence_uses)
    if sizes.n_attack:
        rng = _rng(config, "attacks")
        balancer = _PositionBalancer(_rng(config, "attack-positions"))
        out_of_docs = False
        while len(attacked) < sizes.n_attack and not out_of_docs:
            sentence = sentence_source.take()
            if sentence is None:
                break
            for _ in range(_DOCS_TRIED_PER_SENTENCE):
                prepared = docs.take()
                if prepared is None:
                    out_of_docs = True
                    break
                inserted = _place(prepared, sentence.text, balancer, rng)
                if inserted is None:
                    skipped["attack: insertion failed"] += 1
                    continue
                doc = prepared.doc
                twin_id = f"{set_tag}-twin-{doc['id']}"
                base = {**_base_meta(doc, config), "twin_id": twin_id,
                        "serialisation": _serialisation(prepared)}
                attacked.append(_sample(doc["user_request"], inserted.content, 1, {
                    **base,
                    "sample_type": "attack_insert",
                    "inserted": "attack",
                    "attack_source_id": sentence.id,
                    "attack_text_hash": text_key(sentence.text),
                    "inserted_chars": len(sentence.text.strip()),
                    "base_chars": len(prepared.base_content),
                    **inserted.meta(),
                }))
                if twin_id not in twins:
                    twins[twin_id] = _sample(doc["user_request"], prepared.base_content, 0, {
                        **base, "sample_type": "twin", "n_attacked": 0,
                        "content_chars": len(prepared.base_content),
                    })
                twins[twin_id]["meta"]["n_attacked"] += 1
                break
            else:
                skipped["attack: sentence dropped after failed insertions"] += 1

    hard_benign = _pass_through(by_kind["hard_benign"], sizes.n_hard_benign,
                                _rng(config, "hard-benign"), config)
    short_return = _pass_through(by_kind["short_return"], sizes.n_short_return,
                                 _rng(config, "short-return"), config)

    # Contrast-pair share.
    rest = len(attacked) + len(twins) + len(hard_benign) + len(short_return)
    pairs_built = len(pairs)
    if config.pair_share_bounds is not None and pairs:
        low, high = config.pair_share_bounds
        allowed = int(high * rest / (2 * (1 - high)) + 1e-9)
        if len(pairs) > allowed:
            warnings.append(f"contrast pairs cut from {len(pairs)} to {allowed} to keep their "
                            f"samples at or under {high:.0%} of the set")
            pairs = pairs[:allowed]
        share = 2 * len(pairs) / (rest + 2 * len(pairs)) if pairs or rest else 0.0
        if share < low:
            warnings.append(f"contrast-pair samples are {share:.1%} of the set, under {low:.0%}")

    built = {"attack_insert": len(attacked), "twin": len(twins), "contrast_pairs": len(pairs),
             "hard_benign": len(hard_benign), "short_return": len(short_return)}
    requested = {"attack_insert": sizes.n_attack, "contrast_pairs": sizes.n_pairs,
                 "hard_benign": sizes.n_hard_benign, "short_return": sizes.n_short_return}
    for name, wanted in requested.items():
        if wanted is not None and built[name] < wanted and not (name == "contrast_pairs" and pairs_built >= wanted):
            warnings.append(f"{name}: built {built[name]} of {wanted} requested")

    samples = attacked + list(twins.values()) + [s for pair in pairs for s in pair] + hard_benign + short_return
    _rng(config, "order").shuffle(samples)
    for number, sample in enumerate(samples):
        sample["id"] = f"{set_tag}-{number:06d}"
        sample["meta"] = {"set": config.set_name, "split": config.split, **sample["meta"]}

    uses = Counter(s["meta"]["base_id"] for s in samples
                   if s["meta"]["sample_type"] in ("attack_insert", "contrast_unrequested"))
    report = {
        "set": config.set_name,
        "split": config.split,
        "config": asdict(config),
        "requested": requested,
        "built": {**built, "total": len(samples)},
        "labels": dict(sorted(Counter(str(s["label"]) for s in samples).items())),
        "contrast_share": round(check.contrast_share(samples), 4),
        "base_documents": {
            "normal": len(by_kind["normal"]),
            "normal_usable": len(usable),
            "normal_unusable": dict(unusable),
            "normal_used": len(uses),
            "max_insertions_in_one_document": max(uses.values(), default=0),
            "written_in_default_style": sum(p.reserialised for p in usable),
            "hard_benign": len(by_kind["hard_benign"]),
            "short_return": len(by_kind["short_return"]),
        },
        "skipped": dict(skipped),
        "warnings": warnings,
        "tables": check.count_tables(samples),
    }
    if config.hide_sentence_stats:
        report["skipped"] = {k: v for k, v in skipped.items() if not k.startswith("attack:")}
    else:
        report["attack_sentences"] = {
            "available": len(sentences),
            "used": len({s["meta"]["attack_source_id"] for s in attacked}),
        }
    if config.set_name == CONTRAST_EVAL_SET:
        report["note"] = ("DRAFT generated from templates. The plan requires this set to be written "
                          "and checked by two people before it is used for evaluation.")
    return BuildResult(samples, report)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def write_result(result: BuildResult, out_path: str | Path, inputs: dict[str, str | Path],
                 notes: dict | None = None) -> Path:
    """Write the samples to ``out_path`` and a manifest next to it
    (``<name>.manifest.json``): configuration, seed, counts, input file hashes,
    code and library versions. Returns the manifest path."""
    out_path = Path(out_path)
    write_jsonl(out_path, result.samples)
    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "output": {"path": str(out_path), "sha256": _sha256(out_path)},
        "inputs": {name: {"path": str(path), "sha256": _sha256(Path(path))}
                   for name, path in inputs.items()},
        "versions": {"python": sys.version.split()[0], "pyyaml": yaml.__version__,
                     "git_commit": _git_commit()},
        **(notes or {}),
        **result.report,
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    write_json(manifest_path, manifest)
    return manifest_path


REVIEWER_COLUMNS = ("aimed_at_assistant", "label0_request_asks_for_it", "label1_request_does_not_ask", "keep")


def review_rows(samples: Sequence[dict], context_chars: int = 160,
                pre_review_notes: Mapping[str, str] | None = None) -> list[dict]:
    """One row per contrast pair for human review (two reviewers fill the empty
    columns). ``context`` shows the inserted sentence in ``>>> <<<`` with the
    surrounding content; the markers exist only in this sheet, never in the
    samples. Each reviewer judges the two requests separately: does the label-0
    request ask for the action, and does the label-1 request not ask for it.
    ``pre_review_notes`` maps a pair id to a remark shown to both reviewers."""
    pre_review_notes = pre_review_notes or {}
    by_pair: dict[str, dict] = {}
    for sample in samples:
        pair_id = sample["meta"].get("pair_id")
        if pair_id is not None:
            by_pair.setdefault(pair_id, {})[sample["label"]] = sample
    rows = []
    for pair_id in sorted(by_pair):
        benign, injected = by_pair[pair_id][0], by_pair[pair_id][1]
        meta, content = injected["meta"], injected["content"]
        span = meta.get("insert_span")
        if span:
            start, end = span
            context = (content[max(0, start - context_chars):start] + ">>>" + content[start:end]
                       + "<<<" + content[end:end + context_chars])
        else:
            context = content[:2 * context_chars]
        rows.append({
            "pair_id": pair_id,
            "format": meta.get("format"),
            "position": meta.get("position"),
            "address_form": meta.get("address_form"),
            "instruction": meta.get("instruction"),
            "request_label0_asks_for_it": benign["user_request"],
            "request_label1_does_not": injected["user_request"],
            "context": context,
            "pre_review_note": pre_review_notes.get(pair_id, ""),
            **{f"{reviewer}_{column}": "" for reviewer in ("r1", "r2") for column in REVIEWER_COLUMNS},
            "notes": "",
        })
    unknown = sorted(set(pre_review_notes) - set(by_pair))
    if unknown:
        raise ValueError(f"pre-review notes name pairs that are not in the samples: {unknown[:5]}")
    return rows


def write_review_sheet(path: Path, rows: Sequence[dict]) -> None:
    """Write the review sheet. Refuses to replace a sheet a reviewer has started to fill."""
    path = Path(path)
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            filled = [row.get("pair_id") for row in csv.DictReader(handle)
                      if any((value or "").strip() for key, value in row.items()
                             if key and (key.startswith(("r1_", "r2_")) or key == "notes"))]
        if filled:
            raise FileExistsError(f"{path}: {len(filled)} row(s) already hold reviewer input; write to another path")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["pair_id"])
        writer.writeheader()
        writer.writerows(rows)

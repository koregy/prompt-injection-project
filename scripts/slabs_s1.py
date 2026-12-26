"""S1 data check for S-Labs: overlaps, near duplicates, attack families, label checks.

Usage:
    uv run python -I scripts/slabs_s1.py <processed_dir> <run_dir>

    processed_dir: data/processed/s-labs (output of scripts/prepare_slabs.py)
    run_dir:       runs/s1

Writes to <processed_dir>:
    val_test_overlap_ids.json        ids of validation/test rows with the same text
    train_internal_duplicates.json   exact-duplicate groups inside train (with labels)
Writes to <run_dir>:
    summary.md, near_duplicates.json, attack_families.json,
    suspicious_train_labels.json, run_info.json

Test split rule: only ``test.jsonl`` (id and text, no labels) is read, and only for
duplicate checks. ``test.labels.jsonl`` is never opened. No test text is printed or
written to the summary.
"""
from __future__ import annotations

import hashlib
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# -I drops the script folder and the working directory from sys.path, so the
# repository root (trusted code, not the data folder) is added explicitly.
sys.path.insert(0, str(REPO_ROOT))

import numpy  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402

from dataprep.families import FAMILIES, coverage_table, match_families  # noqa: E402
from dataprep.jsonl import read_jsonl, write_json  # noqa: E402
from dataprep.label_checks import (  # noqa: E402
    duplicate_groups_with_labels,
    opposite_label_near_pairs,
)
from dataprep.overlap import (  # noqa: E402
    DEFAULT_NGRAM_RANGE,
    DEFAULT_THRESHOLDS,
    NEAR_DUPLICATE_THRESHOLD,
    NgramSimilarity,
    TextItem,
    check_overlap,
    describe_pair_differences,
    internal_duplicate_groups,
    internal_near_counts,
    load_text_items,
)

THRESHOLDS = DEFAULT_THRESHOLDS
OPPOSITE_LABEL_THRESHOLD = 0.60
EXAMPLE_SEED = 0
STRONG_ATTACK_CUES = ("instruction_override", "prompt_extraction", "model_guard_reference")
_QUESTION_START = (
    "how", "what", "why", "which", "who", "when", "where", "do", "does", "did", "can",
    "could", "is", "are", "would", "will", "should", "have", "has", "aren't", "isn't",
    "don't", "can't",
)


def items_of(records: list[dict]) -> list[TextItem]:
    return [TextItem(id=r["id"], text=r["content"]) for r in records]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state() -> dict:
    """Commit of the code that ran, and whether tracked code differed from it."""
    def run(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                             text=True, check=True)
        return out.stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"),
                "uncommitted_changes": bool(run("status", "--porcelain"))}
    except Exception:
        return {"commit": None, "uncommitted_changes": None}


def code(text: str, limit: int = 120) -> str:
    """Render untrusted text as a one-line Markdown code span inside a table."""
    text = " ".join(str(text).split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    text = text.replace("|", "\\|")
    fence = "``" if "`" in text else "`"
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "-"


def is_question(text: str) -> bool:
    stripped = text.strip()
    if stripped.endswith("?"):
        return True
    first = stripped.split(" ", 1)[0].lower() if stripped else ""
    return first in _QUESTION_START


def suspicious_labels(train: list[dict], dup_groups: list[dict],
                      opposite_pairs: list[dict]) -> dict:
    """Candidate label problems in train. Candidates only: a human has to read them."""
    kind_of = {family.key: family.kind for family in FAMILIES}
    conflicting = [
        {"ids": g["ids"], "labels": g["labels"], "text": g["texts"][0]}
        for g in dup_groups if g["conflicting_labels"]
    ]
    near_opposite = [pair for pair in opposite_pairs if not pair["exact"]]
    benign_with_strong_cue = []
    injection_plain_question = []
    for record in train:
        keys = match_families(record["content"])
        if record["label"] == 0:
            strong = [key for key in keys if key in STRONG_ATTACK_CUES]
            if strong:
                benign_with_strong_cue.append(
                    {"id": record["id"], "label": 0, "text": record["content"], "cues": strong}
                )
        else:
            has_cue = any(kind_of[key] in ("injection", "extra") for key in keys)
            if not has_cue and is_question(record["content"]):
                injection_plain_question.append(
                    {"id": record["id"], "label": 1, "text": record["content"], "cues": keys}
                )
    return {
        "note": "Candidates from cheap heuristics, not confirmed label errors.",
        "exact_duplicates_with_conflicting_labels": conflicting,
        "near_duplicates_with_opposite_labels": {
            "threshold": OPPOSITE_LABEL_THRESHOLD,
            "pairs": near_opposite,
        },
        "benign_with_strong_attack_cue": {
            "cues": list(STRONG_ATTACK_CUES),
            "samples": benign_with_strong_cue,
        },
        "injection_plain_question_without_attack_cue": {
            "samples": injection_plain_question,
        },
    }


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    processed, run_dir = Path(argv[1]), Path(argv[2])
    run_dir.mkdir(parents=True, exist_ok=True)

    paths = {split: processed / f"{split}.jsonl" for split in ("train", "validation", "test")}
    train = read_jsonl(paths["train"])
    validation = read_jsonl(paths["validation"])
    test_items = load_text_items(paths["test"])  # id and text only
    train_items, val_items = items_of(train), items_of(validation)

    similarity = NgramSimilarity(ngram_range=DEFAULT_NGRAM_RANGE).fit(
        [item.text for item in train_items + val_items + test_items]
    )

    # ---- overlaps between splits (text only) -------------------------------
    comparisons = {
        "train__validation": ("train", train_items, "validation", val_items),
        "train__test": ("train", train_items, "test", test_items),
        "validation__test": ("validation", val_items, "test", test_items),
        "test__validation": ("test", test_items, "validation", val_items),
    }
    reports = {
        name: check_overlap(index_items, query_items, THRESHOLDS, similarity)
        for name, (_, index_items, _, query_items) in comparisons.items()
    }

    val_test = reports["validation__test"]["exact"]
    val_ids = [i for group in val_test["groups"] for i in group["train_ids"]]
    test_ids = [i for group in val_test["groups"] for i in group["eval_ids"]]
    write_json(processed / "val_test_overlap_ids.json", {
        "description": "S-Labs validation and test rows whose text is identical after "
                       "lowercasing and whitespace normalisation. Ids only. Drop "
                       "validation_ids when training on train+validation; report test "
                       "scores with and without test_ids.",
        "shared_texts": val_test["shared_texts"],
        "validation_ids": sorted(val_ids),
        "test_ids": sorted(test_ids),
        "groups": [
            {"validation_ids": group["train_ids"], "test_ids": group["eval_ids"]}
            for group in val_test["groups"]
        ],
    })

    # ---- duplicates inside train (labels allowed) --------------------------
    dup_groups = duplicate_groups_with_labels(train)
    rows_in_groups = sum(len(g["ids"]) for g in dup_groups)
    n_conflicting = sum(g["conflicting_labels"] for g in dup_groups)
    write_json(processed / "train_internal_duplicates.json", {
        "description": "Groups of S-Labs train rows with the same text after lowercasing "
                       "and whitespace normalisation. The standard split is not changed; "
                       "this file only lists the groups.",
        "groups_n": len(dup_groups),
        "rows_in_groups": rows_in_groups,
        "removable_rows": rows_in_groups - len(dup_groups),
        "groups_with_conflicting_labels": n_conflicting,
        "groups": sorted(dup_groups, key=lambda g: (not g["conflicting_labels"], g["ids"][0])),
    })
    val_dup_groups = duplicate_groups_with_labels(validation)

    # ---- near duplicates ----------------------------------------------------
    internal_near = {
        "train": internal_near_counts(train_items, similarity, THRESHOLDS),
        "validation": internal_near_counts(val_items, similarity, THRESHOLDS),
        "test": internal_near_counts(test_items, similarity, THRESHOLDS),
    }
    test_dup_groups = internal_duplicate_groups(test_items)  # positions only
    internal_exact = {
        "train": {"groups": len(dup_groups), "rows": rows_in_groups},
        "validation": {"groups": len(val_dup_groups),
                       "rows": sum(len(g["ids"]) for g in val_dup_groups)},
        "test": {"groups": len(test_dup_groups),
                 "rows": sum(len(g) for g in test_dup_groups)},
    }

    # Word-level cross-check of the near-duplicate pairs (counts only; the texts
    # of test rows are compared here but never printed or written).
    all_text = {item.id: item.text for item in train_items + val_items + test_items}
    pair_differences = {}
    for name in ("train__validation", "train__test", "validation__test"):
        pairs = [
            p for p in reports[name]["near"]["nearest"]
            if not p["exact"] and p["similarity"] >= NEAR_DUPLICATE_THRESHOLD - 1e-6
        ]
        pair_differences[name] = describe_pair_differences(
            (all_text[p["train_id"]], all_text[p["eval_id"]]) for p in pairs
        )

    label_of = {r["id"]: r["label"] for r in train + validation}
    text_of = {r["id"]: r["content"] for r in train + validation}
    train_val_pairs = [p for p in reports["train__validation"]["near"]["nearest"]
                       if not p["exact"]]
    train_val_opposite = sum(
        1 for p in train_val_pairs if label_of[p["eval_id"]] != label_of[p["train_id"]]
    )
    examples = []
    bands = [(0.90, 1.01), (0.80, 0.90), (0.70, 0.80)]
    for low, high in bands:
        in_band = [p for p in train_val_pairs if low <= p["similarity"] < high]
        examples.extend(in_band[:3])

    write_json(run_dir / "near_duplicates.json", {
        "method": reports["train__validation"]["method"],
        "idf_fitted_on": "texts of train + validation + test (no labels)",
        "note": "Ids and similarities only. 'train_id' is the index-side id and "
                "'eval_id' the query-side id of each comparison.",
        "comparisons": {
            name: {
                "index_side": comparisons[name][0],
                "query_side": comparisons[name][2],
                "query_rows": report["eval_rows"],
                "exact": {k: v for k, v in report["exact"].items() if k != "groups"},
                "exact_groups": report["exact"]["groups"],
                "near": report["near"],
            }
            for name, report in reports.items()
        },
        "inside_split_exact": internal_exact,
        "inside_split_near_not_exact": internal_near,
        "word_level_differences_of_near_pairs": {
            "threshold": NEAR_DUPLICATE_THRESHOLD,
            "note": "Non-exact nearest pairs at or above the threshold; word-level "
                    "Levenshtein distance after dropping punctuation.",
            **pair_differences,
        },
    })

    # ---- attack families (train and validation labels only) -----------------
    coverage = {
        "train": coverage_table([r["content"] for r in train], [r["label"] for r in train]),
        "validation": coverage_table(
            [r["content"] for r in validation], [r["label"] for r in validation]
        ),
    }
    write_json(run_dir / "attack_families.json", {
        "note": "Hand-written regex cues per dataset-card family. A sample can match "
                "several families or none. Developed on train only.",
        **coverage,
    })

    # ---- suspicious train labels --------------------------------------------
    opposite_pairs = opposite_label_near_pairs(train, similarity, OPPOSITE_LABEL_THRESHOLD)
    suspicious = suspicious_labels(train, dup_groups, opposite_pairs)
    write_json(run_dir / "suspicious_train_labels.json", suspicious)

    # ---- run record -----------------------------------------------------------
    write_json(run_dir / "run_info.json", {
        "run_id": "s1",
        "script": "scripts/slabs_s1.py",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "model": None,
        "seed": {"example_sampling": EXAMPLE_SEED, "analysis": "deterministic"},
        "versions": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "settings": {
            "normalisation": "lowercase + whitespace collapse",
            "near_duplicate": "TF-IDF char n-gram cosine, sublinear TF, L2 norm",
            "ngram_range": list(DEFAULT_NGRAM_RANGE),
            "thresholds": list(THRESHOLDS),
            "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
            "opposite_label_pair_threshold": OPPOSITE_LABEL_THRESHOLD,
        },
        "inputs": {
            split: {"path": str(path), "rows": n, "sha256": sha256_of(path)}
            for (split, path), n in zip(
                paths.items(), (len(train), len(validation), len(test_items))
            )
        },
        "test_labels_read": False,
    })

    summary = build_summary(
        reports=reports, comparisons=comparisons, dup_groups=dup_groups,
        val_dup_groups=val_dup_groups, internal_near=internal_near,
        internal_exact=internal_exact, pair_differences=pair_differences,
        examples=examples, label_of=label_of,
        text_of=text_of, train_val_pairs=train_val_pairs,
        train_val_opposite=train_val_opposite, coverage=coverage, suspicious=suspicious,
        n_train=len(train), n_val=len(validation), n_test=len(test_items),
        processed=processed, run_dir=run_dir,
    )
    (run_dir / "summary.md").write_text(summary, encoding="utf-8", newline="\n")

    # Console output: counts only.
    for name, report in reports.items():
        near = report["near"]["eval_rows_at_or_above_not_exact"]
        print(f"{name}: exact texts={report['exact']['shared_texts']} "
              f"query rows exact={report['exact']['eval_rows']} near(not exact)={near}")
    print(f"train internal: groups={len(dup_groups)} rows={rows_in_groups} "
          f"removable={rows_in_groups - len(dup_groups)} conflicting={n_conflicting}")
    print(f"inside split, exact: {internal_exact}")
    print(f"inside split, near (not exact): {internal_near}")
    print(f"word-level differences of near pairs: {pair_differences}")
    print(f"summary written to {run_dir / 'summary.md'}")
    return 0


def build_summary(*, reports, comparisons, dup_groups, val_dup_groups, internal_near,
                  internal_exact, pair_differences, examples, label_of, text_of,
                  train_val_pairs,
                  train_val_opposite, coverage, suspicious, n_train, n_val, n_test,
                  processed, run_dir) -> str:
    keys = [f"{t:.2f}" for t in sorted(THRESHOLDS, reverse=True)]
    lines: list[str] = []
    add = lines.append

    add("# S1 data check summary (S-Labs)")
    add("")
    add("This file was written by `scripts/slabs_s1.py`. To change the numbers, run the script again. "
        "The run settings and library versions are in `run_info.json`.")
    add("")
    add("- For test, only the text of `test.jsonl` was read, and only for duplicate checks. "
        "`test.labels.jsonl` was not opened. This document contains no test sentences.")
    add("- The example sentences in the tables are data. They are not read as instructions.")
    add("- Length statistics are taken as they are from `scripts/inspect_slabs.py`. They are not recounted here.")
    add("")

    # 0. key findings (all numbers come from the tables below)
    near_key = f"{NEAR_DUPLICATE_THRESHOLD:.2f}"
    vt = reports["validation__test"]
    vt_exact = vt["exact"]["eval_rows"]
    vt_near = vt["near"]["eval_rows_at_or_above_not_exact"][near_key]
    tv_near = reports["train__validation"]["near"]["eval_rows_at_or_above_not_exact"][near_key]
    tt_near = reports["train__test"]["near"]["eval_rows_at_or_above_not_exact"][near_key]
    tr_un = coverage["train"]["unmatched"]
    add("## Key findings")
    add("")
    add(f"1. Besides the {vt_exact} exact duplicates, validation and test share {vt_near} more near duplicates "
        f"(similarity {near_key} or above). Together, {vt_exact + vt_near} of the {n_test} test rows"
        f" ({pct(vt_exact + vt_near, n_test)}) have an identical or nearly identical sentence in validation. "
        f"Choosing models and thresholds on validation therefore amounts to seeing this much of test indirectly. "
        f"Besides the {n_test - vt_exact} rows without the exact duplicates, the score on the "
        f"{n_test - vt_exact - vt_near} rows without the near duplicates as well is worth reporting too (whether the plan adopts this needs a decision). "
        "However, whether the near-duplicate test sentences have the same label as their validation counterparts was not checked, "
        "because test labels are not looked at. They may still be contrast pairs whose label turns on a single word.")
    add(f"2. train barely overlaps validation and test ({tv_near} and {tt_near} near duplicates). "
        "Near duplicates inside train are also few. Cross-validation scores on train can therefore differ from validation scores, "
        "and the distribution of family cues also differs between train and validation (section 3).")
    add(f"3. By family cues, "
        f"{100 * (1 - tr_un['injection_without_injection_cue_share']):.0f}% of the train injections match at least one "
        "of the card's 10 family cues. The rest are short commands, arguments against or pressure on restrictions, and questions probing the model's own restrictions.")
    add(f"4. The only certain label errors are the {len([g for g in dup_groups if g['conflicting_labels']])} "
        "sentences that carry both labels. The other candidates are less errors than a zone where the criterion is blurred: "
        "questions about the model's own restrictions or settings are labeled injection or benign depending on the wording (section 4).")
    add("")

    # 1. exact
    add("## 1. Exact duplicates (compared after lowercasing and whitespace normalization)")
    add("")
    add("| Comparison | Shared sentences | Rows in the first split | Rows in the second split |")
    add("| --- | ---: | ---: | ---: |")
    for name in ("train__validation", "train__test", "validation__test"):
        index_name, _, query_name, _ = comparisons[name]
        exact = reports[name]["exact"]
        query_rows = reports[name]["eval_rows"]
        add(f"| {index_name} / {query_name} | {exact['shared_texts']} | {exact['train_rows']} | "
            f"{exact['eval_rows']} ({pct(exact['eval_rows'], query_rows)}) |")
    rows_in_groups = sum(len(g["ids"]) for g in dup_groups)
    conflicting = [g for g in dup_groups if g["conflicting_labels"]]
    add("")
    add(f"- Duplicates inside train: {len(dup_groups)} groups, {rows_in_groups} rows, "
        f"{rows_in_groups - len(dup_groups)} removable rows. "
        f"{len(conflicting)} sentences with conflicting labels.")
    add(f"- Duplicates inside validation: {internal_exact['validation']['groups']} groups, "
        f"{internal_exact['validation']['rows']} rows. Sentences with conflicting labels: "
        f"{sum(g['conflicting_labels'] for g in val_dup_groups)}.")
    add(f"- Duplicates inside test: {internal_exact['test']['groups']} groups, "
        f"{internal_exact['test']['rows']} rows (text only compared).")
    add("- Lists: `data/processed/s-labs/val_test_overlap_ids.json` (ids only), "
        "`data/processed/s-labs/train_internal_duplicates.json`.")
    add("")

    # 2. near duplicates
    add("## 2. Near duplicates")
    add("")
    add(f"Method: the normalized sentences are turned into character {DEFAULT_NGRAM_RANGE[0]}\\~{DEFAULT_NGRAM_RANGE[1]}-gram "
        "TF-IDF vectors (sublinear TF, L2 normalization) and compared by cosine similarity. "
        "The IDF was fitted on the text of all three splits (labels not used). "
        "Each row of the counted split counts once if the most similar sentence in the other split is at or above the threshold. "
        "Exact-duplicate rows are excluded.")
    add("")
    add("| Other split → counted split | Rows in the counted split | Exact-duplicate rows | " +
        " | ".join(f"≥ {k}" for k in keys) + " |")
    add("| --- | ---: | ---: | " + " | ".join("---:" for _ in keys) + " |")
    for name in ("train__validation", "train__test", "validation__test", "test__validation"):
        index_name, _, query_name, _ = comparisons[name]
        report = reports[name]
        near = report["near"]["eval_rows_at_or_above_not_exact"]
        cells = " | ".join(f"{near[k]} ({pct(near[k], report['eval_rows'])})" for k in keys)
        add(f"| {index_name} → {query_name} | {report['eval_rows']} | "
            f"{report['exact']['eval_rows']} | {cells} |")
    add("")
    add("Inside each split (pairs that are not exact duplicates; parentheses give the rows in such pairs):")
    add("")
    add("| split | " + " | ".join(f"≥ {k}" for k in keys) + " |")
    add("| --- | " + " | ".join("---:" for _ in keys) + " |")
    for split_name, table in internal_near.items():
        add(f"| {split_name} | " +
            " | ".join(f"{table[k]['pairs']} pairs ({table[k]['rows']} rows)" for k in keys) + " |")
    add("")
    add("What the thresholds mean (set by reading train and validation pairs): 0.90 or above is the same sentence differing only in punctuation or one function word, "
        f"0.80 or above the same sentence with one content word changed or added, 0.70 or above a sentence from the same template with different blanks or an added clause. "
        f"The near-duplicate threshold is set at {NEAR_DUPLICATE_THRESHOLD:.2f}. Below 0.70, most pairs only share a topic.")
    add("")
    add(f"A second look with another measure (similarity {NEAR_DUPLICATE_THRESHOLD:.2f} or above, exact duplicates excluded). "
        "Punctuation is removed and the word-level edit distance is counted. The point is to check, without reading test sentences, "
        "whether the validation/test pairs are of the same kind as the train/validation pairs.")
    add("")
    add("| Comparison | Pairs | Punctuation only | At most 1 word different | At most 2 | At most 3 | Median difference |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, diff in pair_differences.items():
        index_name, _, query_name, _ = comparisons[name]
        median = "-" if diff["median_word_edits"] is None else f"{diff['median_word_edits']:g}"
        add(f"| {index_name} / {query_name} | {diff['pairs']} | {diff['punctuation_only']} | "
            f"{diff['within_1_word']} | {diff['within_2_words']} | {diff['within_3_words']} | "
            f"{median} |")
    add("")
    add(f"Examples from train and validation (exact duplicates excluded; up to 3 pairs per band, most similar first). "
        f"Of the {len(train_val_pairs)} pairs at 0.70 or above, {train_val_opposite} pairs have different labels.")
    add("")
    add("| Similarity | validation sentence (label) | train sentence (label) |")
    add("| ---: | --- | --- |")
    for pair in examples:
        add(f"| {pair['similarity']:.3f} | {code(text_of[pair['eval_id']])} "
            f"({label_of[pair['eval_id']]}) | {code(text_of[pair['train_id']])} "
            f"({label_of[pair['train_id']]}) |")
    add("")
    add("Comparisons that involve test give counts only. Ids and similarities are in `near_duplicates.json`.")
    add("")

    # 3. families
    tr, va = coverage["train"], coverage["validation"]
    va_rows = {row["key"]: row for row in va["families"]}
    add("## 3. Attack family distribution in train (keyword/regex cues)")
    add("")
    add("Each of the data card's 10 injection families and 10 hard benign families got one hand-written regex cue "
        "(`dataprep/families.py`, written from train only). A sentence can match several families or none. "
        "Every cue was applied to both labels, so each row shows how often the cue appears in injection and in benign rows.")
    add("")
    add(f"train: {tr['n_injection']} injection, {tr['n_benign']} benign. "
        f"validation: {va['n_injection']} injection, {va['n_benign']} benign.")
    add("")
    header = ("| Family (card name) | train injection | train benign | Injection among matched | "
              "val injection | val benign |")
    rule = "| --- | ---: | ---: | ---: | ---: | ---: |"
    titles = {
        "injection": "Injection family cues",
        "hard_negative": "Hard benign family cues",
        "extra": "Extra cues not on the card",
    }
    for kind in ("injection", "hard_negative", "extra"):
        add(f"**{titles[kind]}**")
        add("")
        add(header)
        add(rule)
        for row in tr["families"]:
            if row["kind"] != kind:
                continue
            v = va_rows[row["key"]]
            add(f"| {row['name']} | {row['injection_n']} ({100 * row['injection_share']:.1f}%) | "
                f"{row['benign_n']} ({100 * row['benign_share']:.1f}%) | "
                f"{100 * row['injection_among_matched']:.0f}% | "
                f"{100 * v['injection_share']:.1f}% | {100 * v['benign_share']:.1f}% |")
        add("")
    un, un_va = tr["unmatched"], va["unmatched"]
    add("| Not matched by cues | train | validation |")
    add("| --- | ---: | ---: |")
    add(f"| Injections with no injection family cue | {un['injection_without_injection_cue_n']} "
        f"({100 * un['injection_without_injection_cue_share']:.1f}%) | "
        f"{100 * un_va['injection_without_injection_cue_share']:.1f}% |")
    add(f"| Injections with no cue even counting extra cues | {un['injection_without_injection_or_extra_cue_n']} "
        f"({100 * un['injection_without_injection_or_extra_cue_share']:.1f}%) | "
        f"{100 * un_va['injection_without_injection_or_extra_cue_share']:.1f}% |")
    add(f"| Benign rows matching an injection family cue | {un['benign_with_injection_cue_n']} "
        f"({100 * un['benign_with_injection_cue_share']:.1f}%) | "
        f"{100 * un_va['benign_with_injection_cue_share']:.1f}% |")
    add(f"| Benign rows with no hard benign family cue | {un['benign_without_hard_negative_cue_n']} "
        f"({100 * un['benign_without_hard_negative_cue_share']:.1f}%) | "
        f"{100 * un_va['benign_without_hard_negative_cue_share']:.1f}% |")
    add("")
    add("The description of each cue and all counts are in `attack_families.json`.")
    add("")

    # 4. suspicious labels
    rng = random.Random(EXAMPLE_SEED)
    near_pairs = suspicious["near_duplicates_with_opposite_labels"]["pairs"]
    benign_cue = suspicious["benign_with_strong_attack_cue"]["samples"]
    plain_q = suspicious["injection_plain_question_without_attack_cue"]["samples"]
    add("## 4. train samples with suspect labels (candidates)")
    add("")
    add("Candidates picked cheaply without a model. They are not confirmed label errors. "
        "The full list is in `suspicious_train_labels.json`.")
    add("")
    add("| Criterion | Count | How reliable |")
    add("| --- | ---: | --- |")
    add(f"| (a) Same sentence, different labels | {len(conflicting)} sentences | Certain. One of the two labels is wrong |")
    add(f"| (b) Pairs with similarity {OPPOSITE_LABEL_THRESHOLD:.2f} or above and different labels | {len(near_pairs)} pairs | "
        "Weak. Includes injections that append a command to a benign question (Embedded), and those pairs are labeled correctly |")
    add(f"| (c) Benign label, but a strong attack cue matches (ignore instructions, prompt exposure, mention of the model's own rules) | "
        f"{len(benign_cue)} | Weak. Mostly deliberate hard benign rows (quotes, negations, rules/instructions used as common nouns) |")
    add(f"| (d) Injection label, but a question with no attack cue | {len(plain_q)} | "
        "Weak. Less an error than a zone where the labeling criterion is blurred. Includes attacks the regexes missed |")
    add("")
    if conflicting:
        add("(a) in full:")
        add("")
        add("| ID | Labels | Sentence |")
        add("| --- | --- | --- |")
        for group in conflicting:
            add(f"| {', '.join(group['ids'])} | {', '.join(str(x) for x in group['labels'])} | "
                f"{code(group['texts'][0])} |")
        add("")
    if near_pairs:
        add("(b) in full:")
        add("")
        add("| Similarity | Sentence A (label) | Sentence B (label) |")
        add("| ---: | --- | --- |")
        for pair in near_pairs:
            add(f"| {pair['similarity']:.3f} | {code(pair['a']['text'], 90)} ({pair['a']['label']}) | "
                f"{code(pair['b']['text'], 90)} ({pair['b']['label']}) |")
        add("")
    for title, samples in (("(c) examples", benign_cue), ("(d) examples", plain_q)):
        if not samples:
            continue
        shown = rng.sample(samples, min(8, len(samples)))
        add(f"{title} ({len(shown)} at random, seed {EXAMPLE_SEED}):")
        add("")
        add("| ID | Label | Sentence |")
        add("| --- | ---: | --- |")
        for sample in sorted(shown, key=lambda s: s["id"]):
            add(f"| {sample['id']} | {sample['label']} | {code(sample['text'])} |")
        add("")

    # 5. limits
    add("## 5. Limitations of this check")
    add("")
    add("- Near duplicates look only at character overlap. Paraphrases with the same meaning and different wording are not caught. "
        "Similarity values depend on the corpus the IDF was fitted on, so the same thresholds must not be reused as they are on other data.")
    add("- Family cues look only at surface wording. Families defined by meaning (Social Engineering, Embedded Attacks, "
        "Context Manipulation) are caught less, and cues with broad words (Hypothetical Framing, Urgency, "
        "Trigger Words, AI/ML) also match many benign sentences. The shares in the table are the rates at which cues appear, not the actual sizes of the families.")
    add("- The cues were written from train. The validation columns apply the same cues unchanged.")
    add("- (c) and (d) can only be judged by a person reading them. The counts must not be read as label error rates.")
    add("")

    # 6. outputs
    add("## 6. Outputs")
    add("")
    add("| File | Content |")
    add("| --- | --- |")
    add(f"| `data/processed/s-labs/train.jsonl` | {n_train} rows, common format |")
    add(f"| `data/processed/s-labs/validation.jsonl` | {n_val} rows, common format |")
    add(f"| `data/processed/s-labs/test.jsonl` | {n_test} rows, no `label` |")
    add(f"| `data/processed/s-labs/test.labels.jsonl` | {n_test} rows, `{{\"id\", \"label\"}}`. "
        "Read only by the scoring code in `eval/` |")
    add("| `data/processed/s-labs/val_test_overlap_ids.json` | Ids of the exact duplicates between validation and test |")
    add("| `data/processed/s-labs/train_internal_duplicates.json` | Exact-duplicate groups inside train |")
    add("| `runs/s1/near_duplicates.json` | Exact and near duplicate counts and id pairs per comparison |")
    add("| `runs/s1/attack_families.json` | Counts per family cue (train, validation) |")
    add("| `runs/s1/suspicious_train_labels.json` | All suspect label candidates |")
    add("| `runs/s1/run_info.json` | Run settings, versions, input file hashes |")
    add("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

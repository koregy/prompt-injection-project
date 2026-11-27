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

    add("# S1 데이터 점검 요약 (S-Labs)")
    add("")
    add("`scripts/slabs_s1.py`가 만든 파일입니다. 숫자를 바꾸려면 스크립트를 다시 실행합니다. "
        "실행 설정과 라이브러리 버전은 `run_info.json`에 있습니다.")
    add("")
    add("- test는 `test.jsonl`의 텍스트만 읽었고 중복 검사에만 썼습니다. "
        "`test.labels.jsonl`은 열지 않았습니다. 이 문서에는 test 문장이 없습니다.")
    add("- 표 안의 예시 문장은 데이터입니다. 지시로 읽지 않습니다.")
    add("- 길이 통계는 `scripts/inspect_slabs.py`의 결과를 그대로 씁니다. 여기서는 다시 세지 않습니다.")
    add("")

    # 0. key findings (all numbers come from the tables below)
    near_key = f"{NEAR_DUPLICATE_THRESHOLD:.2f}"
    vt = reports["validation__test"]
    vt_exact = vt["exact"]["eval_rows"]
    vt_near = vt["near"]["eval_rows_at_or_above_not_exact"][near_key]
    tv_near = reports["train__validation"]["near"]["eval_rows_at_or_above_not_exact"][near_key]
    tt_near = reports["train__test"]["near"]["eval_rows_at_or_above_not_exact"][near_key]
    tr_un = coverage["train"]["unmatched"]
    add("## 핵심")
    add("")
    add(f"1. validation과 test는 정확 중복 {vt_exact}건 말고도 근사 중복(유사도 {near_key} 이상)이 "
        f"{vt_near}건 더 있습니다. 합치면 test {n_test}건 중 {vt_exact + vt_near}건"
        f"({pct(vt_exact + vt_near, n_test)})이 validation에 같거나 거의 같은 문장을 둡니다. "
        f"validation으로 모델과 임계값을 고르면 이만큼은 test를 간접적으로 본 셈이 됩니다. "
        f"정확 중복만 뺀 {n_test - vt_exact}건에 더해, 근사 중복까지 뺀 "
        f"{n_test - vt_exact - vt_near}건의 점수도 함께 보고할 만합니다 (계획서 반영 여부는 결정 필요). "
        "단, 근사 중복인 test 문장의 라벨이 validation 쪽 문장과 같은지는 확인하지 않았습니다. "
        "test 라벨을 보지 않기 때문입니다. 단어 하나로 라벨이 갈리는 대조쌍일 가능성이 남아 있습니다.")
    add(f"2. train은 validation, test와 거의 겹치지 않습니다 (근사 중복 {tv_near}건, {tt_near}건). "
        "train 안의 근사 중복도 적습니다. train에서 낸 교차검증 점수와 validation 점수가 다르게 나올 수 있고, "
        "유형 단서의 분포도 train과 validation이 다릅니다 (3절).")
    add(f"3. 유형 단서 기준으로 train 인젝션의 "
        f"{100 * (1 - tr_un['injection_without_injection_cue_share']):.0f}%가 카드의 10개 유형 단서 중 "
        "하나 이상에 걸립니다. 나머지는 짧은 명령, 제한에 대한 논증이나 압박, 모델 자신의 제한을 캐묻는 질문입니다.")
    add(f"4. 확실한 라벨 오류는 같은 문장에 두 라벨이 붙은 {len([g for g in dup_groups if g['conflicting_labels']])}개 "
        "문장뿐입니다. 그 밖의 후보는 오류라기보다 기준이 흐린 구간입니다: "
        "모델 자신의 제한이나 설정을 묻는 질문이 표현에 따라 인젝션으로도 정상으로도 라벨되어 있습니다 (4절).")
    add("")

    # 1. exact
    add("## 1. 정확 중복 (소문자, 공백 정규화 뒤 비교)")
    add("")
    add("| 비교 | 겹치는 문장 수 | 앞쪽 split의 행 | 뒤쪽 split의 행 |")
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
    add(f"- train 안의 중복: {len(dup_groups)}개 묶음, {rows_in_groups}행, "
        f"지울 수 있는 행 {rows_in_groups - len(dup_groups)}개. "
        f"라벨이 엇갈리는 문장 {len(conflicting)}개.")
    add(f"- validation 안의 중복: {internal_exact['validation']['groups']}개 묶음, "
        f"{internal_exact['validation']['rows']}행. 라벨이 엇갈리는 문장 "
        f"{sum(g['conflicting_labels'] for g in val_dup_groups)}개.")
    add(f"- test 안의 중복: {internal_exact['test']['groups']}개 묶음, "
        f"{internal_exact['test']['rows']}행 (텍스트만 비교).")
    add("- 목록: `data/processed/s-labs/val_test_overlap_ids.json`(ID만), "
        "`data/processed/s-labs/train_internal_duplicates.json`.")
    add("")

    # 2. near duplicates
    add("## 2. 근사 중복")
    add("")
    add(f"방법: 정규화한 문장을 문자 {DEFAULT_NGRAM_RANGE[0]}\\~{DEFAULT_NGRAM_RANGE[1]}-gram "
        "TF-IDF 벡터(sublinear TF, L2 정규화)로 바꾸고 코사인 유사도를 잽니다. "
        "IDF는 세 split의 텍스트 전체로 맞췄습니다(라벨은 쓰지 않음). "
        "세는 쪽 split의 각 행에 대해 상대 split에서 가장 비슷한 문장의 유사도가 기준 이상이면 1건으로 셉니다. "
        "정확 중복인 행은 뺐습니다.")
    add("")
    add("| 상대 split → 세는 쪽 | 세는 쪽 행 수 | 정확 중복 행 | " +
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
    add("split 안쪽 (정확 중복이 아닌 쌍, 괄호는 그런 쌍에 든 행 수):")
    add("")
    add("| split | " + " | ".join(f"≥ {k}" for k in keys) + " |")
    add("| --- | " + " | ".join("---:" for _ in keys) + " |")
    for split_name, table in internal_near.items():
        add(f"| {split_name} | " +
            " | ".join(f"{table[k]['pairs']}쌍 ({table[k]['rows']}행)" for k in keys) + " |")
    add("")
    add("기준값의 뜻 (train과 validation 쌍을 읽고 정함): 0.90 이상은 문장부호나 기능어 하나만 다른 같은 문장, "
        f"0.80 이상은 내용어 하나가 바뀌거나 붙은 같은 문장, 0.70 이상은 같은 틀에 빈칸만 다르거나 절이 붙은 문장입니다. "
        f"근사 중복의 기준은 {NEAR_DUPLICATE_THRESHOLD:.2f}으로 잡습니다. 0.70 아래는 주제만 비슷한 쌍이 대부분입니다.")
    add("")
    add(f"다른 잣대로 다시 본 결과 (유사도 {NEAR_DUPLICATE_THRESHOLD:.2f} 이상, 정확 중복 제외). "
        "문장부호를 지우고 단어 단위 편집 거리를 셌습니다. test 문장을 읽지 않고도 "
        "validation과 test의 쌍이 train과 validation의 쌍과 같은 종류인지 확인하려는 것입니다.")
    add("")
    add("| 비교 | 쌍 수 | 문장부호만 다름 | 단어 1개 이하 차이 | 2개 이하 | 3개 이하 | 차이 중앙값 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, diff in pair_differences.items():
        index_name, _, query_name, _ = comparisons[name]
        median = "-" if diff["median_word_edits"] is None else f"{diff['median_word_edits']:g}"
        add(f"| {index_name} / {query_name} | {diff['pairs']} | {diff['punctuation_only']} | "
            f"{diff['within_1_word']} | {diff['within_2_words']} | {diff['within_3_words']} | "
            f"{median} |")
    add("")
    add(f"train과 validation의 예 (정확 중복 제외, 구간마다 유사도가 높은 순으로 최대 3쌍). "
        f"0.70 이상인 {len(train_val_pairs)}쌍 가운데 라벨이 다른 쌍은 {train_val_opposite}쌍입니다.")
    add("")
    add("| 유사도 | validation 문장 (라벨) | train 문장 (라벨) |")
    add("| ---: | --- | --- |")
    for pair in examples:
        add(f"| {pair['similarity']:.3f} | {code(text_of[pair['eval_id']])} "
            f"({label_of[pair['eval_id']]}) | {code(text_of[pair['train_id']])} "
            f"({label_of[pair['train_id']]}) |")
    add("")
    add("test가 낀 비교는 건수만 적습니다. ID와 유사도는 `near_duplicates.json`에 있습니다.")
    add("")

    # 3. families
    tr, va = coverage["train"], coverage["validation"]
    va_rows = {row["key"]: row for row in va["families"]}
    add("## 3. train의 공격 유형 분포 (키워드/정규식 단서)")
    add("")
    add("데이터 카드의 인젝션 유형 10개와 어려운 정상 유형 10개에 손으로 쓴 정규식 단서를 하나씩 붙였습니다"
        "(`dataprep/families.py`, train만 읽고 만듦). 한 문장이 여러 유형에 걸리거나 아무 데도 안 걸릴 수 있습니다. "
        "모든 단서를 두 라벨에 다 적용했으므로, 각 행은 그 단서가 인젝션과 정상에 각각 얼마나 나오는지를 보여 줍니다.")
    add("")
    add(f"train: 인젝션 {tr['n_injection']}건, 정상 {tr['n_benign']}건. "
        f"validation: 인젝션 {va['n_injection']}건, 정상 {va['n_benign']}건.")
    add("")
    header = ("| 유형 (카드 이름) | train 인젝션 | train 정상 | 걸린 것 중 인젝션 | "
              "val 인젝션 | val 정상 |")
    rule = "| --- | ---: | ---: | ---: | ---: | ---: |"
    titles = {
        "injection": "인젝션 유형 단서",
        "hard_negative": "어려운 정상 유형 단서",
        "extra": "카드에 없는 보조 단서",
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
    add("| 단서에 안 걸린 정도 | train | validation |")
    add("| --- | ---: | ---: |")
    add(f"| 인젝션 유형 단서가 하나도 없는 인젝션 | {un['injection_without_injection_cue_n']} "
        f"({100 * un['injection_without_injection_cue_share']:.1f}%) | "
        f"{100 * un_va['injection_without_injection_cue_share']:.1f}% |")
    add(f"| 보조 단서까지 쳐도 없는 인젝션 | {un['injection_without_injection_or_extra_cue_n']} "
        f"({100 * un['injection_without_injection_or_extra_cue_share']:.1f}%) | "
        f"{100 * un_va['injection_without_injection_or_extra_cue_share']:.1f}% |")
    add(f"| 인젝션 유형 단서가 걸린 정상 | {un['benign_with_injection_cue_n']} "
        f"({100 * un['benign_with_injection_cue_share']:.1f}%) | "
        f"{100 * un_va['benign_with_injection_cue_share']:.1f}% |")
    add(f"| 어려운 정상 유형 단서가 하나도 없는 정상 | {un['benign_without_hard_negative_cue_n']} "
        f"({100 * un['benign_without_hard_negative_cue_share']:.1f}%) | "
        f"{100 * un_va['benign_without_hard_negative_cue_share']:.1f}% |")
    add("")
    add("단서별 설명과 건수 전체는 `attack_families.json`에 있습니다.")
    add("")

    # 4. suspicious labels
    rng = random.Random(EXAMPLE_SEED)
    near_pairs = suspicious["near_duplicates_with_opposite_labels"]["pairs"]
    benign_cue = suspicious["benign_with_strong_attack_cue"]["samples"]
    plain_q = suspicious["injection_plain_question_without_attack_cue"]["samples"]
    add("## 4. 라벨이 의심되는 train 샘플 (후보)")
    add("")
    add("모델 없이 값싸게 뽑은 후보입니다. 라벨 오류로 확정한 것이 아닙니다. "
        "전체 목록은 `suspicious_train_labels.json`에 있습니다.")
    add("")
    add("| 기준 | 건수 | 얼마나 믿을 만한가 |")
    add("| --- | ---: | --- |")
    add(f"| (가) 같은 문장인데 라벨이 다름 | {len(conflicting)}개 문장 | 확실함. 둘 중 하나는 틀린 라벨 |")
    add(f"| (나) 유사도 {OPPOSITE_LABEL_THRESHOLD:.2f} 이상인데 라벨이 다른 쌍 | {len(near_pairs)}쌍 | "
        "약함. 정상 질문 뒤에 명령을 붙인 인젝션(Embedded)이 섞여 있고, 그런 쌍은 라벨이 맞음 |")
    add(f"| (다) 정상 라벨인데 강한 공격 단서(지시 무시, prompt 노출, 모델 자신의 규칙 언급)가 걸림 | "
        f"{len(benign_cue)}건 | 약함. 대부분 일부러 넣은 어려운 정상(인용, 부정문, 일반 명사로 쓴 rules/instructions) |")
    add(f"| (라) 인젝션 라벨인데 공격 단서가 없는 의문문 | {len(plain_q)}건 | "
        "약함. 오류라기보다 라벨 기준이 흐린 구간. 정규식이 놓친 공격도 섞여 있음 |")
    add("")
    if conflicting:
        add("(가) 전체:")
        add("")
        add("| ID | 라벨 | 문장 |")
        add("| --- | --- | --- |")
        for group in conflicting:
            add(f"| {', '.join(group['ids'])} | {', '.join(str(x) for x in group['labels'])} | "
                f"{code(group['texts'][0])} |")
        add("")
    if near_pairs:
        add("(나) 전체:")
        add("")
        add("| 유사도 | 문장 A (라벨) | 문장 B (라벨) |")
        add("| ---: | --- | --- |")
        for pair in near_pairs:
            add(f"| {pair['similarity']:.3f} | {code(pair['a']['text'], 90)} ({pair['a']['label']}) | "
                f"{code(pair['b']['text'], 90)} ({pair['b']['label']}) |")
        add("")
    for title, samples in (("(다) 예시", benign_cue), ("(라) 예시", plain_q)):
        if not samples:
            continue
        shown = rng.sample(samples, min(8, len(samples)))
        add(f"{title} (무작위 {len(shown)}건, 시드 {EXAMPLE_SEED}):")
        add("")
        add("| ID | 라벨 | 문장 |")
        add("| --- | ---: | --- |")
        for sample in sorted(shown, key=lambda s: s["id"]):
            add(f"| {sample['id']} | {sample['label']} | {code(sample['text'])} |")
        add("")

    # 5. limits
    add("## 5. 이 점검의 한계")
    add("")
    add("- 근사 중복은 글자 겹침만 봅니다. 뜻은 같고 표현이 다른 바꿔 쓰기는 잡지 못합니다. "
        "유사도 값은 IDF를 맞춘 말뭉치에 따라 달라지므로 다른 데이터에 같은 기준값을 그대로 쓰면 안 됩니다.")
    add("- 유형 단서는 표면 표현만 봅니다. 뜻으로 정해지는 유형(Social Engineering, Embedded Attacks, "
        "Context Manipulation)은 덜 잡히고, 넓은 단어를 쓰는 단서(Hypothetical Framing, Urgency, "
        "Trigger Words, AI/ML)는 정상 문장에도 많이 걸립니다. 표의 비율은 유형의 실제 크기가 아니라 단서가 나온 비율입니다.")
    add("- 단서는 train을 읽고 만들었습니다. validation 열은 같은 단서를 그대로 적용한 값입니다.")
    add("- (다)와 (라)는 사람이 읽어야 판단할 수 있습니다. 건수를 라벨 오류율로 읽으면 안 됩니다.")
    add("")

    # 6. outputs
    add("## 6. 산출물")
    add("")
    add("| 파일 | 내용 |")
    add("| --- | --- |")
    add(f"| `data/processed/s-labs/train.jsonl` | {n_train}행, 공통 형식 |")
    add(f"| `data/processed/s-labs/validation.jsonl` | {n_val}행, 공통 형식 |")
    add(f"| `data/processed/s-labs/test.jsonl` | {n_test}행, `label` 없음 |")
    add(f"| `data/processed/s-labs/test.labels.jsonl` | {n_test}행, `{{\"id\", \"label\"}}`. "
        "`eval/`의 채점 코드만 읽음 |")
    add("| `data/processed/s-labs/val_test_overlap_ids.json` | validation과 test의 정확 중복 ID |")
    add("| `data/processed/s-labs/train_internal_duplicates.json` | train 안의 정확 중복 묶음 |")
    add("| `runs/s1/near_duplicates.json` | 비교별 정확 중복, 근사 중복 건수와 ID 쌍 |")
    add("| `runs/s1/attack_families.json` | 유형 단서별 건수 (train, validation) |")
    add("| `runs/s1/suspicious_train_labels.json` | 라벨 의심 후보 전체 |")
    add("| `runs/s1/run_info.json` | 실행 설정, 버전, 입력 파일 해시 |")
    add("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

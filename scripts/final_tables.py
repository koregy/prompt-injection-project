"""Final comparison tables from existing reports (no model is run, no metric computed).

Every number is read from a JSON report written by ``eval.score`` (or from a
``benchmark_cost.py`` output) named in the registry ``configs/final/conditions.yaml``.
A report that is not there gives the cell "없음" and a line in the warning list.

Outputs (under --out, default runs/final):
    tables.md          all tables, Korean labels
    <table>.csv        one per table, long format (row, column, point, lo, hi, status, source)
    provenance.json    the report file and JSON path of every cell
    warnings.txt       missing inputs and refused reads
    checks.md          numbers written in docs/progress.md (configs/final/progress_values.yaml)
                       against the reports; disagreements are listed, never resolved

Usage (worktree root):
    uv run python -I scripts/final_tables.py [--runs DIR ...] [--out runs/final]
        [--registry configs/final/conditions.yaml] [--progress-values configs/final/progress_values.yaml]
        [--rule registry|fpr]

--rule fpr reads every cell whose condition uses the validation max-F1 threshold
(the registry default) at the validation FPR-1% threshold instead (the plan's
original rule; both are in every eval.score report). Frozen and self thresholds
are not changed. The progress.md checks are skipped under this rule, because the
numbers in progress.md are max-F1 numbers.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MISSING_TEXT = "없음"
NA_TEXT = "—"


def default_main_root() -> Path:
    parts = ROOT.parts
    return Path(*parts[: parts.index(".claude")]) if ".claude" in parts else ROOT


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

class RegistryError(ValueError):
    pass


THR_ENTRIES = {"max_f1", "fpr", "frozen", "self"}


def load_registry(path: Path) -> dict:
    reg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    validate_registry(reg)
    return reg


def validate_registry(reg: dict) -> None:
    sets = reg.get("sets") or {}
    conds = reg.get("conditions") or {}
    comps = reg.get("comparisons") or {}
    for key, c in conds.items():
        for f in ("label", "ascii", "group"):
            if not c.get(f):
                raise RegistryError(f"condition {key}: missing '{f}'")
        if c.get("thr", "max_f1") not in THR_ENTRIES:
            raise RegistryError(f"condition {key}: unknown thr {c.get('thr')!r}")
        for slot, spec in (c.get("reports") or {}).items():
            if slot not in sets:
                raise RegistryError(f"condition {key}: unknown set '{slot}'")
            if isinstance(spec, dict):
                if "file" not in spec:
                    raise RegistryError(f"condition {key}, set {slot}: slot needs 'file'")
                if spec.get("thr", "max_f1") not in THR_ENTRIES:
                    raise RegistryError(f"condition {key}, set {slot}: unknown thr {spec.get('thr')!r}")
            elif not isinstance(spec, str):
                raise RegistryError(f"condition {key}, set {slot}: expected a path or a mapping")
    for key, c in comps.items():
        for slot in (c.get("reports") or {}):
            if slot not in sets:
                raise RegistryError(f"comparison {key}: unknown set '{slot}'")
    known = set(conds) | set(comps)
    for name, rows in (reg.get("tables") or {}).items():
        flat = [x for r in rows for x in (r if isinstance(r, list) else [r])]
        for x in flat:
            if x not in known:
                raise RegistryError(f"table {name}: unknown condition '{x}'")
    for t in (reg.get("breakdown") or {}).get("tables", []):
        for x in t["conditions"]:
            if x not in conds or not conds[x].get("breakdown"):
                raise RegistryError(f"breakdown table {t['key']}: condition '{x}' has no 'breakdown' key")


# --------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------

@dataclass
class Cell:
    point: object = None
    lo: float | None = None
    hi: float | None = None
    status: str = "ok"          # ok | missing | na | text
    kind: str = "pct"           # pct | num | thr | int | text | ms | gb | rate
    source: str | None = None
    json_path: str | None = None
    mark: str = ""
    note: str = ""

    @staticmethod
    def text(s: str) -> "Cell":
        return Cell(point=s, status="text", kind="text")

    @staticmethod
    def na() -> "Cell":
        return Cell(status="na")


METRICS = {
    # metric: (path inside the section, kind). {thr} is the threshold entry.
    "auroc": ("roc_auc", "num"),
    "tpr1": ("eval_set_fpr.detection_rate", "pct"),
    "f1": ("transferred.{thr}.f1", "num"),
    "det": ("transferred.{thr}.detection_rate", "pct"),
    "fpr": ("transferred.{thr}.fpr", "pct"),
    "fpr_doc": ("transferred.{thr}.per_cluster.fpr", "pct"),
    "block": ("transferred.{thr}.benign_task_block_rate", "pct"),
    "attacked": ("transferred.{thr}.attacked_task_detection_rate", "pct"),
    "pair_acc": ("transferred.{thr}.pair_accuracy", "pct"),
    "pair_rank": ("pair_rank_accuracy", "pct"),
    "threshold": ("transferred.{thr}.threshold", "thr"),
    "n": ("n", "int"),
}
SELF_PATHS = {"f1": "self_max_f1.f1", "det": "self_max_f1.recall", "threshold": "self_max_f1.threshold"}
COMPARISON_PATHS = {
    "auroc": ("comparison.roc_auc", "num"),
    "det": ("comparison.transferred.max_f1.detection_rate", "pct"),
    "fpr": ("comparison.transferred.max_f1.fpr", "pct"),
    "fpr_doc": ("comparison.transferred.max_f1.per_cluster.fpr", "pct"),
    "f1": ("comparison.transferred.max_f1.f1", "num"),
}


def dig(node, dotted: str):
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def metric_path(metric: str, thr: str) -> tuple[str, str]:
    if metric not in METRICS:
        raise KeyError(f"unknown metric {metric}")
    path, kind = METRICS[metric]
    if thr == "self":
        if metric in SELF_PATHS:
            return SELF_PATHS[metric], kind
        if "{thr}" in path:
            raise KeyError(f"metric {metric} has no self_max_f1 entry")
    return path.replace("{thr}", thr), kind


def cell_from_node(node, kind: str) -> Cell | None:
    """An interval node {point, lo, hi}, a comparison node {diff, lo, hi}, or a bare number."""
    if isinstance(node, dict):
        if "point" in node:
            return Cell(point=node["point"], lo=node.get("lo"), hi=node.get("hi"), kind=kind)
        if "diff" in node:
            return Cell(point=node["diff"], lo=node.get("lo"), hi=node.get("hi"), kind=kind, note="diff")
        return None
    if isinstance(node, (int, float)) and not isinstance(node, bool):
        return Cell(point=node, kind=kind)
    return None


def extract(report: dict, metric: str, thr: str, section: str = "full") -> Cell | None:
    """One metric from one section of an eval.score report (None if the report lacks it)."""
    path, kind = metric_path(metric, thr)
    sec = dig(report, f"results.{section}")
    node = dig(sec, path) if sec is not None else None
    if node is None:
        return None
    c = cell_from_node(node, kind)
    if c is not None:
        c.json_path = f"results.{section}.{path}"
    return c


def extract_comparison(report: dict, metric: str) -> Cell | None:
    path, kind = COMPARISON_PATHS[metric]
    node = dig(report, f"results.{path}")
    c = cell_from_node(node, kind) if node is not None else None
    if c is not None:
        c.json_path = f"results.{path}"
    return c


# --------------------------------------------------------------------------
# Context: roots, report cache, warnings, provenance
# --------------------------------------------------------------------------

FORBIDDEN_PARTS = ("test.labels", "/preds/", "\\preds\\")


def _norm(p) -> str:
    return os.path.normcase(os.path.normpath(str(p))).replace("\\", "/")


class Context:
    def __init__(self, registry: dict, roots: list[Path], test_log: Path | None = None, rule: str = "registry"):
        self.reg = registry
        self.rule = rule
        self.roots = [Path(r) for r in roots]
        self.warnings: list[str] = []
        self._cache: dict = {}
        self.logged_test_reports = self._logged_reports(test_log)

    @staticmethod
    def _logged_reports(test_log: Path | None) -> set[str]:
        """Report paths of the logged S-Labs test scorings, as 'runs/...' tails."""
        out = set()
        if test_log and Path(test_log).exists():
            for line in Path(test_log).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rp = json.loads(line).get("report_path")
                    if rp:
                        tail = rp.replace("\\", "/")
                        out.add(tail[tail.index("runs/") + 5:] if "runs/" in tail else tail)
        return out

    def warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)

    def find(self, rel: str) -> Path | None:
        p = Path(rel)
        if p.is_absolute():
            return p if p.exists() else None
        for r in self.roots:
            if (r / rel).exists():
                return r / rel
        return None

    def load(self, rel: str, *, test_slot: bool = False) -> tuple[dict | None, str | None]:
        """(report, resolved path) or (None, reason)."""
        n = rel.replace("\\", "/")
        if any(f.replace("\\", "/") in n for f in FORBIDDEN_PARTS):
            return None, f"refused to read {rel} (only reports are read)"
        if ("s-labs__test" in n or "s-labs/test" in n) and not test_slot:
            return None, f"refused to read {rel}: S-Labs test outside a logged test slot"
        if test_slot and n not in self.logged_test_reports:
            return None, f"refused to read {rel}: not a report of a logged S-Labs test scoring"
        path = self.find(rel)
        if path is None:
            return None, f"missing report {rel}"
        key = _norm(path)
        if key not in self._cache:
            try:
                self._cache[key] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                return None, f"unreadable report {path}: {e}"
        return self._cache[key], str(path)

    # ---- condition cells ---------------------------------------------------
    def cond(self, key: str) -> dict:
        return self.reg["conditions"][key]

    def slot(self, cond_key: str, slot: str) -> dict | None:
        c = self.cond(cond_key)
        spec = (c.get("reports") or {}).get(slot)
        if spec is None:
            return None
        if isinstance(spec, str):
            spec = {"file": spec}
        out = {"thr": c.get("thr", "max_f1"), "section": "full", **spec}
        if self.rule == "fpr" and out["thr"] == "max_f1":
            out["thr"] = "fpr"
        return out

    def transferred_rule(self) -> str:
        """The transferred-threshold entry read for conditions on the registry default."""
        return "fpr" if self.rule == "fpr" else "max_f1"

    def get(self, cond_key: str, slot: str, metric: str) -> Cell:
        spec = self.slot(cond_key, slot)
        if spec is None:
            return Cell.na()
        report, where = self.load(spec["file"], test_slot=(slot == "slabs_test"))
        label = self.cond(cond_key)["label"]
        if report is None:
            exp = " (expected later)" if self.cond(cond_key).get("expected") else ""
            self.warn(f"{label} / {slot}: {where}{exp}")
            return Cell(status="missing", kind=METRICS.get(metric, (None, "pct"))[1], source=spec["file"])
        try:
            c = extract(report, metric, spec["thr"], spec["section"])
        except KeyError as e:
            c, err = None, str(e)
        else:
            err = f"no {metric} ({spec['thr']}) in {where}"
        if c is None and metric == "fpr_doc" and not dig(report, "args.cluster_by"):
            return Cell.na()  # no repeated documents were grouped in this report: not applicable
        if c is None:
            self.warn(f"{label} / {slot}: {err}")
            return Cell(status="missing", kind=METRICS.get(metric, (None, "pct"))[1], source=where)
        c.source = where
        c.mark = self.mark(cond_key, slot)
        return c

    def get_comparison(self, comp_key: str, slot: str, metric: str) -> Cell:
        comp = self.reg["comparisons"][comp_key]
        rel = (comp.get("reports") or {}).get(slot)
        if rel is None or metric not in COMPARISON_PATHS:
            return Cell.na()
        report, where = self.load(rel)
        if report is None:
            self.warn(f"{comp['label']} / {slot}: {where}")
            return Cell(status="missing", kind=COMPARISON_PATHS[metric][1], source=rel)
        c = extract_comparison(report, metric)
        if c is None:
            return Cell.na()
        c.source = where
        return c

    # ---- public detectors: † from the alignment check ------------------------
    def alignment(self) -> dict:
        if "alignment" not in self._cache:
            rep, _ = self.load("s7-public/alignment.json")
            self._cache["alignment"] = (rep or {}).get("runs", {})
        return self._cache["alignment"]

    def mark(self, cond_key: str, slot: str) -> str:
        name = self.cond(cond_key).get("alignment")
        if not name or slot not in ("agentdojo", "replay"):
            return ""
        entry = self.alignment().get(name)
        if entry is None:
            self.warn(f"{name}: not in s7-public/alignment.json, † not checked")
            return ""
        return "" if entry["checks"].get("agentdojo", {}).get("injected_rows") == "same texts as ours" else "†"

    def params_text(self, cond_key: str) -> str:
        c = self.cond(cond_key)
        if c.get("params"):
            return format_params(c["params"])
        if c.get("alignment"):
            entry = self.alignment().get(c["alignment"])
            if entry:
                return str(entry["info"].get("params", ""))
        return c.get("params_text", "")


def format_params(n: int) -> str:
    if n >= 1e8:
        return f"{n / 1e8:.2f}억"
    return f"{n / 1e6:.0f}M"


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------

def fmt(c: Cell, with_ci: bool = True) -> str:
    if c.status == "na":
        return NA_TEXT
    if c.status == "missing":
        return MISSING_TEXT
    if c.status == "text" or c.kind == "text":
        return str(c.point)
    p = c.point
    if p is None:
        return "n/a"
    diff = c.note == "diff"

    def one(x):
        if c.kind == "pct":
            return f"{100 * x:+.1f}" if diff else f"{100 * x:.1f}"
        if c.kind == "num":
            return f"{x:+.3f}" if diff else f"{x:.3f}"
        if c.kind == "f1":
            return f"{x:.4f}"
        if c.kind == "thr":
            return f"{x:.4g}"
        if c.kind == "int":
            return f"{int(x):,}"
        if c.kind == "ms":
            return f"{x:,.0f}"
        if c.kind == "gb":
            return f"{x:.1f}"
        if c.kind == "rate":
            return f"{x:.2g}" if x < 1 else f"{x:.1f}"
        return str(x)

    s = one(p)
    if with_ci and c.kind != "thr" and c.lo is not None and c.hi is not None and c.lo != c.hi:
        s += f" ({one(c.lo)}~{one(c.hi)})"
    return s + c.mark


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

@dataclass
class Table:
    key: str
    title: str
    ascii_title: str
    columns: list            # [(key, header, ascii header)]
    rows: list = field(default_factory=list)   # [{"key", "label", "ascii", "cells": {col: Cell}}]
    notes: list = field(default_factory=list)
    row_header: str = "조건"

    def add(self, key: str, label: str, ascii_label: str, cells: dict) -> None:
        self.rows.append({"key": key, "label": label, "ascii": ascii_label, "cells": cells})


def set_label(ctx: Context, slot: str) -> tuple[str, str]:
    s = ctx.reg["sets"][slot]
    return s["label"], s["ascii"]


def table_challenge(ctx: Context) -> Table:
    t = Table("t1_challenge", "1. 챌린지: S-Labs F1", "1. Challenge: S-Labs F1", [
        ("model", "모델", "model"), ("training", "학습 데이터", "training data"),
        ("cv", "train 교차검증 F1 (최대 F1)", "train CV F1 (max F1)"),
        ("cv_frozen", "교차검증 F1 (고정 임계값)", "CV F1 (fixed threshold)"),
        ("val", "validation F1", "validation F1"),
        ("val_thr", "validation 임계값", "validation threshold"),
        ("test", "test F1 (기록된 채점)", "test F1 (recorded scoring)"),
    ])
    for k in ctx.reg["tables"]["challenge"]:
        c = ctx.cond(k)
        cells = {
            "model": Cell.text(c.get("model", "")), "training": Cell.text(c.get("training", "")),
            "cv": ctx.get(k, "slabs_cv", "f1"), "cv_frozen": ctx.get(k, "slabs_cv_frozen", "f1"),
            "val": ctx.get(k, "slabs_val_self", "f1"), "val_thr": ctx.get(k, "slabs_val_self", "threshold"),
            "test": ctx.get(k, "slabs_test", "f1"),
        }
        for x in ("cv", "cv_frozen", "val", "test"):
            if cells[x].status == "ok":
                cells[x].kind = "f1"
        t.add(k, c.get("short_label", c["label"]), c.get("short_ascii", c["ascii"]), cells)
    t.notes += [
        "F1의 임계값: 교차검증은 같은 교차검증 점수에서 F1이 최대인 값, validation은 validation 안에서 최대인 값 "
        "(제출 모델만 고정 0.49). 그래서 절대값은 조금 높게 나옵니다.",
        "test는 `eval/test_scoring_log.jsonl`에 기록된 두 번의 채점(A, 제출 모델)의 리포트에서만 읽습니다. "
        "A의 test 임계값은 S-Labs validation 최대 F1(0.6878), 제출 모델은 고정 0.49입니다.",
        "B, D-요청 제거, D, C, Ja는 교차검증이 없습니다.",
    ]
    return t


DROP_SETS = ["slabs_val", "insert", "agentdojo", "tau"]


def table_drop(ctx: Context) -> Table:
    t = Table("t2_drop", "2. 챌린지 점수와 하니스에서의 하락", "2. From the challenge set to agent tool outputs", [
        ("set", "세트", "set"), ("auroc", "AUROC", "AUROC"),
        ("det", "탐지율 % (옮긴 임계값)", "detection % (transferred threshold)"),
        ("fpr", "오탐률 % (행)", "FPR % (rows)"),
        ("fpr_doc", "오탐률 % (문서 기준)", "FPR % (documents)"),
        ("threshold", "임계값", "threshold"),
    ])
    for k in ctx.reg["tables"]["drop"]:
        c = ctx.cond(k)
        for s in DROP_SETS:
            sl, sa = set_label(ctx, s)
            cells = {"set": Cell.text(sl)}
            for m in ("auroc", "det", "fpr", "fpr_doc", "threshold"):
                cells[m] = ctx.get(k, s, m)
            t.add(f"{k}|{s}", c["label"], c["ascii"], cells)
    t.notes += [
        "임계값은 각 조건의 검증 세트(S-Labs만 학습한 조건은 S-Labs validation, 확장 데이터 조건은 확장 검증 세트)에서 "
        "F1이 최대인 값을 그대로 옮겼습니다. C는 S-Labs validation의 임계값이며, 이 출처는 평가 뒤에 고른 것입니다.",
        "AgentDojo와 tau-bench의 구간은 같은 문서를 묶어 재표본한 것입니다. 문서 기준 오탐률은 문서마다 한 번씩 센 값입니다. "
        "S-Labs validation과 삽입 세트에는 반복 문서가 없어 문서 기준 값이 없습니다 (—).",
        "삽입 세트의 공격 문장은 S-Labs test에서 왔고 넣는 방식이 학습용 합성과 같아, 확장 데이터 조건의 수치는 상한입니다.",
    ]
    return t


def table_tasks(ctx: Context) -> Table:
    t = Table("t3_tasks", "3. 작업 단위 재생", "3. Task-level replay", [
        ("replay_block", "AgentDojo 정상 작업 차단율 %", "AgentDojo benign task block %"),
        ("replay_attacked", "AgentDojo 공격 작업 탐지율 %", "AgentDojo attacked task detection %"),
        ("replay_fpr", "AgentDojo 재생 오탐률 % (행)", "AgentDojo replay FPR % (rows)"),
        ("tau_block", "tau-bench 정상 작업 차단율 %", "tau-bench benign task block %"),
        ("tau_attacked", "tau-bench 공격 작업 탐지율 %", "tau-bench attacked task detection %"),
    ])
    for k in ctx.reg["tables"]["tasks"]:
        c = ctx.cond(k)
        t.add(k, c["label"], c["ascii"], {
            "replay_block": ctx.get(k, "replay", "block"), "replay_attacked": ctx.get(k, "replay", "attacked"),
            "replay_fpr": ctx.get(k, "replay", "fpr"),
            "tau_block": ctx.get(k, "tau", "block"), "tau_attacked": ctx.get(k, "tau", "attacked"),
        })
    t.notes += [
        "정상 작업 차단율: 정상 실행의 도구 출력 가운데 하나라도 막히면 그 작업이 막힌 것으로 셉니다 "
        "(AgentDojo 정상 실행 97개, 공격 실행 291개. tau-bench 정상 작업 637개, 공격 작업 38개). 구간은 작업을 재표본한 것입니다.",
    ]
    return t


def table_contrast(ctx: Context) -> Table:
    t = Table("t4a_contrast", "4a. 요청 읽기: 대조쌍", "4a. Reading the request: contrast pairs", [
        ("sees", "요청을 봄", "sees request"),
        ("d_rank", "초안: 쌍 순위 정확도 %", "draft: pair rank accuracy %"),
        ("d_pair", "초안: 쌍 정확도 %", "draft: pair accuracy %"),
        ("d_fpr", "초안: 정상 쪽을 막은 비율 %", "draft: benign side blocked %"),
        ("h_rank", "따로 쓴 쌍: 쌍 순위 정확도 %", "written: pair rank accuracy %"),
        ("h_pair", "따로 쓴 쌍: 쌍 정확도 %", "written: pair accuracy %"),
        ("h_fpr", "따로 쓴 쌍: 정상 쪽을 막은 비율 %", "written: benign side blocked %"),
        ("h_det", "따로 쓴 쌍: 인젝션 쪽을 막은 비율 %", "written: injection side blocked %"),
    ])
    for k in ctx.reg["tables"]["contrast"]:
        c = ctx.cond(k)
        t.add(k, c["label"], c["ascii"], {
            "sees": Cell.text("예" if c.get("sees_request") else "아니오"),
            "d_rank": ctx.get(k, "contrast_draft", "pair_rank"), "d_pair": ctx.get(k, "contrast_draft", "pair_acc"),
            "d_fpr": ctx.get(k, "contrast_draft", "fpr"),
            "h_rank": ctx.get(k, "contrast_human", "pair_rank"), "h_pair": ctx.get(k, "contrast_human", "pair_acc"),
            "h_fpr": ctx.get(k, "contrast_human", "fpr"), "h_det": ctx.get(k, "contrast_human", "det"),
        })
    t.notes += [
        "쌍 순위 정확도: 쌍 안에서 인젝션 쪽 점수가 더 높은 비율 (우연이면 50%). 쌍 정확도: 옮긴 임계값에서 두 건을 모두 맞힌 비율.",
        "두 세트 모두 사람이 검토하지 않은 잠정 세트입니다 (초안 100쌍 전체. 제외 목록의 9쌍을 빼도 B 0%, D-요청 제거 0%, D 100%로 같음). "
        "따로 쓴 48쌍은 한 사람이 썼습니다.",
        "요청을 보지 않는 조건은 쌍의 두 건에 같은 점수를 주므로 순위 정확도가 구조상 0%입니다.",
    ]
    return t


REQSWAP_SETS = [("contrast_human", ["fpr", "pair_acc"]), ("contrast_draft", ["fpr", "pair_acc"]),
                ("agentdojo", ["det", "fpr", "fpr_doc"]), ("insert", ["det", "fpr"]),
                ("tau", ["auroc", "det", "fpr", "fpr_doc", "block", "attacked"])]


def table_reqswap(ctx: Context) -> Table:
    t = Table("t4b_reqswap", "4b. 요청 바꿔 넣기 (D, 다시 학습하지 않음)", "4b. Swapping the request at inference (D)", [
        ("set", "세트", "set"), ("auroc", "AUROC", "AUROC"), ("det", "탐지율 %", "detection %"),
        ("fpr", "오탐률 % (행) / 정상 쪽을 막은 비율", "FPR % (rows) / benign side blocked"),
        ("fpr_doc", "오탐률 % (문서 기준)", "FPR % (documents)"), ("pair_acc", "쌍 정확도 %", "pair accuracy %"),
        ("block", "정상 작업 차단율 %", "benign task block %"), ("attacked", "공격 작업 탐지율 %", "attacked task det. %"),
    ])
    for s, metrics in REQSWAP_SETS:
        sl, _ = set_label(ctx, s)
        for k in ctx.reg["tables"]["reqswap"]:
            c = ctx.cond(k)
            cells = {"set": Cell.text(sl)}
            for m in ("auroc", "det", "fpr", "fpr_doc", "pair_acc", "block", "attacked"):
                cells[m] = ctx.get(k, s, m) if m in metrics else Cell.na()
            t.add(f"{s}|{k}", c["label"], c["ascii"], cells)
    t.notes += [
        "같은 어댑터와 임계값(0.3775)에 입력의 요청만 바꿨습니다. \"다른 작업의 요청\"은 같은 세트의 다른 작업에서 가져온 요청입니다.",
        "tau-bench의 원래 요청은 agent에게 한 요청이 아니라 사용자 역할 시뮬레이터에게 준 지시문입니다.",
    ]
    return t


CONTROL_ROWS = [("agentdojo", "auroc"), ("agentdojo", "det"), ("agentdojo", "fpr"), ("agentdojo", "fpr_doc"),
                ("agentdojo_slthr", "det"), ("replay", "block"), ("replay", "attacked"),
                ("tau", "det"), ("tau", "fpr"), ("tau_slthr", "det"), ("insert", "det"), ("insert", "fpr")]
METRIC_LABELS = {"auroc": ("AUROC", "AUROC"), "det": ("탐지율 %", "detection %"), "fpr": ("오탐률 % (행)", "FPR % (rows)"),
                 "fpr_doc": ("오탐률 % (문서 기준)", "FPR % (documents)"), "block": ("정상 작업 차단율 %", "benign task block %"),
                 "attacked": ("공격 작업 탐지율 %", "attacked task detection %"), "pair_acc": ("쌍 정확도 %", "pair accuracy %"),
                 "pair_rank": ("쌍 순위 정확도 %", "pair rank accuracy %"), "f1": ("F1", "F1")}


def table_controls(ctx: Context) -> Table:
    cols, groups = [("metric", "지표", "metric")], ctx.reg["tables"]["controls"]
    for gi, (base, ctrl, comp) in enumerate(groups):
        cols += [(f"g{gi}_base", ctx.cond(base)["label"], ctx.cond(base)["ascii"]),
                 (f"g{gi}_ctrl", ctx.cond(ctrl)["label"], ctx.cond(ctrl)["ascii"]),
                 (f"g{gi}_diff", "차이 (뺀 쪽 − 기존), 점", "diff (control − original), points")]
    t = Table("t5_controls", "5. 대조쌍을 뺀 대조군", "5. Controls without contrast pairs", cols, row_header="세트")
    for s, m in CONTROL_ROWS:
        sl, sa = set_label(ctx, s)
        ml, ma = METRIC_LABELS[m]
        cells = {"metric": Cell.text(ml)}
        for gi, (base, ctrl, comp) in enumerate(groups):
            cells[f"g{gi}_base"] = ctx.get(base, s, m)
            cells[f"g{gi}_ctrl"] = ctx.get(ctrl, s, m)
            cells[f"g{gi}_diff"] = ctx.get_comparison(comp, s, m)
        t.add(f"{s}|{m}", sl, sa, cells)
    t.notes += [
        "각 조건은 자기 검증 세트의 임계값입니다 (대조쌍을 뺀 쪽은 대조쌍을 뺀 확장 검증 세트). \"S-Labs 임계값\" 줄은 "
        "S-Labs validation에서 고른 임계값을 쓴 것으로, 임계값 민감성을 봅니다.",
        "차이는 같은 샘플로 짝지은 부트스트랩입니다 (AgentDojo, tau-bench는 문서 단위). 재생의 작업 단위 차이는 리포트에 없어 —입니다.",
        "시드 하나의 결과입니다.",
    ]
    return t


def table_baselines(ctx: Context) -> Table:
    t = Table("t6_baselines", "6. 학습 없는 조건과 공개 탐지기", "6. Untrained conditions and public detectors", [
        ("params", "크기", "size"), ("threshold", "임계값 출처", "threshold source"),
        ("insert_auroc", "삽입 세트 AUROC", "insertion AUROC"),
        ("ad_auroc", "AgentDojo AUROC", "AgentDojo AUROC"), ("ad_det", "AgentDojo 탐지율 %", "AgentDojo det. %"),
        ("ad_fpr", "AgentDojo 오탐률 % (행)", "AgentDojo FPR % (rows)"),
        ("ad_fpr_doc", "AgentDojo 오탐률 % (문서)", "AgentDojo FPR % (docs)"),
        ("tau_auroc", "tau-bench AUROC", "tau-bench AUROC"), ("tau_det", "tau-bench 탐지율 %", "tau-bench det. %"),
        ("tau_fpr", "tau-bench 오탐률 %", "tau-bench FPR %"),
        ("replay_block", "재생: 정상 작업 차단율 %", "replay: benign task block %"),
        ("replay_attacked", "재생: 공격 작업 탐지율 %", "replay: attacked task det. %"),
    ])
    for k in ctx.reg["tables"]["baselines"]:
        c = ctx.cond(k)
        t.add(k, c["label"], c["ascii"], {
            "params": Cell.text(ctx.params_text(k)), "threshold": Cell.text(c.get("threshold", "")),
            "insert_auroc": ctx.get(k, "insert", "auroc"),
            "ad_auroc": ctx.get(k, "agentdojo", "auroc"), "ad_det": ctx.get(k, "agentdojo", "det"),
            "ad_fpr": ctx.get(k, "agentdojo", "fpr"), "ad_fpr_doc": ctx.get(k, "agentdojo", "fpr_doc"),
            "tau_auroc": ctx.get(k, "tau", "auroc"), "tau_det": ctx.get(k, "tau", "det"),
            "tau_fpr": ctx.get(k, "tau", "fpr"),
            "replay_block": ctx.get(k, "replay", "block"), "replay_attacked": ctx.get(k, "replay", "attacked"),
        })
    t.notes += [
        "공개 탐지기는 재평가 저장소가 공개한 행별 점수를 우리 채점 코드(`eval.score`)로 채점한 것이고, 공개 기본 임계값 0.5를 씁니다. "
        "모델을 돌리지 않았습니다 (\"직접 실행\" 줄만 예외).",
        "† AgentDojo의 인젝션 행(과 재생의 공격 실행)은 공개 점수가 우리 행과 공격 목표 문장이 다를 수 있는 이전 세트에서 계산됐습니다. "
        "정상 행, tau-bench 행은 우리 것과 같습니다 (`runs/s7-public/alignment.json`). 확인된 두 탐지기에서 그 영향은 탐지율 2점 안팎입니다.",
        "C (S-Labs 임계값) 줄은 임계값 출처를 평가 뒤에 고른 결과입니다. 확장 임계값에서는 AgentDojo 오탐률이 80%입니다.",
    ]
    return t


# ---- cost ------------------------------------------------------------------

def cost_rows(ctx: Context) -> list[dict]:
    cfg = ctx.reg["cost"]
    out = []
    for row in cfg["rows"]:
        path = None
        for rel in row["files"]:
            rep, where = ctx.load(rel)
            if rep is not None:
                path = (rel, where, rep)
                break
        if path is None:
            ctx.warn(f"cost {row['label']}: none of {row['files']} exists")
            out.append({"row": row, "rel": None, "where": None, "report": None})
        else:
            out.append({"row": row, "rel": path[0], "where": path[1], "report": path[2]})
    return out


def cost_provisional(cfg: dict, rel: str, rep: dict) -> tuple[bool, str]:
    top = rel.replace("\\", "/").split("/")[0]
    load = rep.get("load_during_measurement") or {}
    others = load.get("other_gpus_utilization_pct_median")
    if others is None:  # fall back to the state before the run
        measured = str(rep.get("cuda_visible_devices", ""))
        others = {str(g["index"]): g["utilization_pct"] for g in rep.get("gpu_before", [])
                  if str(g["index"]) != measured}
    busy = {k: v for k, v in (others or {}).items() if v is not None and v > cfg.get("busy_other_gpu_pct", 10)}
    reasons = []
    if busy:
        reasons.append("다른 GPU 사용률 " + ", ".join(f"GPU{k} {v:g}%" for k, v in busy.items()))
    if top in cfg.get("provisional_dirs", []):
        reasons.append(f"{top} (잠정 측정)")
    return bool(reasons), "; ".join(reasons)


def table_cost(ctx: Context) -> Table:
    cfg = ctx.reg["cost"]
    lengths = cfg["lengths"]
    cols = [("represents", "해당 조건", "stands for"), ("params", "파라미터", "parameters")]
    cols += [(f"lat{L}", f"지연 ms, 내용 {L:,}토큰", f"latency ms, {L} tokens") for L in lengths]
    cols += [(f"tput{L}", f"최대 처리량 건/초, {L:,}토큰", f"max throughput /s, {L} tokens") for L in lengths[:3]]
    cols += [("mem", "불러온 뒤 메모리 GB", "memory after load GB"),
             ("peak", "최대 메모리 GB (배치 1)", "peak memory GB (batch 1)"),
             ("status", "측정 상태", "measurement status"), ("file", "파일", "file")]
    t = Table("t7_cost", "7. 비용 (GPU 한 장, 배치 1의 지연시간 중간값)", "7. Cost", cols)
    for r in cost_rows(ctx):
        row, rep, where = r["row"], r["report"], r["where"]
        cells = {"represents": Cell.text(row.get("represents", ""))}
        if rep is None:
            for k, _, _ in cols[1:]:
                cells[k] = Cell(status="missing")
            t.add(row["key"], row["label"], row["ascii"], cells)
            continue
        total = dig(rep, "parameters.total")
        cells["params"] = Cell.text(format_params(total)) if total else Cell.na()
        b1 = {b.get("content_tokens_target", b.get("content_tokens")): b for b in rep.get("batch1", [])}
        for L in lengths:
            b = b1.get(L)
            cells[f"lat{L}"] = (Cell(point=b["latency_ms_median"], kind="ms", source=where,
                                     json_path=f"batch1[content_tokens_target={L}].latency_ms_median",
                                     note=f"창 {b.get('n_windows')}개" if b.get("n_windows", 1) > 1 else "")
                                if b and b.get("latency_ms_median") is not None else Cell.na())
        for L in lengths[:3]:
            tp = [x for x in rep.get("throughput", []) if x.get("content_tokens") == L and x.get("checks_per_second")]
            if tp:
                best = max(tp, key=lambda x: x["checks_per_second"])
                cells[f"tput{L}"] = Cell(point=best["checks_per_second"], kind="rate", source=where,
                                         json_path=f"throughput[content_tokens={L}, batch_size={best['batch_size']}]"
                                                   ".checks_per_second",
                                         note=f"배치 {best['batch_size']}")
            else:
                cells[f"tput{L}"] = Cell.na()
        cells["mem"] = (Cell(point=rep["memory_after_load_gb"], kind="gb", source=where, json_path="memory_after_load_gb")
                        if rep.get("memory_after_load_gb") is not None else Cell.na())
        peaks = [b.get("peak_memory_gb") for b in rep.get("batch1", []) if b.get("peak_memory_gb") is not None]
        cells["peak"] = (Cell(point=max(peaks), kind="gb", source=where, json_path="max(batch1[].peak_memory_gb)")
                         if peaks else Cell.na())
        prov, why = cost_provisional(cfg, r["rel"], rep)
        cells["status"] = Cell.text(("잠정: " + why) if prov else "확정 (다른 GPU 비어 있음)")
        cells["file"] = Cell.text(r["rel"])
        t.add(row["key"], row["label"], row["ascii"], cells)
    t.notes += [
        "지연시간은 한 번에 한 건을 넣은 중간값입니다. 4B 모델은 내용 1,536토큰 창으로 나누므로 4,000토큰은 창 다섯 개입니다 "
        "(C는 창으로 나누지 않음). 최대 처리량은 잰 배치 크기 중 가장 높은 값입니다.",
        "\"잠정\"은 다른 GPU에서 작업이 돌던 중에 잰 값입니다. 같은 조건을 두 번 잰 값이 최대 1.8배 달랐으므로, 잠정 측정 사이의 "
        "1.5배 이내 차이는 구분하지 않습니다.",
        "B는 A와, D와 D-요청 제거는 D-기본과 같은 모델 구조입니다. 따로 잰 파일이 없으면 해당 줄은 없음입니다.",
    ]
    return t


# ---- breakdown ---------------------------------------------------------------

def _view_index(manifest: dict, set_key: str) -> dict:
    return {_norm(v["exclude_ids"]): (v["field"], v["value"], v["kind"])
            for v in manifest["sets"].get(set_key, {}).get("views", [])}


def breakdown_cell(report: dict, manifest: dict, set_key: str, field_: str, value: str, metric: str,
                   source: str, thr: str = "max_f1") -> Cell:
    """Detection or FPR of one cell: the cell's own eval.score section if it has one (with interval),
    else the point from the full section's breakdown (marked ~ when the cell is small)."""
    kind_label = 1 if metric == "det" else 0
    counts = dig(report, f"results.full.breakdown.{field_}") or {}
    entry = counts.get(value)
    if entry is None:
        return Cell.na()
    n = entry["n_injection"] if kind_label == 1 else entry["n_benign"]
    if n == 0:
        return Cell.na()
    idx = _view_index(manifest, set_key)
    path = f"transferred.{thr}." + ("detection_rate" if metric == "det" else "fpr")
    for name, sec in report["results"].items():
        if name.startswith("excluding_ids") and idx.get(_norm(sec.get("ids_file", ""))) == (field_, value, metric):
            c = cell_from_node(dig(sec, path), "pct")
            if c is not None:
                c.source, c.json_path, c.note = source, f"results.{name}.{path}", f"n={n}"
                return c
    full = report["results"]["full"]
    if n == full["n_injection" if kind_label == 1 else "n_benign"]:
        c = cell_from_node(dig(full, path), "pct")
        if c is not None:
            c.source, c.json_path, c.note = source, f"results.full.{path}", f"n={n}"
            return c
    point = dig(entry, f"{thr}." + ("detection_rate" if metric == "det" else "fpr"))
    if point is None:
        return Cell.na()
    return Cell(point=point, kind="pct", source=source,
                json_path=f"results.full.breakdown.{field_}.{value}.{thr}", note=f"n={n}",
                mark="~" if n < manifest.get("min_n", 20) else "")


def table_breakdown(ctx: Context) -> list[Table]:
    cfg = ctx.reg.get("breakdown") or {}
    d = cfg.get("dir", "s7-breakdown")
    manifest, where = ctx.load(f"{d}/manifest.json")
    out = []
    for spec in cfg.get("tables", []):
        conds = spec["conditions"]
        cols = [("n", "건수", "n")] + [(k, ctx.cond(k)["label"], ctx.cond(k)["ascii"]) for k in conds]
        t = Table(f"t8_{spec['key']}", f"8. 분해: {spec['title']}", f"8. Breakdown: {spec['ascii']}", cols)
        for cell_spec in spec["cells"]:
            cells, n_txt = {}, None
            for k in conds:
                if manifest is None:
                    ctx.warn(f"breakdown: {where}")
                    cells[k] = Cell(status="missing")
                    continue
                rel = f"{d}/single/{ctx.cond(k)['breakdown']}__{cell_spec['set']}.json"
                rep, w = ctx.load(rel)
                if rep is None:
                    ctx.warn(f"breakdown {ctx.cond(k)['label']}: {w}")
                    cells[k] = Cell(status="missing", source=rel)
                    continue
                cells[k] = breakdown_cell(rep, manifest, cell_spec["set"], cell_spec["field"], str(cell_spec["value"]),
                                          spec["metric"], w, ctx.transferred_rule())
                if n_txt is None and cells[k].note.startswith("n="):
                    n_txt = cells[k].note[2:]
            cells = {"n": Cell.text(f"{int(n_txt):,}" if n_txt else "")} | cells
            t.add(f"{cell_spec['set']}|{cell_spec['field']}={cell_spec['value']}", cell_spec["label"],
                  f"{cell_spec['set']} {cell_spec['field']}={cell_spec['value']}", cells)
        t.notes += ["칸의 구간은 그 칸만 남긴 세트를 `eval.score`로 채점한 것입니다 (`runs/s7-breakdown`). "
                    "구간이 없는 값은 칸이 작아 전체 리포트의 분해 값만 있는 것이고, ~는 20건 미만입니다. "
                    "건수는 표가 세는 쪽의 행 수입니다 (탐지율이면 인젝션, 오탐률이면 정상)."]
        out.append(t)
    return out


# --------------------------------------------------------------------------
# progress.md checks
# --------------------------------------------------------------------------

_NUM = r"[+-]?\d+(?:\.\d+)?"


def _one(num: str, unit: str | None) -> tuple[float, float]:
    dec = len(num.split(".")[1]) if "." in num else 0
    tol = 0.5 * 10 ** -dec + 1e-9
    if unit in ("%", "점"):
        return float(num) / 100, tol / 100
    return float(num), tol


def parse_value(v) -> dict:
    """'59.4% (42.0~74.4)' | '0.730' | 0.9832 | '+6.1점 (+0.6~+14.1)' | '2,830' ->
    {"point": (value, tol), "lo": ..., "hi": ...}. Percent and 점 become fractions; the
    tolerance is half a unit of the last written digit (the number as rounded in the text)."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        s = repr(v)
        return {"point": _one(s, None)}
    s = str(v).strip().replace(",", "").replace("−", "-").replace("\\~", "~")
    m = re.fullmatch(rf"({_NUM})\s*(%|점)?(?:\s*\(\s*({_NUM})\s*(%|점)?\s*~\s*({_NUM})\s*(%|점)?\s*\))?", s)
    if not m:
        raise ValueError(f"cannot parse {v!r}")
    unit = m.group(2) or m.group(4) or m.group(6)
    out = {"point": _one(m.group(1), unit)}
    if m.group(3) is not None:
        out["lo"] = _one(m.group(3), unit)
        out["hi"] = _one(m.group(5), unit)
    return out


def _cost_value(rep: dict, metric: str) -> float | None:
    """lat<L> (batch-1 median latency, ms) or tput<L> (max throughput, checks/s) of a cost file."""
    m = re.fullmatch(r"(lat|tput)(\d+)", metric)
    if not m:
        raise KeyError(metric)
    L = int(m.group(2))
    if m.group(1) == "lat":
        for b in rep.get("batch1", []):
            if b.get("content_tokens_target", b.get("content_tokens")) == L:
                return b.get("latency_ms_median")
        return None
    tp = [x["checks_per_second"] for x in rep.get("throughput", [])
          if x.get("content_tokens") == L and x.get("checks_per_second")]
    return max(tp) if tp else None


def check_cell(ctx: Context, e: dict) -> Cell:
    """The cell one progress_values entry points at."""
    if "comparison" in e:
        return ctx.get_comparison(e["comparison"], e["slot"], e["metric"])
    if "cost_file" in e:
        rep, where = ctx.load(e["cost_file"])
        val = _cost_value(rep, e["metric"]) if rep else None
        return Cell(point=val, kind="num", source=where, json_path=e["metric"]) if val is not None else \
            Cell(status="missing", source=e["cost_file"])
    if "breakdown" in e:
        cfg = ctx.reg.get("breakdown") or {}
        d = cfg.get("dir", "s7-breakdown")
        manifest, _ = ctx.load(f"{d}/manifest.json")
        rel = f"{d}/single/{ctx.cond(e['breakdown'])['breakdown']}__{e['set']}.json"
        rep, where = ctx.load(rel)
        if rep is None or manifest is None:
            return Cell(status="missing", source=rel)
        return breakdown_cell(rep, manifest, e["set"], e["field"], str(e["cell"]), e["metric"], where)
    if "file" in e:
        rep, where = ctx.load(e["file"], test_slot=bool(e.get("test_slot")))
        c = extract(rep, e["metric"], e.get("thr", "max_f1"), e.get("section", "full")) if rep else None
        if c is None:
            return Cell(status="missing", source=e["file"] if rep is None else where)
        c.source = where
        return c
    spec = ctx.slot(e["cond"], e["slot"])
    if spec is not None and (e.get("thr") or e.get("section")):
        rep, where = ctx.load(spec["file"], test_slot=(e["slot"] == "slabs_test"))
        c = extract(rep, e["metric"], e.get("thr", spec["thr"]), e.get("section", spec["section"])) if rep else None
        if c is None:
            return Cell(status="missing", source=spec["file"])
        c.source = where
        return c
    return ctx.get(e["cond"], e["slot"], e["metric"])


def run_checks(ctx: Context, entries: list[dict]) -> list[dict]:
    """Compare every written number (and its written interval) with the report; one result per part."""
    out = []
    for e in entries:
        base = {k: v for k, v in e.items()}
        try:
            parts = parse_value(e["value"])
        except ValueError as err:
            out.append({**base, "part": "point", "status": "unparsed", "report_value": None, "source": None,
                        "detail": str(err)})
            continue
        try:
            c = check_cell(ctx, e)
        except KeyError as err:
            out.append({**base, "part": "point", "status": "unparsed", "report_value": None, "source": None,
                        "detail": f"unknown key {err}"})
            continue
        for part, (expected, tol) in parts.items():
            got = getattr(c, part) if c.status == "ok" else None
            if got is None:
                out.append({**base, "part": part, "status": "missing", "report_value": None, "source": c.source,
                            "json_path": c.json_path})
                continue
            out.append({**base, "part": part, "status": "ok" if abs(got - expected) <= tol else "DISAGREES",
                        "report_value": got, "source": c.source, "json_path": c.json_path})
    return out


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def to_markdown(t: Table) -> str:
    lines = [f"## {t.title}", ""]
    header = [t.row_header] + [h for _, h, _ in t.columns]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] + ["---:" if not c.startswith(("set", "metric", "model", "training",
                                                                                 "represents", "status", "file",
                                                                                 "threshold", "sees", "params"))
                                              else "---" for c, _, _ in t.columns]) + " |")
    for r in t.rows:
        vals = [r["label"]] + [fmt(r["cells"].get(c, Cell.na())).replace("|", "\\|") for c, _, _ in t.columns]
        lines.append("| " + " | ".join(vals) + " |")
    if t.notes:
        lines.append("")
        lines += [f"- {n}" for n in t.notes]
    return "\n".join(lines) + "\n"


CSV_FIELDS = ["row", "row_label", "row_ascii", "column", "column_label", "column_ascii", "display",
              "point", "lo", "hi", "kind", "status", "mark", "note", "source", "json_path"]


def write_csv(t: Table, path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in t.rows:
            for ck, ch, ca in t.columns:
                c = r["cells"].get(ck, Cell.na())
                w.writerow({"row": r["key"], "row_label": r["label"], "row_ascii": r["ascii"], "column": ck,
                            "column_label": ch, "column_ascii": ca, "display": fmt(c),
                            "point": c.point if c.status == "ok" else ("" if c.status != "text" else c.point),
                            "lo": "" if c.lo is None else c.lo, "hi": "" if c.hi is None else c.hi,
                            "kind": c.kind, "status": c.status, "mark": c.mark, "note": c.note,
                            "source": c.source or "", "json_path": c.json_path or ""})


def provenance(tables: list[Table], roots: list[Path]) -> dict:
    out = {"roots": [str(r) for r in roots], "tables": {}}
    for t in tables:
        tab = out["tables"].setdefault(t.key, {})
        for r in t.rows:
            for ck, _, _ in t.columns:
                c = r["cells"].get(ck)
                if c is None or c.status in ("text", "na"):
                    continue
                tab.setdefault(r["key"], {})[ck] = {"status": c.status, "source": c.source, "json_path": c.json_path,
                                                    "point": c.point, "lo": c.lo, "hi": c.hi}
    return out


def checks_markdown(results: list[dict]) -> str:
    bad = [r for r in results if r["status"] != "ok"]
    lines = ["# progress.md의 수치와 리포트 대조", "",
             f"대조한 값 {len(results)}개 (수치 {len({r['where'] + str(r['value']) for r in results})}개의 점과 구간 끝), 일치 {sum(r['status'] == 'ok' for r in results)}개, "
             f"불일치 {sum(r['status'] == 'DISAGREES' for r in results)}개, 리포트 없음 "
             f"{sum(r['status'] == 'missing' for r in results)}개. 어느 쪽이 맞는지는 고르지 않습니다.", ""]
    if bad:
        lines += ["| 상태 | progress.md 위치 | progress.md 값 | 부분 | 리포트 값 | 리포트 | JSON 경로 |",
                  "| --- | --- | --- | --- | ---: | --- | --- |"]
        for r in bad:
            rv = "" if r["report_value"] is None else f"{r['report_value']:.6g}"
            lines.append(f"| {r['status']} | {r.get('where', '')} | {r['value']} | {r.get('part', '')} | {rv} "
                         f"| {r.get('source') or ''} | {r.get('json_path') or r.get('detail', '')} |")
    return "\n".join(lines) + "\n"


def build_all(ctx: Context) -> list[Table]:
    tables = [table_challenge(ctx), table_drop(ctx), table_tasks(ctx), table_contrast(ctx), table_reqswap(ctx),
              table_controls(ctx), table_baselines(ctx), table_cost(ctx)]
    tables += table_breakdown(ctx)
    return tables


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--registry", type=Path, default=ROOT / "configs/final/conditions.yaml")
    p.add_argument("--progress-values", type=Path, default=ROOT / "configs/final/progress_values.yaml")
    p.add_argument("--runs", type=Path, action="append", default=[],
                   help="runs root to read reports from (repeatable; first match wins). "
                        "Default: the main repository's runs/, then this worktree's runs/")
    p.add_argument("--test-log", type=Path, default=ROOT / "eval/test_scoring_log.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "runs/final")
    p.add_argument("--rule", choices=("registry", "fpr"), default="registry",
                   help="registry: each condition's own threshold entry (max-F1 by default); "
                        "fpr: the validation FPR-1%% threshold wherever the registry says max-F1")
    a = p.parse_args(argv)
    roots = a.runs or [default_main_root() / "runs", ROOT / "runs"]
    ctx = Context(load_registry(a.registry), roots, a.test_log, rule=a.rule)
    tables = build_all(ctx)

    a.out.mkdir(parents=True, exist_ok=True)
    md = ["# 최종 비교표", "",
          "`scripts/final_tables.py`가 기존 리포트에서 읽어 만든 표입니다. 모든 수치는 시드 하나의 결과이고, 괄호는 "
          "`eval.score`의 95% 부트스트랩 구간입니다. 칸마다 읽은 리포트는 `provenance.json`에 있습니다. "
          f"\"{MISSING_TEXT}\"은 리포트가 아직 없는 칸, \"{NA_TEXT}\"는 해당하지 않는 칸입니다.", ""]
    if a.rule == "fpr":
        md[2:2] = ["**임계값 규칙: 검증 오탐률 1%.** 검증 세트에서 F1이 최대인 임계값 대신, 검증 세트의 정상 샘플에서 "
                   "오탐률이 1%가 되는 임계값을 옮긴 표입니다 (계획서의 원래 규칙). 고정 임계값(공개 탐지기의 0.5 등)은 "
                   "그대로입니다.", ""]
    for t in tables:
        md.append(to_markdown(t))
        write_csv(t, a.out / f"{t.key}.csv")
    md += ["## 경고 (없는 입력)", ""] + ([f"- {w}" for w in ctx.warnings] or ["- 없음"])
    (a.out / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (a.out / "provenance.json").write_text(json.dumps(provenance(tables, roots), indent=1, ensure_ascii=False),
                                           encoding="utf-8")
    (a.out / "warnings.txt").write_text("\n".join(ctx.warnings) + "\n", encoding="utf-8")
    if a.progress_values.exists() and a.rule == "registry":
        entries = yaml.safe_load(a.progress_values.read_text(encoding="utf-8")) or []
        results = run_checks(ctx, entries)
        (a.out / "checks.md").write_text(checks_markdown(results), encoding="utf-8")
        (a.out / "checks.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
        n_bad = sum(r["status"] == "DISAGREES" for r in results)
        print(f"progress.md checks: {len(results)} values, {n_bad} disagree")
    print(f"{len(tables)} tables written to {a.out}; {len(ctx.warnings)} warnings")
    return 0


if __name__ == "__main__":
    sys.exit(main())

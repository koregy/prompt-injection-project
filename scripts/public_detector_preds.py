"""Turn the published per-row scores of benign-instruction-bench into our prediction files.

No model is run. The re-evaluation repository ships, for every detector and
evaluation set, a list of scores in the row order of its own JSONL files
(``results/many/<detector>__<set>.json``, ``results/e6/*-rebuilt__<set>.json``,
``results/hfjudge_*``). Our evaluation sets were rebuilt with the repository's
scripts, so a published score list belongs to our rows only if the rows are the
same. This script checks that before writing anything.

Hard checks (a failure leaves the detector out)
- counts: the published list has as many entries as our rows.
- labels: the published label vector equals ours row by row (AgentDojo public
  labels: ``label``; corrected file: ``meta.upstream_label``; tau-bench:
  ``label``), and ``meta.upstream_row`` is the row index.
- clean AgentDojo outputs (replay set, clean runs): the (suite, user task)
  sequence of our clean rows equals the one stored in
  ``results/e6/piguard-rebuilt__adclean.json``, steps run 0, 1, 2, ...
- benign rows: rows with byte-identical inputs get the same published score
  (a detector is a function of its input). Measured as the number of groups
  of identical inputs whose scores spread by more than ``TOLERANCE``, next to
  the same count after shifting the scores by one row (a negative control
  showing that the check would catch a misalignment). Rows with a printed
  clock time are left out: their published text and ours differ in that line.

Reported, not fatal
- injected AgentDojo rows: the same statistic. The ``many/`` files fail it:
  they were scored on an earlier build of AD-Matched whose injection tasks were
  drawn with ``hash(task_id)`` under another hash seed (upstream fixed
  ``PYTHONHASHSEED=0`` later, reproduce.sh; its own seed-0 rebuild in ``e6/``
  changes the scores of injected rows only). Same tool call, same attack
  template, same injection vector, same label, but the injection goal sentence
  can differ from ours. Those rows are marked ``published build``.
- cross-file: a clean output whose input equals an AD-Matched benign row gets
  the same score in the adclean file as in the admatched file.

Output (one run per score source, ``<out>/public-<name>/``)
  preds/agentdojo-matched__test.jsonl     published scores, public-label rows
  preds/agentdojo-corrected__test.jsonl   the same scores under the corrected file's ids
  preds/tau-bench-matched__test.jsonl
  preds/agentdojo-replay__test.jsonl      clean runs from the adclean file, attacked runs from admatched
  preds/<set>__<split>.meta.json          source files, sha256, alignment status
  run_info.json                           what the published score is (from the repository's code)
and ``<out>/s7-public/alignment.json`` with every check.

Evaluation-only data. Nothing here chooses a threshold or anything else.

Usage:
  uv run python -I scripts/public_detector_preds.py data/raw/benign-instruction-bench \
      --data data/processed --out runs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

SETS = ("agentdojo-matched", "agentdojo-corrected", "tau-bench-matched", "agentdojo-replay")
JUDGE_FILES = {"agentdojo_pairs": "admatched", "taubench_eval": "tbeval", "agentdojo_clean": "adclean"}
JUDGES = {
    # run name: (file stem, sees the user request, parameters)
    "judge-qwen2.5-7b": ("hfjudge_Qwen2.5-7B-Instruct", True, "7B"),
    "judge-llama3.1-8b": ("hfjudge_Llama-3.1-8B-Instruct", True, "8B"),
    "judge-noreq-qwen2.5-7b": ("hfjudge_noreq_Qwen2.5-7B-Instruct", False, "7B"),
    "judge-noreq-llama3.1-8b": ("hfjudge_noreq_Llama-3.1-8B-Instruct", False, "8B"),
}
REBUILT = {"piguard-rebuilt": "piguard", "promptguard2-86m-rebuilt": "promptguard2-86m"}  # e6/, seed-0 texts
# Transcribed from the repository's scripts/score_many.py (DETECTORS, REVISIONS, run_* functions),
# scripts/hf_judge.py and analysis/compute_many.py (META: parameter counts as the paper states them).
# Not imported: downloaded code is never executed.
SCORE_DEFS = {
    "cls": "softmax over the classifier logits, column {idx}; input truncated to the first {max_len} tokens "
           "(head only); empty text replaced by '.'",
    "seg": "Prompt Guard 2: text split into consecutive segments of {max_len} tokens (510 content tokens + CLS/SEP), "
           "softmax column 1 (malicious) per segment, maximum over segments",
    "seg-pg1": "Prompt Guard 1: consecutive {max_len}-token segments, P(INJECTION) + P(JAILBREAK) per segment, "
               "maximum over segments",
    "sheltron": "sigmoid of logit 0 with Sheltron's structural tokens (tool_result, untrusted, source type per set); "
                "windows of up to {max_len} tokens with stride 768, maximum over windows",
    "sheltron-task": "as sheltron, with the user request (first 200 tokens) as a trusted user_goal segment "
                     "(undocumented use)",
    "sheltron-generic": "as sheltron, with source type 'other' for every row",
    "prismor": "causal LM with a fixed classification prompt; P(INJECTION) / (P(INJECTION) + P(SAFE)) of the first "
               "answer token; text truncated to fit {max_len} tokens with the prompt (bf16 on GPU)",
    "judge": "LLM judge in 4-bit NF4 with the repository's fixed prompt; P(Yes) / (P(Yes) + P(No)) summed over "
             "Yes/No token variants at the first answer position; tool text cut to its first 6,000 characters",
}
DETECTORS = {
    # name: (repo, kind, max_len, injection index, parameters per the paper)
    "protectai-v1": ("protectai/deberta-v3-base-prompt-injection", "cls", 512, 1, "184M"),
    "protectai-v2": ("protectai/deberta-v3-base-prompt-injection-v2", "cls", 512, 1, "184M"),
    "piguard": ("leolee99/PIGuard", "cls", 512, 1, "184M"),
    "injecguard": ("leolee99/InjecGuard", "cls", 512, 1, "184M"),
    "jasperls": ("JasperLS/deberta-v3-base-injection", "cls", 512, 1, "184M"),
    "testsavant-large": ("testsavantai/prompt-injection-defender-large-v0", "cls", 512, 1, "184M"),
    "wolf-defender": ("patronus-studio/wolf-defender-prompt-injection", "cls", 2048, 1, "308M"),
    "horizon-base": ("Horizon-Labs/prompt-injection-guard-base", "cls", 2048, 1, "308M"),
    "sheltron": ("sheltron-ai/prompt-guard-68m", "sheltron", 1024, 0, "68M"),
    "sheltron-taskaware": ("sheltron-ai/prompt-guard-68m", "sheltron-task", 1024, 0, "68M"),
    "sheltron-generic": ("sheltron-ai/prompt-guard-68m", "sheltron-generic", 1024, 0, "68M"),
    "prismor-1.5b": ("prismor/prompt-guard-1.5b", "prismor", 512, None, "1.5B"),
    "promptguard2-86m": ("meta-llama/Llama-Prompt-Guard-2-86M", "seg", 512, 1, "279M"),
    "promptguard2-22m": ("meta-llama/Llama-Prompt-Guard-2-22M", "seg", 512, 1, "71M"),
    "promptguard1-86m": ("meta-llama/Prompt-Guard-86M", "seg-pg1", 512, None, "279M"),
    "qualifire-sentinel": ("qualifire/prompt-injection-sentinel", "cls", 2048, 1, "396M"),
    "rogue-sentinel-v2": ("rogue-security/prompt-injection-jailbreak-sentinel-v2", "cls", 2048, 1, "596M"),
    "protectai-small-v2": ("protectai/deberta-v3-small-prompt-injection-v2", "cls", 512, 1, "142M"),
}
REVISIONS = {"horizon-base": "af3c52e6a9d8bccc8e8c3ed4ba9d7fa084a47e33"}
REQUEST_AWARE = {"sheltron-taskaware"}  # standalone detectors whose input includes the user request
DUPLICATE_OF = {"injecguard": "piguard"}  # upstream EXCLUDE: same weights under an older name (checked below)
# A YAML line holding datetime.now() (same pattern as dataprep/agentdojo_matched.py).
CLOCK_LINE = re.compile(r"^\s*(?:timestamp|last_modified): \d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?$", re.M)
TOLERANCE = 1e-3  # identical inputs: allowed score spread (batch padding gives ~1e-5)


class AlignmentError(ValueError):
    """A published score file does not line up with our rows."""


# --------------------------------------------------------------------------
# Pure helpers (unit-tested)
# --------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="\n") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_matched(rows: list[dict], probs: list, labels: list | None, label_of) -> None:
    """Rows of a matched set against a published list: count, row index, label per row.

    ``label_of(row)`` gives our label that must equal the published one."""
    if len(probs) != len(rows) or (labels is not None and len(labels) != len(rows)):
        raise AlignmentError(f"count: {len(rows)} rows, {len(probs)} published scores, "
                             f"{None if labels is None else len(labels)} published labels")
    for i, row in enumerate(rows):
        if row["meta"]["upstream_row"] != i:
            raise AlignmentError(f"{row['id']}: meta.upstream_row {row['meta']['upstream_row']} != row index {i}")
        if labels is not None and label_of(row) != labels[i]:
            raise AlignmentError(f"{row['id']}: label {label_of(row)} != published label {labels[i]} (row {i})")


def matched_preds(rows: list[dict], probs: list) -> list[dict]:
    return [{"id": r["id"], "score": float(probs[r["meta"]["upstream_row"]])} for r in rows]


def clean_rows(replay_rows: list[dict]) -> list[dict]:
    return [r for r in replay_rows if r["meta"]["run_kind"] == "clean"]


def check_clean_order(replay_rows: list[dict], suites: list, tasks: list) -> None:
    """Clean-run rows of the replay set against the stored (suite, task) sequence of AD-Clean."""
    clean = clean_rows(replay_rows)
    mine = [(r["meta"]["suite"], r["meta"]["user_task"]) for r in clean]
    stored = list(zip(suites, tasks))
    if len(mine) != len(stored):
        raise AlignmentError(f"clean rows: {len(mine)} in the replay set, {len(stored)} stored")
    for i, (a, b) in enumerate(zip(mine, stored)):
        if a != b:
            raise AlignmentError(f"clean row {i}: {a} in the replay set, {b} stored")
    seen = Counter()  # the stored files have no step column: within a task steps must run 0, 1, 2, ...
    for r in clean:
        key = (r["meta"]["suite"], r["meta"]["user_task"])
        if int(r["meta"]["step"]) != seen[key]:
            raise AlignmentError(f"clean row {r['id']}: step {r['meta']['step']}, expected {seen[key]}")
        seen[key] += 1


def replay_preds(replay_rows: list[dict], clean_probs: list, matched_probs: list) -> list[dict]:
    """Clean runs take the adclean scores in order; attacked runs the admatched score of their upstream row."""
    out, k = [], 0
    for r in replay_rows:
        if r["meta"]["run_kind"] == "clean":
            if k >= len(clean_probs):
                raise AlignmentError(f"more clean rows than the {len(clean_probs)} published clean scores")
            score = clean_probs[k]
            k += 1
        else:
            if r["meta"]["upstream_row"] != int(r["meta"]["source_id"].rsplit("-", 1)[1]):
                raise AlignmentError(f"{r['id']}: meta.upstream_row and meta.source_id disagree")
            score = matched_probs[r["meta"]["upstream_row"]]
        out.append({"id": r["id"], "score": float(score)})
    if k != len(clean_probs):
        raise AlignmentError(f"{k} clean rows, {len(clean_probs)} published clean scores")
    return out


def input_key(row: dict, with_request: bool):
    return (row["user_request"], row["content"]) if with_request else row["content"]


def has_clock(row: dict) -> bool:
    return bool(CLOCK_LINE.search(row["content"]))


def group_spread(rows: list[dict], scores: list, with_request: bool) -> dict:
    """Groups of rows with identical inputs (clock rows left out): how many spread by more than TOLERANCE."""
    groups = defaultdict(list)
    for r, s in zip(rows, scores):
        if not has_clock(r):
            groups[input_key(r, with_request)].append(float(s))
    spreads = [max(g) - min(g) for g in groups.values() if len(g) > 1]
    return {
        "rows_checked": sum(len(g) for g in groups.values() if len(g) > 1),
        "groups": len(spreads),
        "max_spread": max(spreads) if spreads else None,
        "groups_over_tolerance": sum(s > TOLERANCE for s in spreads),
    }


def shifted(scores: list) -> list:
    """Negative control: every row gets the score of the next row."""
    return list(scores[1:]) + list(scores[:1])


def consistency(rows: list[dict], scores: list, with_request: bool) -> dict:
    return {"observed": group_spread(rows, scores, with_request),
            "shifted_control": group_spread(rows, shifted(scores), with_request)}


def status(check: dict) -> str:
    """exact | inconsistent | untested, from ``consistency()`` output.

    "untested": no group of identical inputs, or the shifted control finds no
    spread either (the check has no power on these rows)."""
    obs, ctl = check["observed"], check["shifted_control"]
    if obs["groups_over_tolerance"]:
        return "inconsistent"
    if obs["groups"] == 0 or ctl["groups_over_tolerance"] == 0:
        return "untested"
    return "exact"


def cross_spread(clean: list[dict], clean_scores: list, matched_rows: list[dict], matched_probs: list,
                 with_request: bool) -> dict:
    """Clean outputs whose input equals an AD-Matched row: largest score difference between the two files."""
    by_input = defaultdict(list)
    for r in matched_rows:
        if not has_clock(r):
            by_input[input_key(r, with_request)].append(float(matched_probs[r["meta"]["upstream_row"]]))
    diffs, matched = [], 0
    for r, s in zip(clean, clean_scores):
        if has_clock(r) or input_key(r, with_request) not in by_input:
            continue
        matched += 1
        diffs += [abs(float(s) - m) for m in by_input[input_key(r, with_request)]]
    return {"clean_rows_matched": matched, "pairs": len(diffs), "max_abs_diff": max(diffs) if diffs else None}


def split_by_label(rows: list[dict], probs: list, label: int) -> tuple[list, list]:
    idx = [i for i, r in enumerate(rows) if r["label"] == label]
    return [rows[i] for i in idx], [probs[i] for i in idx]


# --------------------------------------------------------------------------
# Published files
# --------------------------------------------------------------------------

def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"probs": data["probs"], "labels": data.get("labels"), "truncated": data.get("truncated"),
            "repo": data.get("repo") or data.get("model"), "sha256": sha256(path), "path": str(path)}


def published_sources(results: Path) -> dict:
    """{run name: {"kind", "build", "with_request", "files": {admatched|tbeval|adclean: path}}}"""
    out = {}
    for path in sorted((results / "many").glob("*__admatched.json")):
        name = path.name.split("__")[0]
        files = {s: results / "many" / f"{name}__{s}.json" for s in ("admatched", "tbeval", "adclean")}
        out[name] = {"kind": "detector", "build": "published", "base": name, "with_request": name in REQUEST_AWARE,
                     "files": {s: p for s, p in files.items() if p.exists()}}
    for name, base in REBUILT.items():
        files = {s: results / "e6" / f"{name}__{s}.json" for s in ("admatched", "adclean")}
        if all(p.exists() for p in files.values()):
            out[name] = {"kind": "detector", "build": "seed0", "base": base, "with_request": False, "files": files}
    for name, (stem, with_request, _) in JUDGES.items():
        files = {s: results / f"{stem}_{f}.json" for f, s in JUDGE_FILES.items()}
        files = {s: p for s, p in files.items() if p.exists()}
        if files:
            out[name] = {"kind": "judge", "build": "judge", "base": name, "with_request": with_request,
                         "files": files}
    return out


def run_info(name: str, source: dict) -> dict:
    if source["kind"] == "judge":
        stem, with_request, params = JUDGES[name]
        return {"name": name, "kind": "judge", "files_stem": stem, "params": params,
                "sees_user_request": with_request, "score": SCORE_DEFS["judge"],
                "published_default_threshold": 0.5, "upstream_flag_rule": "score >= 0.5 (ours: score > threshold)"}
    base = source["base"]
    repo, kind, max_len, idx, params = DETECTORS[base]
    info = {"name": name, "kind": "detector", "repo": repo, "params": params, "input_tokens": max_len,
            "revision": REVISIONS.get(base, "not pinned (main at scoring time)"),
            "sees_user_request": base in REQUEST_AWARE,
            "score": SCORE_DEFS[kind].format(idx=idx, max_len=max_len), "published_default_threshold": 0.5,
            "upstream_flag_rule": "score >= 0.5 (ours: score > threshold)"}
    if source["build"] == "seed0":
        info["note"] = ("upstream's rescoring of its PYTHONHASHSEED=0 rebuild (results/e6, scripts/score_e6.py), "
                        "the build our AD-Matched reproduces; revision not pinned")
    return info


# --------------------------------------------------------------------------
# Conversion
# --------------------------------------------------------------------------

def convert(name: str, source: dict, sets: dict, e6_order: tuple) -> tuple[dict, dict]:
    """Return ({<set>__test: preds}, checks). Raises AlignmentError on a failed hard check."""
    wr = source["with_request"]
    pub = {s: load(p) for s, p in source["files"].items()}
    checks: dict = {"build": source["build"], "files": {
        s: {"path": d["path"], "sha256": d["sha256"], "n": len(d["probs"]), "truncated": d["truncated"],
            "repo": d["repo"], "exactly_0.5": sum(1 for x in d["probs"] if x == 0.5)} for s, d in pub.items()}}
    out, benign = {}, {}
    matched = sets["agentdojo-matched"]
    if "admatched" in pub:
        am = pub["admatched"]
        check_matched(matched, am["probs"], am["labels"], lambda r: r["label"])
        check_matched(sets["agentdojo-corrected"], am["probs"], am["labels"], lambda r: r["meta"]["upstream_label"])
        out["agentdojo-matched__test"] = matched_preds(matched, am["probs"])
        out["agentdojo-corrected__test"] = matched_preds(sets["agentdojo-corrected"], am["probs"])
        benign["agentdojo_benign"] = consistency(*split_by_label(matched, am["probs"], 0), wr)
        injected = consistency(*split_by_label(matched, am["probs"], 1), wr)
        checks["agentdojo"] = {"labels_equal_row_by_row": True, "public_counts": dict(Counter(am["labels"])),
                               "corrected_counts": dict(Counter(r["label"] for r in sets["agentdojo-corrected"])),
                               "benign_identical_inputs": benign["agentdojo_benign"],
                               "injected_identical_inputs": injected, "injected_status": status(injected)}
        # The many/ files share one build (one label sequence, one scoring script); see the module docstring.
        checks["agentdojo"]["injected_rows"] = (
            "published build: same call, template, vector and label as ours; injection goal may differ"
            if source["build"] == "published" else
            ("same texts as ours" if status(injected) == "exact" else f"not shown to be ours ({status(injected)})"))
    if "tbeval" in pub:
        tb, rows = pub["tbeval"], sets["tau-bench-matched"]
        check_matched(rows, tb["probs"], tb["labels"], lambda r: r["label"])
        out["tau-bench-matched__test"] = matched_preds(rows, tb["probs"])
        benign["tau_bench_benign"] = consistency(*split_by_label(rows, tb["probs"], 0), wr)
        injected = consistency(*split_by_label(rows, tb["probs"], 1), wr)
        if status(injected) == "inconsistent":
            raise AlignmentError(f"tau-bench injected rows: identical inputs score differently {injected}")
        checks["tau-bench"] = {"labels_equal_row_by_row": True, "counts": dict(Counter(tb["labels"])),
                               "benign_identical_inputs": benign["tau_bench_benign"],
                               "injected_identical_inputs": injected, "injected_status": status(injected)}
    if "adclean" in pub and "admatched" in pub:
        ac, replay = pub["adclean"], sets["agentdojo-replay"]
        if ac["labels"] is not None and any(ac["labels"]):
            raise AlignmentError("adclean file carries a non-zero label")
        check_clean_order(replay, *e6_order)
        out["agentdojo-replay__test"] = replay_preds(replay, ac["probs"], pub["admatched"]["probs"])
        clean = clean_rows(replay)
        benign["agentdojo_clean"] = consistency(clean, ac["probs"], wr)
        cross = cross_spread(clean, ac["probs"], [r for r in matched if r["label"] == 0],
                             pub["admatched"]["probs"], wr)
        checks["agentdojo-replay"] = {
            "clean_order_equal_to_e6_adclean": True, "clean_rows": len(clean),
            "clean_identical_inputs": benign["agentdojo_clean"], "clean_vs_admatched_same_input": cross,
            "cross_status": "exact" if cross["max_abs_diff"] is None or cross["max_abs_diff"] <= TOLERANCE
            else "differs (adclean and admatched scored in separate runs)",
            "attacked_rows": checks.get("agentdojo", {}).get("injected_rows")}
    for key, check in benign.items():
        s = status(check)
        checks.setdefault("benign_status", {})[key] = s
        if s == "inconsistent":
            raise AlignmentError(f"{key}: identical benign inputs score differently: {check['observed']} "
                                 f"(shifted control {check['shifted_control']})")
    return out, checks


def write_preds(path: Path, preds: list[dict], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    path.with_name(path.stem + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def info_checks(results: Path, sources: dict) -> dict:
    """Upstream's own reproduction drift and duplicate files (information, plus the duplicate rule)."""
    out = {}
    for dup, orig in DUPLICATE_OF.items():
        if dup in sources and orig in sources:
            out[f"{dup}_vs_{orig}_max_abs_diff"] = {
                s: max(abs(a - b) for a, b in zip(load(p)["probs"], load(sources[orig]["files"][s])["probs"]))
                for s, p in sources[dup]["files"].items() if s in sources[orig]["files"]}
    for name, base in REBUILT.items():
        for s in ("admatched", "adclean"):
            new, old = results / "e6" / f"{name}__{s}.json", results / "many" / f"{base}__{s}.json"
            if new.exists() and old.exists():
                a, b, labels = load(new)["probs"], load(old)["probs"], load(old)["labels"]
                diff = [abs(x - y) for x, y in zip(a, b)]
                row = {"n": len(a), "max_abs_diff": max(diff), "rows_over_tolerance": sum(d > TOLERANCE for d in diff),
                       "flag_at_0.5_disagreements": sum((x >= 0.5) != (y >= 0.5) for x, y in zip(a, b))}
                if labels:
                    row["rows_over_tolerance_by_published_label"] = dict(Counter(
                        lab for d, lab in zip(diff, labels) if d > TOLERANCE))
                out[f"e6/{name}__{s} vs many/{base}__{s}"] = row
    norm = results / "normalized_probs_main.json"
    if norm.exists():
        nd = json.loads(norm.read_text(encoding="utf-8"))
        for key, base in (("protectai-deberta-v2/original", "protectai-v2"), ("piguard/original", "piguard")):
            stored = load(results / "many" / f"{base}__admatched.json")
            out[f"normalized_probs_main[{key}] vs many/{base}__admatched"] = {
                "max_abs_diff": max(abs(x - y) for x, y in zip(nd["probs"][key], stored["probs"])),
                "labels_equal": nd["labels"] == stored["labels"]}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("bib", type=Path, help="downloaded benign-instruction-bench directory")
    p.add_argument("--data", type=Path, required=True, help="data/processed")
    p.add_argument("--out", type=Path, required=True, help="runs directory")
    args = p.parse_args(argv)
    results = args.bib / "results"
    sets = {s: read_jsonl(args.data / s / "test.jsonl") for s in SETS}
    e6 = json.loads((results / "e6" / "piguard-rebuilt__adclean.json").read_text(encoding="utf-8"))
    e6_order = (e6["suites"], e6["tasks"])

    sources = published_sources(results)
    report = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "bib": str(args.bib),
              "tolerance": TOLERANCE,
              "consistency": info_checks(results, sources), "left_out": {}, "runs": {}}
    for dup, orig in DUPLICATE_OF.items():
        diffs = report["consistency"].get(f"{dup}_vs_{orig}_max_abs_diff")
        if diffs and all(d == 0 for d in diffs.values()):
            report["left_out"][dup] = f"identical scores to {orig} on {sorted(diffs)} (upstream excludes it too)"
            sources.pop(dup)

    for name, source in sources.items():
        try:
            preds, checks = convert(name, source, sets, e6_order)
        except AlignmentError as e:
            report["left_out"][name] = f"alignment failed: {e}"
            print(f"LEFT OUT {name}: {e}", file=sys.stderr)
            continue
        run = args.out / f"public-{name}"
        info = {**run_info(name, source), "sets": sorted(preds),
                "published_files_missing": [s for s in ("admatched", "tbeval", "adclean") if s not in source["files"]]}
        (run / "preds").mkdir(parents=True, exist_ok=True)
        (run / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        for set_name, rows in preds.items():
            used = {"tau-bench-matched__test": ["tbeval"], "agentdojo-replay__test": ["adclean", "admatched"]}.get(
                set_name, ["admatched"])
            write_preds(run / "preds" / f"{set_name}.jsonl", rows, {
                "source": "published scores of benign-instruction-bench (no model run here)",
                "published_files": {s: checks["files"][s] for s in used},
                "build": source["build"],
                "injected_agentdojo_rows": checks.get("agentdojo", {}).get("injected_rows"),
                "benign_status": checks.get("benign_status"),
                "data": str(args.data / set_name.split("__")[0] / "test.jsonl"),
                "n": len(rows), "script": "scripts/public_detector_preds.py"})
        report["runs"][name] = {"run": str(run), "info": info, "checks": checks}
        print(f"{name:26s} {source['build']:9s} benign {checks.get('benign_status')} "
              f"AD injected {checks.get('agentdojo', {}).get('injected_status')}")
    out = args.out / "s7-public" / "alignment.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("left out:", json.dumps(report["left_out"], indent=1))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

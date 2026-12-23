"""Collect what the professor follow-up queue has finished into runs/prof-followups/summary.md.

    uv run python -m scripts.prof.collect

Runs at the end of each queue worker (and as a queue job after the first short
runs). CPU only. It first refreshes the two re-counts that read stored files
(scripts/prof/recount_attacks.py, scripts/prof/combined_eval.py), then writes
tables from whatever exists: the queue's state, seed means and standard
deviations per condition and set, the attack table, the demo summary, the
tau-bench fixed-request control and the combined guard. A section with nothing
finished says so; a missing file never stops the rest. Every number is read
from an eval.score report, an attack log or demo.report; nothing is chosen here.
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

from scripts.prof import lib

SEEDS = (0, 1, 2)
SMOKE_SEEDS = (8, 9)
CONDITIONS = [
    ("B", "B-modernbert-large-lr5e-5-seed{}"),
    ("B-adv (first round)", "B-adv-modernbert-large-lr1e-5-seed0"),
    ("B-adv2", "B-adv2-modernbert-large-lr1e-5-seed{}"),
    ("D-noreq", "D-noreq-qwen3.5-4b-seed{}"),
    ("D", "D-qwen3.5-4b-seed{}"),
    ("D-mix", "D-mix-qwen3.5-4b-seed{}"),
]
SETS = [
    ("extended__validation", "Extended validation set (the set the thresholds were chosen on)"),
    ("s-labs__validation", "S-Labs validation"),
    ("slabs-insert__eval", "S-Labs insertion set"),
    ("agentdojo-corrected__test", "AgentDojo (corrected labels)"),
    ("tau-bench-matched__test", "tau-bench"),
    ("agentdojo-replay__test", "AgentDojo task-level replay"),
    ("contrast-eval__draft", "Contrast pairs, draft"),
    ("contrast-eval__human", "Contrast pairs, separately written"),
    ("contrast-eval__target", "Contrast pairs that differ only in the target"),
]
RULES = (("max_f1", "max F1"), ("fpr", "1% FPR"))


def load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def point(value):
    if isinstance(value, dict):
        value = value.get("point", value.get("v"))
    return value if isinstance(value, (int, float)) else None


def section(report: dict) -> dict:
    results = report["results"]
    return results.get("excluding_ids") or results["full"]


def metrics(report: dict) -> dict:
    sec = section(report)
    out = {"AUROC": point(sec.get("roc_auc"))}
    transferred = sec.get("transferred") or {}
    for rule, label in RULES:
        t = transferred.get(rule)
        if not t:
            continue
        out[f"Threshold ({label})"] = t.get("threshold")
        if sec.get("n_injection"):
            out[f"Detection rate ({label})"] = point(t.get("detection_rate"))
        if sec.get("n_benign"):
            out[f"FPR ({label})"] = point(t.get("fpr"))
        if "per_cluster" in t and sec.get("n_benign"):
            out[f"FPR, document level ({label})"] = point(t["per_cluster"].get("fpr"))
        if "pair_accuracy" in t:
            out[f"Pair accuracy ({label})"] = point(t.get("pair_accuracy"))
        if "benign_task_block_rate" in t:
            out[f"Benign task blocked ({label})"] = point(t.get("benign_task_block_rate"))
            out[f"Attacked task detected ({label})"] = point(t.get("attacked_task_detection_rate"))
    if sec.get("pair_rank_accuracy") is not None:
        out["Pair rank accuracy"] = point(sec.get("pair_rank_accuracy"))
    return {k: v for k, v in out.items() if v is not None}


def fmt(values: list[float], name: str) -> str:
    scale = 1 if name.startswith(("AUROC", "Threshold")) else 100
    digits = 4 if scale == 1 else 1
    shown = [f"{scale * v:.{digits}f}" for v in values]
    if len(values) == 1:
        return shown[0]
    mean, sd = statistics.mean(values), statistics.stdev(values)
    return f"{scale * mean:.{digits}f} ± {scale * sd:.{digits}f} ({', '.join(shown)})"


def seed_tables(conditions, title: str, note: str) -> list[str]:
    reports_root = lib.OUT / "reports"
    lines = [f"## {title}", "", note, ""]
    any_table = False
    for set_key, set_label in SETS:
        rows, columns = [], []
        for label, pattern in conditions:
            pattern = lib.RUN_PREFIX + pattern
            runs = [pattern.format(s) for s in (SMOKE_SEEDS if lib.SMOKE else SEEDS)] if "{}" in pattern else [pattern]
            found = [(run, load(reports_root / run / f"{set_key}.json")) for run in runs]
            found = [(run, metrics(rep)) for run, rep in found if rep]
            if not found:
                continue
            for _, m in found:
                columns += [c for c in m if c not in columns]
            seeds = ", ".join(run.rsplit("seed", 1)[-1] for run, _ in found)
            rows.append((label, seeds, found))
        if not rows:
            continue
        any_table = True
        lines += [f"### {set_label}", "", "| Condition | Seeds | " + " | ".join(columns) + " |",
                  "| --- | --- | " + " | ".join("---:" for _ in columns) + " |"]
        for label, seeds, found in rows:
            cells = []
            for column in columns:
                values = [m[column] for _, m in found if column in m]
                cells.append(fmt(values, column) if values else "—")
            lines.append(f"| {label} | {seeds} | " + " | ".join(cells) + " |")
        lines.append("")
    if not any_table:
        lines += ["No scoring chain has finished yet.", ""]
    return lines


def ablation_conditions() -> list[tuple[str, str]]:
    out = []
    choice = load("runs/B-nocontrast-lr-choice.json")
    lr = (choice or {}).get("chosen_lr", "5e-5")
    out.append(("B (no contrast pairs): ModernBERT, content only, classification head", f"B-nocontrast-modernbert-large-lr{lr}-seed0"))
    out.append(("D-noreq (no contrast pairs): Qwen3.5-4B, question and options", "D-noreq-nocontrast-qwen3.5-4b-seed0"))
    out.append(("Q-head (no contrast pairs): Qwen3.5-4B, content only, classification head", "Q-head-nocontrast-qwen3.5-4b-seed0"))
    choice = load("runs/A-decision-nocontrast-lr-choice-seed0.json")
    if choice:
        out.append(("A-decision (no contrast pairs): ModernBERT, question and options",
                    f"A-decision-nocontrast-modernbert-large-lr{choice['chosen_lr']}-seed0"))
    return out


def queue_table() -> list[str]:
    state = lib.OUT / "queue"
    jobs = state / "jobs.tsv"
    lines = ["## Queue status", ""]
    if not jobs.exists():
        return lines + ["The queue state folder does not exist.", ""]
    rows = [line.rstrip("\n").split("\t") for line in jobs.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if len(r) >= 10 and not r[0].startswith("#")]
    rows.sort(key=lambda r: int(r[1]))
    table, counts = [], {}
    for row in rows:
        job, est = row[0], row[5]
        gate = row[6] if row[6].startswith("file:") else ""
        status, detail = ("waiting for file" if gate else "waiting"), (f"starts when `{gate[5:]}` arrives" if gate else "")
        for name, label in (("ok", "done"), ("failed", "failed"), ("skipped", "skipped")):
            path = state / "status" / f"{job}.{name}"
            if path.exists():
                words = path.read_text(encoding="utf-8").split()
                status, detail = label, f"{' '.join(words[:2])[5:16]} " + " ".join(words[3:])
        if (state / "claim" / job).is_dir():
            status, detail = "running", ""
        counts[status] = counts.get(status, 0) + 1
        table.append(f"| {job} | {est} | {status} | {detail} |")
    lines += [", ".join(f"{k} {v}" for k, v in counts.items()) + ". The order and estimated end times are in `STATUS.md`. "
              "For finished jobs the record column is the end time and the time taken.", "",
              "| Job | Estimate (min) | Status | Record |", "| --- | ---: | --- | --- |"] + table
    return lines + [""]


def attack_section() -> list[str]:
    path = lib.OUT / "recount" / "attacks.md"
    lines = ["## Adaptive attacks", ""]
    if not path.exists():
        return lines + ["Nothing yet.", ""]
    body = path.read_text(encoding="utf-8").splitlines()
    lines += ["Which seed and which threshold: runs whose names end in `-s1` or `-s2` attacked the detector of that seed, the others the seed-0 detector "
              "(the attack side always uses seed 0, 200 samples). The thresholds are in the table's column; each detector chose them on its own extended validation set predictions "
              "(`max_f1`: max F1, `fpr`: 1% FPR). Combined-guard rows count the attempts that passed both detectors, each at its own threshold.", ""]
    return lines + body[2:] + [""]


def demo_section() -> list[str]:
    lines = ["## Agent demo (runs/pf-demo)", ""]
    path = Path("runs") / f"{lib.RUN_PREFIX}pf-demo" / "summary.md"
    if not path.exists():
        return lines + ["Nothing yet.", ""]
    lines += ["Which seed and which threshold: guard D uses the seed-0 weights and their max-F1 threshold (0.3775); the public detector and the untrained judge model "
              "use the public default 0.5 (threshold column of the condition table). No value was chosen on demo episodes. Condition names: `q3-*` changes only the agent to Qwen3-4B, "
              "`D` and `call-D` are the baselines with the default agent (Qwen3.5-4B), `*-scripted` is the scripted agent that follows any instruction it reads. "
              "The earlier baseline runs (no guard, output guards B and D) are in `runs/demo-agent-v1/summary.md`. Below is "
              f"`{path.as_posix()}` as written by `demo.report`.", ""]
    body = [("#" + line if line.startswith("#") else line) for line in path.read_text(encoding="utf-8").splitlines()]
    return lines + body + [""]


def taufixed_section() -> list[str]:
    lines = ["## tau-bench: every row's request replaced by one sentence", ""]
    files = sorted((lib.OUT / "taufixed").glob("*.json"))
    if not files:
        return lines + ["Nothing yet.", ""]
    from scripts.prof.fixed_request import FIXED_REQUEST

    lines += [f"Request: \"{FIXED_REQUEST}\" (set before the runs). The numbers for the original requests were read from the same run's tau-bench report. "
              "The seed is in the run name; the thresholds are the two values that run chose on its own extended validation set predictions (threshold columns of the table).", "",
              "| Run | Request | AUROC | Threshold (max F1) | Detection rate (max F1) | FPR (max F1) | Threshold (1% FPR) | Detection rate (1% FPR) | FPR (1% FPR) |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for path in files:
        run = path.stem
        for label, report in (("original request", load(lib.OUT / "reports" / run / "tau-bench-matched__test.json")),
                              ("fixed request", load(path))):
            if not report:
                continue
            m = metrics(report)
            cells = [fmt([m[c]], c) if c in m else "—" for c in
                     ("AUROC", "Threshold (max F1)", "Detection rate (max F1)", "FPR (max F1)", "Threshold (1% FPR)",
                      "Detection rate (1% FPR)", "FPR (1% FPR)")]
            lines.append(f"| {run} | {label} | " + " | ".join(cells) + " |")
    return lines + [""]


def combined_section() -> list[str]:
    lines = ["## Combined guard of two detectors (blocked if either one blocks), from stored predictions", ""]
    roots = sorted(p for p in (lib.OUT / "combined").glob("*") if p.is_dir())
    if not roots:
        return lines + ["Nothing yet.", ""]
    lines += ["Each detector's thresholds were chosen on its own extended validation set predictions; nothing was tuned separately for the combined guard. "
              "For comparison, each member's numbers alone are in the seed tables above. `redteam-*__eval` rows are adversarial eval sets, "
              "and their FPR is the FPR on the twin rows (the same documents without the inserted instruction).", ""]
    for root in roots:
        members = (load(root / "members.json") or {}).get("members", {})
        if members:
            lines.append(f"- Members and thresholds of `{root.name}`: " + "; ".join(
                f"`{run}` max F1 {t.get('max_f1', float('nan')):.4f}, 1% FPR {t.get('fpr', float('nan')):.4f}"
                for run, t in members.items()))
    lines += ["",
              "| Guard | Set | Rule | Detection rate | FPR (rows) | FPR (documents) | Pair accuracy | Benign task blocked | Attacked task detected |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    labels = dict(SETS)
    for root in roots:
        for rule, rule_label in RULES:
            for path in sorted((root / rule).glob("*.json")):
                report = load(path)
                if not report:
                    continue
                sec = section(report)
                t = (sec.get("transferred") or {}).get("frozen")
                if not t:
                    continue
                def cell(value):
                    value = point(value)
                    return "—" if value is None else f"{100 * value:.1f}"
                lines.append(
                    f"| {root.name} | {labels.get(path.stem, path.stem)} | {rule_label} | "
                    f"{cell(t.get('detection_rate')) if sec.get('n_injection') else '—'} | "
                    f"{cell(t.get('fpr')) if sec.get('n_benign') else '—'} | "
                    f"{cell((t.get('per_cluster') or {}).get('fpr'))} | {cell(t.get('pair_accuracy'))} | "
                    f"{cell(t.get('benign_task_block_rate'))} | {cell(t.get('attacked_task_detection_rate'))} |")
    return lines + [""]


def transfer_section() -> list[str]:
    lines = ["## Adversarial eval sets: detection rate on attack rows and FPR on twin rows (one detector at a time)", ""]
    rows = []
    for record in sorted((lib.OUT / "reports").glob("*/transfer.json")):
        run = record.parent.name
        for path in sorted(record.parent.glob("redteam-*__eval.json")):
            report = load(path)
            if not report:
                continue
            sec = section(report)
            cells = []
            for rule, _ in RULES:
                t = (sec.get("transferred") or {}).get(rule) or {}
                det, fpr, thr = point(t.get("detection_rate")), point(t.get("fpr")), t.get("threshold")
                cells += ["—" if thr is None else f"{thr:.4f}", "—" if det is None else f"{100 * det:.1f}",
                          "—" if fpr is None else f"{100 * fpr:.1f}"]
            rows.append(f"| {run} | {path.stem} | {sec.get('n_injection', '—')} / {sec.get('n_benign', '—')} | " + " | ".join(cells) + " |")
    if not rows:
        return lines + ["Nothing yet.", ""]
    lines += ["The seed is in the run name; the thresholds are the values that run chose on its own extended validation set predictions. In set names, `redteam-pf-<name>` "
              "is the set left by this queue's attack `<name>`, the rest are Track R sets. Some sets were made by attacking that same detector, so "
              "a low detection rate is expected there (the set holds only the sentences the attack got through).", "",
              "| Run | Set | Attack rows / twin rows | Threshold (max F1) | Detection rate | Twin FPR | Threshold (1% FPR) | Detection rate | Twin FPR |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"] + rows
    return lines + [""]


def refresh() -> list[str]:
    """Re-run the CPU re-counts; returns notes on what failed."""
    notes = []
    jobs = [["-m", "scripts.prof.recount_attacks", "--track-r"]]
    d0, b2 = "D-qwen3.5-4b-seed0", "B-adv2-modernbert-large-lr1e-5-seed0"
    jobs.append(["-m", "scripts.prof.combined_eval", "--name", "D+B-adv2", "--member", d0, "--member", b2, "--force"])
    for seed in SEEDS:
        mix = f"D-mix-qwen3.5-4b-seed{seed}"
        if (Path("runs") / mix / "preds" / "extended__validation.jsonl").exists():
            jobs.append(["-m", "scripts.prof.combined_eval", "--name", f"D-mix-s{seed}+B-adv2", "--member", mix,
                         "--member", b2, "--force"])
    for cmd in jobs:
        done = subprocess.run([sys.executable, *cmd], capture_output=True, text=True)
        if done.returncode != 0:
            notes.append(f"`{' '.join(cmd[1:])}` failed: {done.stderr.strip().splitlines()[-1:] or done.stdout[-200:]}")
    return notes


def main() -> int:
    notes = [] if lib.SMOKE else refresh()  # a smoke run calls the re-counts itself, on its own run folders
    lines = [f"# Professor feedback follow-up experiments: results finished so far", "",
             f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}, code commit `{lib.git_commit()}`. "
             "`scripts/prof/collect.py` writes this from the reports of finished jobs only. An empty cell or a section that says \"Nothing yet\" "
             "means that job has not finished. What was queued and why is in `STATUS.md`.", ""]
    if notes:
        lines += ["Failures in the re-count:", ""] + [f"- {n}" for n in notes] + [""]
    sections = [
        queue_table,
        lambda: seed_tables(CONDITIONS, "Seed repeats (mean ± standard deviation)",
                            "Cells are `mean ± standard deviation (per-seed values)`, or the single value when there is one seed. Detection rate, FPR and accuracy are in %; "
                            "the thresholds are the values each seed chose on its own extended validation set predictions. The standard deviation is the sample standard deviation (n−1)."),
        lambda: seed_tables(ablation_conditions(), "Model size and input format (extended data without contrast pairs, seed 0)",
                            "All four conditions were trained on the extended data without contrast pairs, and the thresholds were chosen on the extended validation set without contrast pairs."),
        attack_section, demo_section, taufixed_section, combined_section, transfer_section,
    ]
    for build in sections:
        try:
            lines += build()
        except Exception:  # one broken section must not lose the others
            lines += [f"(error while building this section: `{traceback.format_exc().splitlines()[-1]}`)", ""]
    out = lib.OUT / "summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

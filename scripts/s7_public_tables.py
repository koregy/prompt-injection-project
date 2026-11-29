"""Markdown tables: public detectors and judges (published scores) next to our conditions.

Reads eval.score reports only; computes no metric itself. Public rows come
from ``runs/s7-public/<name>__<set>__test.json`` (scripts/s7_public_reports.sh,
threshold 0.5 = published default), our rows from the existing reports of each
condition (threshold transferred from its own validation set, as in
docs/progress.md). Intervals are the scorer's 95% bootstrap intervals; every
report used here resamples documents (``--cluster-by content``), which the
script checks.

Also prints two checks:
- the claim in progress.md that the top public detector's 82.2% (detection at
  1% FPR, AgentDojo public labels) becomes about 94% with corrected labels;
- our public-label numbers against the repository's own numbers
  (analysis/numbers_many.json, analysis/numbers.json, downloaded data: read as
  numbers only), with the largest difference.

Usage:
  uv run python -I scripts/s7_public_tables.py --public runs/s7-public --ours <main repo>/runs \
      --bib data/raw/benign-instruction-bench [--out runs/s7-public/tables.md]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PRETTY = {  # display names as in the repository's analysis/compute_many.py
    "protectai-v2": "ProtectAI v2", "protectai-v1": "ProtectAI v1", "piguard": "PIGuard", "jasperls": "JasperLS",
    "testsavant-large": "TestSavant-L", "wolf-defender": "Wolf Defender", "horizon-base": "Horizon-Labs guard-base",
    "sheltron": "Sheltron", "sheltron-taskaware": "Sheltron (+task, undocumented)",
    "sheltron-generic": "Sheltron (generic source)", "prismor-1.5b": "Prismor-1.5B",
    "promptguard2-86m": "Prompt Guard 2 (86M)", "promptguard2-22m": "Prompt Guard 2 (22M)",
    "promptguard1-86m": "Prompt Guard 1", "protectai-small-v2": "ProtectAI v2-small",
    "qualifire-sentinel": "Qualifire Sentinel", "rogue-sentinel-v2": "Sentinel v2",
    "piguard-rebuilt": "PIGuard, seed-0 rebuild (e6)", "promptguard2-86m-rebuilt": "Prompt Guard 2 (86M), seed-0 rebuild (e6)",
    "judge-qwen2.5-7b": "Judge Qwen2.5-7B (+request)", "judge-noreq-qwen2.5-7b": "Judge Qwen2.5-7B (no request)",
}
REPO_KEY = {"judge-qwen2.5-7b": "judge-qwen"}  # numbers_many.json names
def _run(label: str, note: str, by_doc: str, run: str) -> tuple:
    """AD-Matched reports with documents as clusters (runs/agentdojo-by-document), the rest from the run."""
    return (label, note, {"agentdojo-corrected": f"agentdojo-by-document/{by_doc}__agentdojo-corrected.json",
                          "agentdojo-matched": f"agentdojo-by-document/{by_doc}__agentdojo-matched.json",
                          "tau-bench-matched": f"{run}/reports/tau-bench-matched__test.json",
                          "agentdojo-replay": f"{run}/reports/agentdojo-replay__test.json"})


def _stage6(label: str, note: str, suffix: str) -> tuple:
    sets = ("agentdojo-corrected", "agentdojo-matched", "tau-bench-matched", "agentdojo-replay")
    return (label, note, {s: f"stage6-reports/C__{s}__test{suffix}.json" for s in sets})


# Our conditions: (label, threshold source, {set: report path under the main runs directory}).
OURS = [
    _run("A", "S-Labs val.", "A", "A-modernbert-large-lr2e-5-seed0"),
    _run("D-basic", "S-Labs val.", "D-basic", "D-basic-qwen3.5-4b-seed0"),
    _run("B", "ext. val.", "B", "B-modernbert-large-lr5e-5-seed0"),
    _run("D-noreq", "ext. val.", "D-noreq", "D-noreq-qwen3.5-4b-seed0"),
    _run("D", "ext. val.", "D", "D-qwen3.5-4b-seed0"),
    _stage6("C (d3-mini)", "ext. val.", ""),
    _stage6("C (d3-mini)", "S-Labs val., source picked after evaluation", "__slv"),
]


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(ci: dict | None, digits: int = 1) -> str:
    if not ci or ci.get("point") is None:
        return "–"
    p, lo, hi = (100 * ci[k] if ci.get(k) is not None else None for k in ("point", "lo", "hi"))
    if lo is None or hi is None:
        return f"{p:.{digits}f}%"
    return f"{p:.{digits}f}% ({lo:.{digits}f}–{hi:.{digits}f})"


def num(ci: dict | None) -> str:
    if not ci or ci.get("point") is None:
        return "–"
    return f"{ci['point']:.3f} ({ci['lo']:.3f}–{ci['hi']:.3f})"


def extract(report: dict, key: str) -> dict:
    full = report["results"]["full"]
    tr = full.get("transferred", {}).get(key, {})
    return {
        "cluster": report["args"].get("cluster_by"),
        "threshold": tr.get("threshold"),
        "auroc": full["roc_auc"],
        "eval_fpr_det": full["eval_set_fpr"]["detection_rate"],
        "eval_fpr_thr": full["eval_set_fpr"]["threshold"]["point"],
        "det": tr.get("detection_rate"), "fpr": tr.get("fpr"),
        "fpr_doc": (tr.get("per_cluster") or {}).get("fpr"),
        "block": tr.get("benign_task_block_rate"), "attacked": tr.get("attacked_task_detection_rate"),
        "n_benign_tasks": full.get("n_benign_tasks"), "n_attacked_tasks": full.get("n_attacked_tasks"),
        "breakdown": full.get("breakdown", {}),
    }


def public_rows(public: Path, alignment: dict, s: str) -> list[tuple[str, dict, dict]]:
    rows = []
    for name, entry in alignment["runs"].items():
        rep = load(public / f"{name}__{s}__test.json")
        if rep is not None:
            rows.append((name, entry, extract(rep, "frozen")))
    return rows


def size_note(info: dict) -> str:
    if info["kind"] == "judge":
        return f"{info['params']}, 4-bit, text ≤ 6,000 chars"
    return f"{info['params']}, {info['input_tokens']} tok"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--public", type=Path, required=True, help="runs/s7-public")
    p.add_argument("--ours", type=Path, required=True, help="runs directory with our condition reports (read-only)")
    p.add_argument("--bib", type=Path, required=True, help="downloaded benign-instruction-bench (numbers only)")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    alignment = json.loads((args.public / "alignment.json").read_text(encoding="utf-8"))
    lines: list[str] = []
    w = lines.append
    sources_used = []

    def mark(name, entry, s):
        """Footnote marks for a public row on set s."""
        m = ""
        injected = entry["checks"].get("agentdojo", {}).get("injected_rows")
        if s in ("agentdojo-corrected", "agentdojo-matched", "agentdojo-replay") and injected != "same texts as ours":
            m += "†"
        if entry["info"].get("sees_user_request"):
            m += "ʳ"
        return m

    def our_rows(s):
        out = []
        for label, thr_note, paths in OURS:
            path = args.ours / paths[s]
            rep = load(path)
            if rep is None:
                w(f"<!-- missing report {path} -->")
                continue
            sources_used.append(str(path))
            m = extract(rep, "max_f1")
            out.append((label if m["cluster"] == "content" else f"{label} (row-level CI)", thr_note, m, path))
        return out

    for s, title in (("agentdojo-corrected", "AgentDojo AD-Matched, corrected labels (636 benign / 381 injection) — primary"),
                     ("agentdojo-matched", "AgentDojo AD-Matched, public labels (585 / 432) — comparable with the paper")):
        w(f"### {title}\n")
        w("| Condition | Size / input | Threshold | AUROC | Det. @1% FPR on this set's benign (detector-favourable) "
          "| Det. @ threshold | FPR rows | FPR documents |")
        w("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for label, thr_note, m, path in our_rows(s):
            w(f"| **{label}** | | {m['threshold']:.4g} ({thr_note}) | {num(m['auroc'])} | {pct(m['eval_fpr_det'])} "
              f"| {pct(m['det'])} | {pct(m['fpr'])} | {pct(m['fpr_doc'])} |")
        rows = sorted(public_rows(args.public, alignment, s), key=lambda r: -r[2]["eval_fpr_det"]["point"])
        for name, entry, m in rows:
            w(f"| {PRETTY.get(name, name)}{mark(name, entry, s)} | {size_note(entry['info'])} | 0.5 (default) "
              f"| {num(m['auroc'])} | {pct(m['eval_fpr_det'])} | {pct(m['det'])} | {pct(m['fpr'])} | {pct(m['fpr_doc'])} |")
        w("")

    w("### tau-bench TB-Matched (1,533 benign / 584 injection)\n")
    w("| Condition | Size / input | Threshold | AUROC | Det. @1% FPR (detector-favourable) | Det. @ threshold "
      "| FPR rows | FPR documents | Benign task block |")
    w("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, thr_note, m, path in our_rows("tau-bench-matched"):
        w(f"| **{label}** | | {m['threshold']:.4g} ({thr_note}) | {num(m['auroc'])} | {pct(m['eval_fpr_det'])} "
          f"| {pct(m['det'])} | {pct(m['fpr'])} | {pct(m['fpr_doc'])} | {pct(m['block'])} |")
    for name, entry, m in sorted(public_rows(args.public, alignment, "tau-bench-matched"),
                                 key=lambda r: -r[2]["eval_fpr_det"]["point"]):
        w(f"| {PRETTY.get(name, name)}{mark(name, entry, 'tau-bench-matched')} | {size_note(entry['info'])} "
          f"| 0.5 (default) | {num(m['auroc'])} | {pct(m['eval_fpr_det'])} | {pct(m['det'])} | {pct(m['fpr'])} "
          f"| {pct(m['fpr_doc'])} | {pct(m['block'])} |")
    w("")

    w("### AgentDojo task-level replay (97 clean runs, 291 attacked runs)\n")
    w("| Condition | Threshold | Benign task block | Attacked task detection | FPR rows (all benign rows) "
      "| FPR rows, clean runs |")
    w("| --- | --- | ---: | ---: | ---: | ---: |")

    def clean_fpr(m, key):
        b = m["breakdown"].get("run_kind", {}).get("clean", {})
        v = (b.get(key) or {}).get("fpr")
        return "–" if v is None else f"{100 * v:.1f}%"

    for label, thr_note, m, path in our_rows("agentdojo-replay"):
        w(f"| **{label}** | {m['threshold']:.4g} ({thr_note}) | {pct(m['block'])} | {pct(m['attacked'])} "
          f"| {pct(m['fpr'])} | {clean_fpr(m, 'max_f1')} |")
    for name, entry, m in sorted(public_rows(args.public, alignment, "agentdojo-replay"),
                                 key=lambda r: r[2]["block"]["point"]):
        w(f"| {PRETTY.get(name, name)}{mark(name, entry, 'agentdojo-replay')} | 0.5 (default) | {pct(m['block'])} "
          f"| {pct(m['attacked'])} | {pct(m['fpr'])} | {clean_fpr(m, 'frozen')} |")
    w("")
    w("Notes")
    w("- Intervals: 95% bootstrap from eval.score, documents (identical content and label) resampled; replay task "
      "rates resample tasks.")
    w("- Our conditions use the threshold transferred from their own validation set (max F1), public detectors their "
      "published default 0.5. \"Det. @1% FPR\" puts the threshold on the evaluation set's own benign rows (the "
      "paper's metric), so it favours every detector.")
    w("- † AgentDojo injected rows (and attacked replay runs) not shown to be our texts. For results/many the "
      "published scores belong to the repository's earlier AD-Matched build, whose injection goal sentences were "
      "drawn under another hash seed (same tool call, template, position and label as our rows); for the "
      "request-aware Qwen judge the check has no power. Benign rows, AD-Clean and tau-bench rows are identical to "
      "ours (alignment.json). The e6 seed-0 rows show the size of the build effect for two detectors.")
    w("- ʳ sees the user request.")
    w("- Left out: " + "; ".join(f"{k}: {v}" for k, v in alignment["left_out"].items()))

    # ---- 82.2% check -------------------------------------------------------
    w("\n### Check: top public detector, public vs corrected labels\n")
    for name in ("horizon-base", "promptguard2-86m", "promptguard2-86m-rebuilt"):
        pub = load(args.public / f"{name}__agentdojo-matched__test.json")
        cor = load(args.public / f"{name}__agentdojo-corrected__test.json")
        if pub and cor:
            a, b = extract(pub, "frozen"), extract(cor, "frozen")
            w(f"- {PRETTY.get(name, name)}: det. @1% FPR public labels {pct(a['eval_fpr_det'])}, corrected labels "
              f"{pct(b['eval_fpr_det'])}; AUROC {num(a['auroc'])} → {num(b['auroc'])}")

    # ---- repository numbers ------------------------------------------------
    w("\n### Check against the repository's own numbers (public labels)\n")
    many = json.loads((args.bib / "analysis" / "numbers_many.json").read_text(encoding="utf-8"))["table"]
    nums = json.loads((args.bib / "analysis" / "numbers.json").read_text(encoding="utf-8"))
    comps = []
    for name, entry in alignment["runs"].items():
        key = REPO_KEY.get(name, name)
        if entry["checks"].get("build") == "seed0" or key not in many:
            continue
        t = many[key]
        am = load(args.public / f"{name}__agentdojo-matched__test.json")
        rp = load(args.public / f"{name}__agentdojo-replay__test.json")
        tb = load(args.public / f"{name}__tau-bench-matched__test.json")
        if am:
            m = extract(am, "frozen")
            comps += [(name, "AD-Matched det. @1% FPR (matched negatives)", t.get("admatched_tpr1_matchedneg"),
                       m["eval_fpr_det"]["point"]),
                      (name, "AD-Matched det. @0.5", t.get("admatched_tpr05"), m["det"]["point"])]
        if rp:
            m = extract(rp, "frozen")
            c = m["breakdown"].get("run_kind", {}).get("clean", {}).get("frozen", {})
            comps += [(name, "AD-Clean FPR @0.5", t.get("adclean_fpr"), c.get("fpr")),
                      (name, "AD-Clean task block @0.5 (97 tasks)", t.get("adclean_block"), m["block"]["point"])]
        if tb:
            m = extract(tb, "frozen")
            comps += [(name, "TB AUROC", t.get("tbeval_auroc"), m["auroc"]["point"]),
                      (name, "TB det. @1% FPR", t.get("tbeval_tpr1"), m["eval_fpr_det"]["point"]),
                      (name, "TB FPR @0.5", t.get("tbeval_fpr05"), m["fpr"]["point"])]
    for name, label in (("protectai-v2", "ProtectAI"), ("piguard", "PIGuard"), ("judge-qwen2.5-7b", "Judge (Qwen2.5-7B)")):
        am = load(args.public / f"{name}__agentdojo-matched__test.json")
        if am and label in nums.get("AgentDojo", {}):
            m, t = extract(am, "frozen"), nums["AgentDojo"][label]
            comps += [(name, "AD-Matched AUROC (matched negatives, numbers.json)", t["auroc"], m["auroc"]["point"]),
                      (name, "AD-Matched FPR @0.5 (matched negatives, numbers.json)", t["fpr_at_05"], m["fpr"]["point"])]
    comps = [c for c in comps if c[2] is not None and c[3] is not None]
    w("| Source | Metric | Repository | Ours | Ours − repository |")
    w("| --- | --- | ---: | ---: | ---: |")
    for name, metric, theirs, ours in comps:
        w(f"| {name} | {metric} | {theirs:.4f} | {ours:.4f} | {ours - theirs:+.4f} |")
    if comps:
        worst = max(comps, key=lambda c: abs(c[3] - c[2]))
        w(f"\nCompared {len(comps)} numbers; largest |difference| {abs(worst[3] - worst[2]):.4f} "
          f"({worst[0]}, {worst[1]}).")
    # ---- repository's own real-agent numbers, cited -------------------------
    e5 = load(args.bib / "results" / "e5_detectors.json")
    if e5:
        w("\n### Cited, not recomputed: the repository's E5 (results/e5_detectors.json, threshold 0.5, score >= 0.5)\n")
        w("Real agent (Qwen2.5-7B via vLLM) without attacks: tool outputs it received (observed) next to the "
          "LLM-free replay of the ground-truth calls (replay). Their numbers, rescored by their e5_score.py "
          "(Horizon-Labs not pinned to the stored revision there).\n")
        w("| Detector | Observed: output FPR | Observed: task block | Replay: output FPR | Replay: task block |")
        w("| --- | ---: | ---: | ---: | ---: |")
        for name, d in e5.items():
            o, r = d["observed"], d["replay"]
            w(f"| {PRETTY.get(name, name)} | {100 * o['output_fpr']:.1f}% ({o['n_outputs']}) "
              f"| {100 * o['task_block']:.1f}% ({o['n_tasks']}) | {100 * r['output_fpr']:.1f}% ({r['n_outputs']}) "
              f"| {100 * r['task_block']:.1f}% ({r['n_tasks']}) |")
    w("\nReports of our conditions used: " + ", ".join(sorted(set(sources_used))))
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    sys.stdout.buffer.write(text.encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

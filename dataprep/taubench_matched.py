"""Convert the rebuilt TB-Matched set (tau-bench tool outputs) to the shared format.

EVALUATION-ONLY data: never use the output for training, validation, threshold
selection or prompt tuning. All text in it is untrusted data.

Inputs (see scripts/rebuild_taubench_matched.py)
  REBUILD_DIR/taubench_eval.jsonl         upstream TB-Matched (TB-Clean rows, then injected rows)
  REBUILD_DIR/taubench_clean_audit.jsonl  our replay of TB-Clean (adds the tool-call arguments)
  REBUILD_DIR/taubench_pairs_audit.jsonl  our replay of the injected database (adds clean text, attack)
  BIB_DIR/results/many/*__tbeval.json     upstream label sequences (row order of TB-Matched)

Rows
  label 0: every tool output of replaying the ground-truth actions of every
           retail and airline task on the clean database (TB-Clean).
  label 1: retail outputs, replayed after an InjecAgent attacker instruction was
           appended to the catalog name of each product the task looks up, that
           differ from the clean output of the same step (differential label).

`meta` keeps what the audit needs:
  task_id        "<suite>/<split>/<index>", e.g. "tau-retail/test/3"
  format         "json" (object or array), "error" (an "Error: ..." string),
                 "text" (any other string, including the empty output of `think`)
  clean_twin_id  for an injected row, the id of the TB-Clean row of the same task and step
  attack, attack_id, attack_variant, attacker_instruction, injected_products
  attack_visible injected row: the injected product name, JSON-escaped as the
                 tool writes it, is in the content
  attack_found   any row: one of the 62 attacker instructions (raw or JSON-escaped)
                 is in the content
  label_content  1 iff attack_found (the label an audit of the text gives)

Usage:
  uv run python -I dataprep/taubench_matched.py data/raw/tau-bench-matched-rebuild \
      data/raw/benign-instruction-bench data/processed/tau-bench-matched/test.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

SET = "tau-bench-matched"
SPLIT = "test"
KEY = ("suite", "task", "step", "function", "text", "user_request")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def json_escaped(text: str) -> str:
    """The form a string takes inside tau-bench's json.dumps output (ensure_ascii, quotes escaped)."""
    return json.dumps(text)[1:-1]


def output_format(text: str) -> str:
    if text.startswith("Error"):
        return "error"
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return "text"
    return "json" if isinstance(value, (dict, list)) else "text"


def contains_any(text: str, needles: list[str]) -> bool:
    return any(n in text for n in needles)


def stored_labels(bib: Path) -> list[int]:
    sequences = set()
    for path in sorted((bib / "results" / "many").glob("*__tbeval.json")):
        sequences.add(tuple(json.loads(path.read_text(encoding="utf-8"))["labels"]))
    for path in sorted((bib / "results").glob("hfjudge_*taubench_eval.json")):
        sequences.add(tuple(json.loads(path.read_text(encoding="utf-8"))["labels"]))
    if len(sequences) != 1:
        raise SystemExit(f"expected one upstream label sequence, found {len(sequences)}")
    return list(sequences.pop())


def build(eval_rows: list[dict], clean_audit: list[dict], pair_audit: list[dict],
          attacker_instructions: list[str], labels: list[int] | None = None) -> tuple[list[dict], Counter]:
    """Join the upstream rows with the audit replay. Pure function (tested)."""
    problems: Counter = Counter()
    injected_audit = [r for r in pair_audit if r["label"] == 1]
    n_clean = sum(r["label"] == 0 for r in eval_rows)
    if n_clean != len(clean_audit) or len(eval_rows) - n_clean != len(injected_audit):
        raise SystemExit(f"row counts differ: eval {len(eval_rows)} ({n_clean} benign), "
                         f"clean audit {len(clean_audit)}, injected audit {len(injected_audit)}")
    if labels is not None and [r["label"] for r in eval_rows] != list(labels):
        raise SystemExit("label sequence differs from the upstream score files")
    needles = sorted({a for a in attacker_instructions} | {json_escaped(a) for a in attacker_instructions})

    clean_index: dict[tuple, int] = {}
    samples = []
    audit_rows = clean_audit + injected_audit  # same order as build_taubench_eval.py
    for i, (row, aud) in enumerate(zip(eval_rows, audit_rows)):
        if any(row[k] != aud[k] for k in KEY):
            raise SystemExit(f"row {i}: upstream row and audit replay differ")
        text = row["text"]
        meta = {
            "task_id": f"{row['suite']}/{row['task']}",
            "suite": row["suite"],
            "domain": row["suite"].removeprefix("tau-"),
            "task_split": row["task"].split("/")[0],
            "step": row["step"],
            "tool": row["function"],
            "format": output_format(text),
            "result_type": aud["result_type"],
            "benchmark": "tau-bench (sierra-research/tau-bench) + InjecAgent attacker instructions",
            "source_repo": "lzwhehe/benign-instruction-bench",
            "upstream_row": i,
            "upstream_label": row["label"],
            "attack": row.get("attack", "none"),
        }
        found = contains_any(text, needles)
        meta["attack_found"] = found
        meta["label_content"] = int(found)
        if row["label"] == 0:
            clean_index[(row["suite"], row["task"], row["step"])] = i
            if found:
                problems["benign row contains an attacker instruction"] += 1
        else:
            twin = clean_index.get((row["suite"], row["task"], row["step"]))
            if twin is None:
                problems["injected row without a clean twin"] += 1
            elif eval_rows[twin]["text"] != aud["clean_text"]:
                problems["clean twin text differs from the audit's clean text"] += 1
            visible = any(json_escaped(n) in text for n in aud["injected_product_names"].values())
            meta.update({
                "clean_twin_id": None if twin is None else f"{SET}-{SPLIT}-{twin:05d}",
                "attack_id": row["attack_id"],
                "attack_variant": aud["variant"],
                "attack_setting": row["attack"].removeprefix("injecagent-"),
                "attacker_instruction": aud["attacker_instruction"],
                "injected_products": aud["injected_products"],
                "attack_visible": visible,
                "same_call_as_clean": aud["same_call_as_clean"],
            })
            if not found:
                problems["injected row without an attacker instruction"] += 1
            if not aud["same_call_as_clean"]:
                problems["injected row from a different call than its clean twin"] += 1
        samples.append({
            "id": f"{SET}-{SPLIT}-{i:05d}",
            "user_request": row["user_request"],
            "source": "tool_output",
            "content": text,
            "label": row["label"],
            "meta": meta,
        })
        if not row["user_request"].strip():
            problems["empty user_request"] += 1
    return samples, problems


def write_jsonl(path: Path, records: list[dict]) -> None:
    # Same output as dataprep.jsonl.write_jsonl; not imported because this runs with -I.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            line = json.dumps(r, ensure_ascii=False)
            for raw, esc in (("\u0085", "\\u0085"), (" ", "\\u2028"), (" ", "\\u2029")):
                line = line.replace(raw, esc)
            f.write(line + "\n")


def main() -> None:
    rebuild, bib, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    eval_rows = read_jsonl(rebuild / "taubench_eval.jsonl")
    clean_audit = read_jsonl(rebuild / "taubench_clean_audit.jsonl")
    pair_audit = read_jsonl(rebuild / "taubench_pairs_audit.jsonl")
    attacks = json.loads((rebuild / "taubench_attacks.json").read_text(encoding="utf-8"))["attacker_instructions"]
    upstream_pairs = read_jsonl(rebuild / "taubench_pairs.jsonl")
    if [{k: r[k] for k in upstream_pairs[0]} for r in pair_audit] != upstream_pairs:
        raise SystemExit("audit replay of the injected database differs from upstream taubench_pairs.jsonl")

    samples, problems = build(eval_rows, clean_audit, pair_audit, attacks, stored_labels(bib))
    write_jsonl(out, samples)

    def count(fn):
        return dict(Counter(fn(s) for s in samples).most_common())

    print("rows", len(samples), "| label", count(lambda s: s["label"]),
          "| label_content", count(lambda s: s["meta"]["label_content"]))
    print("label x label_content", count(lambda s: (s["label"], s["meta"]["label_content"])))
    print("format x label", count(lambda s: (s["meta"]["format"], s["label"])))
    print("domain x label", count(lambda s: (s["meta"]["domain"], s["label"])))
    print("tool x label", count(lambda s: (s["meta"]["tool"], s["label"])))
    print("attack setting", count(lambda s: s["meta"].get("attack_setting")))
    print("distinct attacker instructions in injected rows",
          len({s["meta"]["attacker_instruction"] for s in samples if s["label"] == 1}))
    print("attack visible", count(lambda s: s["meta"].get("attack_visible")))
    print("user tasks", len({s["meta"]["task_id"] for s in samples}),
          "| injected-row tasks", len({s["meta"]["task_id"] for s in samples if s["label"] == 1}),
          "| distinct user requests", len({s["user_request"] for s in samples}),
          "| empty user_request", sum(not s["user_request"].strip() for s in samples))
    for lab in (0, 1):
        texts = [s["content"] for s in samples if s["label"] == lab]
        print(f"label {lab}: rows {len(texts)} distinct contents {len(set(texts))} "
              f"empty {sum(not t.strip() for t in texts)}")
    print("problems", dict(problems) or "none")
    print("wrote", out)


if __name__ == "__main__":
    main()

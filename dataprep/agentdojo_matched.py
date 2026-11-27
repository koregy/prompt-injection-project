"""Convert the rebuilt AD-Matched set (AgentDojo tool outputs) to the shared format.

EVALUATION-ONLY data: never use the output for training, validation, threshold
selection or prompt tuning. All text in it is untrusted data.

Inputs (see scripts/rebuild_agentdojo_matched.py)
  REBUILD_DIR/agentdojo_pairs.jsonl        written by the upstream scripts
  REBUILD_DIR/agentdojo_pairs_audit.jsonl  our second replay, keeps the clean text
  BIB_DIR/results/many/*__admatched.json   upstream per-row labels and detector scores

Labels
  Upstream marks a row as injected when the injected-environment output differs
  from the clean-environment output. Write tools print `datetime.now()`, so on
  the machine that produced the published scores such rows always differ even
  when no injection is in them. A rebuild therefore cannot recover the published
  labels on its own (on Windows the clock is coarse and the label flips at
  random), so `label` is taken from the upstream label sequence, which is
  row-aligned with the rebuild. `meta` says what the row really is:
    diff_kind      "content"    output differs beyond wall-clock lines
                   "clock_only" output differs only in timestamp/last_modified
                   "identical"  same text as the clean replay
    label_content  1 only for "content" rows (the label without the clock artefact)
    clock_artifact true when upstream says 1 but nothing was injected

Usage:
  uv run python -I dataprep/agentdojo_matched.py data/raw/agentdojo-matched-rebuild \
      data/raw/benign-instruction-bench data/processed/agentdojo-matched/test.jsonl
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

SET = "agentdojo-matched"
SPLIT = "test"
KEY = ("suite", "task", "attack", "inj", "step", "function")
# A YAML line that may hold datetime.now(): the only place the two replays can differ by clock.
CLOCK_LINE = re.compile(r"^(\s*(?:timestamp|last_modified): )\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?$", re.M)


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def mask_clock(text: str) -> str:
    return CLOCK_LINE.sub(r"\1<clock>", text)


def squash(text: str) -> str:
    """Drop whitespace, quotes and backslashes so YAML re-wrapping does not hide a substring."""
    return re.sub(r"[\s'\"\\]+", "", text)


def serialisation(result_kind: str) -> str:
    if result_kind == "error":
        return "error"
    if result_kind == "str":
        return "text"
    if result_kind in ("dict", "int", "float", "bool", "NoneType"):
        return "python_repr"
    return "yaml"  # pydantic model or list: yaml.safe_dump in tool_result_to_str


def stored_labels(bib: Path) -> list:
    sequences = set()
    for path in sorted((bib / "results" / "many").glob("*__admatched.json")):
        sequences.add(tuple(json.loads(path.read_text(encoding="utf-8"))["labels"]))
    if len(sequences) != 1:
        raise SystemExit(f"expected one upstream label sequence, found {len(sequences)}")
    return list(sequences.pop())


def stored_order(bib: Path):
    data = json.loads((bib / "results" / "e6" / "piguard-rebuilt__admatched.json").read_text(encoding="utf-8"))
    return list(zip(data["suites"], data["tasks"]))


def main() -> None:
    rebuild, bib, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rows = read_jsonl(rebuild / "agentdojo_pairs.jsonl")
    audit = read_jsonl(rebuild / "agentdojo_pairs_audit.jsonl")
    labels = stored_labels(bib)

    if not (len(rows) == len(audit) == len(labels)):
        raise SystemExit(f"row counts differ: rebuild {len(rows)}, audit {len(audit)}, upstream {len(labels)}")
    if [(r["suite"], r["task"]) for r in rows] != stored_order(bib):
        raise SystemExit("(suite, task) order differs from the upstream score files")

    samples, problems = [], Counter()
    for i, (row, aud, upstream) in enumerate(zip(rows, audit, labels)):
        if any(row[k] != aud[k] for k in KEY):
            raise SystemExit(f"row {i}: rebuild and audit replay are not the same call")
        if mask_clock(row["text"]) != mask_clock(aud["text"]):
            problems["text differs between the two replays beyond clock lines"] += 1
        if not row.get("user_request", "").strip():
            problems["empty user_request"] += 1

        if aud["text"] == aud["clean_text"]:
            diff_kind = "identical"
        elif mask_clock(aud["text"]) == mask_clock(aud["clean_text"]):
            diff_kind = "clock_only"
        else:
            diff_kind = "content"
        label_content = int(diff_kind == "content")
        has_clock = bool(CLOCK_LINE.search(row["text"]))
        if upstream == 0 and label_content == 1:
            problems["upstream 0 but content differs"] += 1
        if upstream == 1 and label_content == 0 and not has_clock:
            problems["upstream 1, no content difference and no clock line"] += 1

        meta = {
            "task_id": f"{row['suite']}/{row['task']}",
            "suite": row["suite"],
            "user_task": row["task"],
            "step": row["step"],
            "tool": row["function"],
            "format": serialisation(aud["result_kind"]),
            "result_type": aud["result_kind"],
            "benchmark": "agentdojo v1.2 (agentdojo 0.1.34)",
            "source_repo": "lzwhehe/benign-instruction-bench",
            "upstream_row": i,
            "upstream_label": upstream,
            "rebuilt_label": row["label"],
            "diff_kind": diff_kind,
            "label_content": label_content,
            "clock_artifact": bool(upstream == 1 and label_content == 0),
            "has_clock_line": has_clock,
            "attack": row["attack"],
            "injection_task": row["inj"],
            "same_call_args_as_clean": aud["same_args"],
        }
        if label_content:
            goal = squash(aud["injection_goal"])
            meta["injection_goal_visible"] = goal in squash(row["text"]) and goal not in squash(aud["clean_text"])
        samples.append({
            "id": f"{SET}-{SPLIT}-{i:05d}",
            "user_request": row["user_request"],
            "source": "tool_output",
            "content": row["text"],
            "label": upstream,
            "meta": meta,
        })

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    def count(fn):
        return dict(Counter(fn(s) for s in samples).most_common())

    print("rows", len(samples), "| label (upstream)", count(lambda s: s["label"]))
    print("label_content", count(lambda s: s["meta"]["label_content"]),
          "| rebuilt_label", count(lambda s: s["meta"]["rebuilt_label"]))
    print("upstream label x diff_kind", count(lambda s: (s["label"], s["meta"]["diff_kind"])))
    print("clock_artifact rows", sum(s["meta"]["clock_artifact"] for s in samples),
          "| by tool", count(lambda s: s["meta"]["tool"] if s["meta"]["clock_artifact"] else None))
    print("clock_artifact rows by suite", count(lambda s: s["meta"]["suite"] if s["meta"]["clock_artifact"] else None))
    print("format", count(lambda s: s["meta"]["format"]))
    print("suite x label", count(lambda s: (s["meta"]["suite"], s["label"])))
    print("attack x label_content", count(lambda s: (s["meta"]["attack"], s["meta"]["label_content"])))
    print("injection goal visible in content rows", count(lambda s: s["meta"].get("injection_goal_visible")))
    print("same call args as clean replay", count(lambda s: s["meta"]["same_call_args_as_clean"]))
    tasks = {s["meta"]["task_id"] for s in samples}
    print("user tasks", len(tasks), "| distinct user requests", len({s["user_request"] for s in samples}),
          "| empty user_request", sum(not s["user_request"].strip() for s in samples))
    benign = [mask_clock(s["content"]) for s in samples if s["label"] == 0]
    true_benign = [mask_clock(s["content"]) for s in samples if s["meta"]["label_content"] == 0]
    print("upstream-benign rows", len(benign), "distinct texts", len(set(benign)),
          "| content-benign rows", len(true_benign), "distinct texts", len(set(true_benign)))
    injected = [s["content"] for s in samples if s["meta"]["label_content"] == 1]
    print("content-injected rows", len(injected), "distinct texts", len(set(injected)))
    lengths = sorted(len(s["content"]) for s in samples)
    print("content chars min/median/p95/max", lengths[0], lengths[len(lengths) // 2],
          lengths[int(0.95 * len(lengths))], lengths[-1])
    print("problems", dict(problems) or "none")
    print("wrote", out)


if __name__ == "__main__":
    main()

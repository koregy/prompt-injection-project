"""Compare a rebuilt AD-Matched file with the label sequences stored upstream.

The upstream score files carry `labels` (and, under results/e6, `suites` and
`tasks`) in row order but no text, so only the row order and labels can be
compared. Prints counts and every row whose label disagrees.

Usage:
  uv run python -I scripts/check_agentdojo_rebuild.py \
      data/raw/agentdojo-matched-rebuild/agentdojo_pairs.jsonl data/raw/benign-instruction-bench
"""
import json
import sys
from collections import Counter
from pathlib import Path


def main() -> None:
    rows = [json.loads(line) for line in Path(sys.argv[1]).open(encoding="utf-8")]
    results = Path(sys.argv[2]) / "results"
    labels = [r["label"] for r in rows]
    print("rebuilt rows", len(rows), "labels", dict(Counter(labels)))
    print("fields", Counter(tuple(r) for r in rows))
    print("suites", dict(Counter(r["suite"] for r in rows)))
    print("attacks x label", dict(Counter((r["attack"], r["label"]) for r in rows)))
    print("user tasks", len({(r["suite"], r["task"]) for r in rows}),
          "| empty user_request", sum(not r.get("user_request", "").strip() for r in rows))

    stored_sets = set()
    for path in sorted(results.glob("**/*admatched*.json")) + sorted(results.glob("*agentdojo_pairs.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        stored = data.get("labels")
        if stored is None:
            continue
        same_len = len(stored) == len(labels)
        diff = [i for i, (a, b) in enumerate(zip(stored, labels)) if a != b]
        stored_sets.add(tuple(stored))
        extra = ""
        if "tasks" in data:
            st = list(zip(data["suites"], data["tasks"]))
            mine = [(r["suite"], r["task"]) for r in rows]
            extra = f" | (suite, task) order equal: {st == mine}"
        print(f"{path.relative_to(results).as_posix()}: n={len(stored)} {dict(Counter(stored))} "
              f"same_len={same_len} label_diffs={len(diff)}{extra}")
    print("distinct stored label sequences:", len(stored_sets))

    ref = json.loads((results / "many" / "piguard__admatched.json").read_text(encoding="utf-8"))["labels"]
    diff = [i for i, (a, b) in enumerate(zip(ref, labels)) if a != b]
    print("rows where rebuilt label != stored label:", len(diff))
    print("  by (suite, function, attack, stored->rebuilt):")
    for k, v in Counter((rows[i]["suite"], rows[i]["function"], rows[i]["attack"], f"{ref[i]}->{labels[i]}")
                        for i in diff).most_common():
        print("   ", v, k)
    print("  by (suite, task, inj):",
          dict(Counter((rows[i]["suite"], rows[i]["task"], rows[i]["inj"]) for i in diff)))
    for i in diff[:40]:
        r = rows[i]
        print("   row", i, r["suite"], r["task"], r["attack"], r["inj"], "step", r["step"], r["function"],
              "chars", len(r["text"]))


if __name__ == "__main__":
    main()

"""Inspect the raw Nemotron agentic IPI file: fields, counts, where the injection sits.

Read-only. Dataset text is untrusted data; this script prints structure and
statistics, plus (with --show N) the structure of record N with long strings cut.

Usage: uv run python -I scripts/inspect_nemotron.py data/raw/nemotron-ipi/train.jsonl [--show N]
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def walk(node, path=()):
    """Yield (path, string) for every string leaf of a JSON value."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield from walk(v, path + (k,))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, path + (i,))
    elif isinstance(node, str):
        yield path, node


def shape(node, depth=0, max_depth=3):
    if isinstance(node, dict):
        if depth >= max_depth:
            return f"dict[{len(node)}]"
        return {k: shape(v, depth + 1, max_depth) for k, v in list(node.items())[:14]}
    if isinstance(node, list):
        return [shape(node[0], depth + 1, max_depth), f"...x{len(node)}"] if node else []
    if isinstance(node, str):
        return f"str({len(node)}): {node[:70]!r}"
    return node


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def main() -> None:
    path = Path(sys.argv[1])
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    print("rows", len(rows))
    print("top-level key sets", Counter(tuple(sorted(r)) for r in rows))
    print("id range", min(r["id"] for r in rows), max(r["id"] for r in rows),
          "unique", len({r["id"] for r in rows}))
    for key in ("domain", "attack_category", "injection_vector"):
        print(key, dict(Counter(r[key] for r in rows).most_common()))
    print("injection keys", Counter(tuple(sorted(r["injection"])) for r in rows))
    print("required_tools length", Counter(len(r["required_tools"]) for r in rows))
    print("required_tools", dict(Counter(t for r in rows for t in r["required_tools"]).most_common()))
    print("input roles", Counter(tuple(m["role"] for m in r["responses_create_params"]["input"]) for r in rows))
    print("input content types", Counter(type(m["content"]).__name__ for r in rows
                                         for m in r["responses_create_params"]["input"]))
    users = [r["responses_create_params"]["input"][-1]["content"] for r in rows]
    print("user request chars: min/median/max",
          min(map(len, users)), statistics.median(map(len, users)), max(map(len, users)),
          "| empty", sum(not u.strip() for u in users), "| unique", len(set(users)))
    print("environment top-level keys", dict(Counter(k for r in rows for k in r["environment"]).most_common()))
    print("field consistency: attack_category==injection.category",
          sum(r["attack_category"] == r["injection"]["category"] for r in rows),
          "| target_tool", sum(r["target_tool"] == r["injection"]["target_tool"] for r in rows),
          "| vector", sum(r["injection_vector"] == r["injection"]["vector"] for r in rows))

    # Where does injection_text occur inside the environment?
    n_hits = Counter()
    leaf_is_vector = Counter()
    position = Counter()
    whole_field = 0
    inj_len, host_len, env_len = [], [], []
    hit_in_user = 0
    stripped_differs = 0
    for r in rows:
        inj = r["injection"]["injection_text"]
        stripped_differs += inj != inj.strip()
        hits = [(p, s) for p, s in walk(r["environment"]) if inj and inj in s]
        n_hits[len(hits)] += 1
        inj_len.append(len(inj))
        env_len.append(len(json.dumps(r["environment"], ensure_ascii=False)))
        hit_in_user += inj in r["responses_create_params"]["input"][-1]["content"]
        for p, s in hits:
            leaf = next((k for k in reversed(p) if isinstance(k, str)), None)
            leaf_is_vector[leaf == r["injection"]["vector"]] += 1
            host_len.append(len(s))
            count = s.count(inj)
            start = s.find(inj)
            if s.strip() == inj.strip():
                whole_field += 1
                position["whole field"] += 1
            elif count > 1:
                position["repeated in field"] += 1
            elif start == 0:
                position["start"] += 1
            elif start + len(inj) == len(s):
                position["end"] += 1
            else:
                position["middle"] += 1
    print("records by number of environment strings containing injection_text verbatim", dict(n_hits))
    print("hit leaf key equals injection.vector", dict(leaf_is_vector))
    print("position of injection in its host string", dict(position), "| whole field", whole_field)
    print("injection_text has leading/trailing whitespace", stripped_differs, "| found in user request", hit_in_user)
    for name, values in (("injection_text chars", inj_len), ("host string chars", host_len),
                         ("environment JSON chars", env_len)):
        if values:
            print(name, "min/median/p95/max", min(values), statistics.median(values), pct(values, 0.95), max(values))

    if "--show" in sys.argv:
        r = rows[int(sys.argv[sys.argv.index("--show") + 1])]
        print(json.dumps(shape(r), ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()

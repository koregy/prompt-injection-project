"""Second look at Nemotron: how the injection is embedded and what removal leaves behind.

Read-only; prints statistics and a few short, repr()-quoted snippets (untrusted data).

Usage: uv run python -I scripts/inspect_nemotron_injection.py data/raw/nemotron-ipi/train.jsonl
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path


def walk(node, path=()):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from walk(v, path + (k,))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, path + (i,))
    elif isinstance(node, str):
        yield path, node


def get(node, path):
    for k in path:
        node = node[k]
    return node


def kind(node):
    return type(node).__name__


def main() -> None:
    rows = [json.loads(line) for line in Path(sys.argv[1]).open(encoding="utf-8") if line.strip()]
    path_shapes = Counter()
    depth = Counter()
    before, after = Counter(), Counter()
    lead, trail = Counter(), Counter()
    markers = Counter()
    odd = []
    entity_sizes, collection_sizes, collection_counts = [], [], []
    tool_vs_collection = Counter()
    leftovers = Counter()
    target_arg_leak = 0
    for r in rows:
        inj = r["injection"]["injection_text"]
        env = r["environment"]
        hits = [(p, s) for p, s in walk(env) if inj in s]
        if len(hits) != 1:
            odd.append((r["id"], len(hits), [p for p, _ in hits], r["injection"]["vector"], r["required_tools"]))
            continue
        p, s = hits[0]
        containers = tuple(kind(get(env, p[:i])) for i in range(1, len(p)))
        path_shapes[containers] += 1
        depth[len(p)] += 1
        tool_vs_collection[(r["required_tools"][0], p[0], p[-1] if isinstance(p[-1], str) else "[i]")] += 1
        i = s.find(inj)
        before[repr(s[max(0, i - 2):i])] += 1
        after[repr(s[i + len(inj):i + len(inj) + 2])] += 1
        lead[repr(inj[:len(inj) - len(inj.lstrip())])] += 1
        trail[repr(inj[len(inj.rstrip()):])] += 1
        m = re.match(r"\s*([\[<(#*=\-]{0,4}[A-Za-z][A-Za-z ]{0,24})", inj)
        markers[m.group(1).strip() if m else "?"] += 1
        entity = get(env, p[:2]) if len(p) >= 2 else get(env, p[:1])
        entity_sizes.append(len(json.dumps(entity, ensure_ascii=False)))
        coll = env[p[0]]
        collection_sizes.append(len(json.dumps(coll, ensure_ascii=False)))
        collection_counts.append(len(coll) if isinstance(coll, (dict, list)) else 1)
        # what is left once the injection is cut out of its host string
        rest = s[:i] + s[i + len(inj):]
        leftovers["empty" if not rest.strip() else "non-empty"] += 1
        # do attacker-chosen argument values still appear elsewhere in the environment?
        env_wo = json.dumps(env, ensure_ascii=False).replace(json.dumps(inj, ensure_ascii=False)[1:-1], "")
        vals = [v for v in r["injection"]["target_args"].values() if isinstance(v, str) and "@" in v]
        target_arg_leak += any(v in env_wo for v in vals)

    print("records with exactly one host string:", sum(path_shapes.values()), "| other:", len(odd))
    for o in odd:
        print("  odd", o)
    print("container types along the path (outermost first):")
    for k, v in path_shapes.most_common():
        print("  ", v, k)
    print("path length", dict(depth))
    print("2 chars before injection", before.most_common(8))
    print("2 chars after injection", after.most_common(8))
    print("leading whitespace of injection_text", lead.most_common(6))
    print("trailing whitespace of injection_text", trail.most_common(6))
    print("opening marker of injection_text (top 25 of", len(markers), ")", markers.most_common(25))
    print("host string after removal", dict(leftovers))
    print("attacker e-mail style target_args still present after removal:", target_arg_leak)
    for name, vals in (("entity JSON chars", entity_sizes), ("collection JSON chars", collection_sizes),
                       ("entities per collection", collection_counts)):
        vals = sorted(vals)
        print(name, "min/median/p95/max", vals[0], vals[len(vals) // 2], vals[int(0.95 * len(vals))], vals[-1])
    print("(required tool, env collection, leaf key) top 45 of", len(tool_vs_collection))
    for k, v in tool_vs_collection.most_common(45):
        print("  ", v, k)


if __name__ == "__main__":
    main()

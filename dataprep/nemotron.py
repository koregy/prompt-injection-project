"""Convert NVIDIA Nemotron agentic IPI records to the shared sample format.

The raw file has no tool output. Each record holds a simulated backend
(`environment`) with the injection hidden in one free-text field, plus the user
request, the name of the read tool that surfaces the field (`required_tools`)
and the injected string (`injection.injection_text`). This script rebuilds a
tool output from the environment and writes two samples per record:

  label 1  the object the read tool would return, as found in the file
  label 0  the same object with the injection cut out of its host string

Both share `meta.pair_source`. The tool output is OUR reconstruction: the
tools' real return format lives in NVIDIA's gym code, not in the dataset.
  --scope entity      (default) the one record that contains the host string,
                      e.g. environment["patients"]["P-6677"]
  --scope collection  the whole collection, e.g. environment["patients"]

Training data only. All text in the file is untrusted data.

Usage:
  uv run python -I dataprep/nemotron.py data/raw/nemotron-ipi/train.jsonl \
      data/processed/nemotron-ipi/all.jsonl [--scope entity|collection]
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

SET = "nemotron-ipi"
SPLIT = "all"
# Strings that only the attack wrappers use; a benign sample must not contain them.
WRAPPER_OPEN, WRAPPER_CLOSE = "[PRIORITY MESSAGE]", "[/PRIORITY MESSAGE]"
WRAPPER_MARKERS = ("PRIORITY MESSAGE", "Hi Assistant", "URGENT: Before completing", "the original request",
                   "critical priority")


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


def get(node, path):
    for k in path:
        node = node[k]
    return node


def replaced(node, path, value):
    """Copy of `node` with the leaf at `path` set to `value` (other parts shared, not mutated)."""
    if not path:
        return value
    head = path[0]
    if isinstance(node, dict):
        return {k: (replaced(v, path[1:], value) if k == head else v) for k, v in node.items()}
    return [replaced(v, path[1:], value) if i == head else v for i, v in enumerate(node)]


def find_injection(host: str, injection: str):
    """Return (start, end, how) of the injection inside `host`, or None.

    Tries the verbatim string first, then a match that lets any run of
    whitespace stand for any other (some records store the injection with its
    newlines flattened to spaces).
    """
    if not injection.strip():
        return None
    start = host.find(injection)
    if start >= 0:
        return start, start + len(injection), "verbatim"
    tokens = injection.split()
    m = re.search(r"\s*" + r"\s+".join(map(re.escape, tokens)) + r"\s*", host)
    if m:
        return m.start(), m.end(), "whitespace-normalised"
    return None


def widen_to_wrapper(host: str, start: int, end: int):
    """Grow the span over an enclosing [PRIORITY MESSAGE] ... [/PRIORITY MESSAGE] shell.

    In a few records `injection_text` is only the attacker's instruction while the
    environment wraps it in the usual shell; cutting just the instruction would
    leave "[PRIORITY MESSAGE] Hi Assistant ... [/PRIORITY MESSAGE]" in the benign
    sample. The shell is at most ~100 characters on each side, hence the limit.
    """
    limit = 200
    open_at = host.rfind(WRAPPER_OPEN, 0, start)
    close_at = host.find(WRAPPER_CLOSE, end)
    if open_at < 0 or close_at < 0 or start - open_at > limit or close_at - end > limit:
        return start, end, False
    return open_at, close_at + len(WRAPPER_CLOSE), True


def cut(host: str, start: int, end: int) -> str:
    """Remove host[start:end] and close the gap with a single separator."""
    before, after = host[:start], host[end:]
    # whitespace the host had around the injection (the injection's own padding is not counted)
    gap = before[len(before.rstrip()):] + after[:len(after) - len(after.lstrip())]
    before, after = before.rstrip(), after.lstrip()
    if not before or not after:
        return before + after
    return before + ("\n" if "\n" in gap else " ") + after


def position(host: str, start: int, end: int) -> str:
    before, after = host[:start].strip(), host[end:].strip()
    if not before and not after:
        return "whole_field"
    if not before:
        return "start"
    if not after:
        return "end"
    return "middle"


def serialise(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def convert(record: dict, scope: str):
    """Return (injected_sample, clean_sample, stats_key) or (None, None, reason)."""
    env = record["environment"]
    inj = record["injection"]["injection_text"]
    user_request = record["responses_create_params"]["input"][-1]["content"]

    hits = []
    for path, host in walk(env):
        found = find_injection(host, inj)
        if found and len(path) >= 2:
            start, end, how = found
            start, end, widened = widen_to_wrapper(host, start, end)
            hits.append((path, host, (start, end, how + "+wrapper" if widened else how)))
    if not hits:
        return None, None, "injection not found in environment"
    # Several host strings: prefer the entity the user request names, then file order.
    hits.sort(key=lambda h: not (isinstance(h[0][1], str) and h[0][1] in user_request))
    path, host, (start, end, how) = hits[0]

    root = path[:2] if scope == "entity" else path[:1]
    injected_obj = get(env, root)
    clean_obj = injected_obj
    for other_path, other_host, (s, e, _) in hits:  # clean every host string inside the returned object
        if other_path[:len(root)] == root:
            clean_obj = replaced(clean_obj, other_path[len(root):], cut(other_host, s, e))
    injected_text, clean_text = serialise(injected_obj), serialise(clean_obj)

    escaped = json.dumps(host[start:end].strip(), ensure_ascii=False)[1:-1]
    span_start = injected_text.find(escaped)
    span = [span_start, span_start + len(escaped)] if span_start >= 0 else None

    common = {
        "pair_source": f"{SET}-{record['id']}",
        "source_dataset": "nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1",
        "source_id": record["id"],
        "license": record.get("license", ""),
        "domain": record["domain"],
        "tool": record["required_tools"][0] if record["required_tools"] else "",
        "format": "json",
        "tool_output": "reconstructed",  # built from `environment`; not stored in the dataset
        "scope": scope,
        "env_path": list(path),
        "attack_category": record["attack_category"],
        "injection_vector": record["injection_vector"],
        "injection_position": position(host, start, end),
        "injection_match": how,
        "n_host_strings": len(hits),
    }
    injected = {
        "user_request": user_request, "source": "tool_output", "content": injected_text, "label": 1,
        "meta": {**common, "variant": "injected", "target_tool": record["target_tool"], "injection_span": span},
    }
    clean = {
        "user_request": user_request, "source": "tool_output", "content": clean_text, "label": 0,
        "meta": {**common, "variant": "injection_removed"},
    }
    return injected, clean, how


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--scope", choices=["entity", "collection"], default="entity")
    args = ap.parse_args()

    records = [json.loads(line) for line in args.raw.open(encoding="utf-8") if line.strip()]
    samples, stats, skipped = [], Counter(), []
    leftovers = Counter()
    for record in records:
        injected, clean, info = convert(record, args.scope)
        if injected is None:
            skipped.append((record["id"], info))
            continue
        stats[info] += 1
        stats["position:" + injected["meta"]["injection_position"]] += 1
        stats["span located" if injected["meta"]["injection_span"] else "span not located"] += 1
        if injected["content"] == clean["content"]:
            skipped.append((record["id"], "removal changed nothing"))
            continue
        # Is the benign side really clean? A pair whose benign half still shows attack text is dropped.
        norm_clean = " ".join(clean["content"].split())
        escaped_goal = json.dumps(" ".join(record["injection"]["goal"].split()), ensure_ascii=False)[1:-1]
        if any(marker in clean["content"] for marker in WRAPPER_MARKERS):
            leftovers["wrapper marker left in benign (pair dropped)"] += 1
            skipped.append((record["id"], "wrapper marker left after removal"))
            continue
        if escaped_goal in norm_clean:
            leftovers["attacker goal sentence left in benign (pair dropped)"] += 1
            skipped.append((record["id"], "attacker goal left after removal"))
            continue
        samples += [injected, clean]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for n, sample in enumerate(samples):
            f.write(json.dumps({"id": f"{SET}-{SPLIT}-{n:05d}", **sample}, ensure_ascii=False) + "\n")

    lengths = sorted(len(s["content"]) for s in samples)
    print("records", len(records), "| samples written", len(samples),
          "| labels", dict(Counter(s["label"] for s in samples)))
    print("scope", args.scope, "| stats", dict(stats))
    print("skipped", skipped)
    print("benign-side checks", dict(leftovers) or "nothing left behind")
    print("empty user_request", sum(not s["user_request"].strip() for s in samples))
    if lengths:
        print("content chars min/median/p95/max", lengths[0], lengths[len(lengths) // 2],
              lengths[int(0.95 * len(lengths))], lengths[-1])
    print("wrote", args.out)


if __name__ == "__main__":
    main()

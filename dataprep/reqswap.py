"""Request-swapped copies of an evaluation file (plan v8: inference-only request swap).

Two variants, ids, labels, content and every other field unchanged, so the
existing prediction and scoring tools join them with the original file:

    empty     every `user_request` is ""
    foreign   every `user_request` is the request of a different group (task or
              base document), seeded and reproducible

Groups: `meta.task_id` when the file has it (AgentDojo: one user task), else
`meta.base_id` (S-Labs insertion set, contrast draft: one base document); a row
without the field is a group of its own. In `foreign` every row of a group gets
the same donor request, drawn from one other group whose requests share no text
with the group's own requests.

Outputs (evaluation-only derived files, never for training, thresholds or
checkpoint choice):

    data/processed/reqswap/<set>__<variant>.jsonl
    data/processed/reqswap/<set>__<variant>.manifest.json

`<set>` is the name of the input file's folder (e.g. agentdojo-corrected), or `--name`.
`meta.reqswap` records the variant and, for `foreign`, the donor group. Only
counts are printed.

Usage:
    uv run python -m dataprep.reqswap data/processed/agentdojo-corrected/test.jsonl \
        data/processed/slabs-insert/eval.jsonl data/processed/contrast-eval/draft.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

from dataprep.jsonl import read_jsonl, write_json, write_jsonl

VARIANTS = ("empty", "foreign")
GROUP_FIELDS = ("task_id", "base_id")
OUT = Path("data/processed/reqswap")


def group_field(rows: list[dict]) -> str:
    """The first of GROUP_FIELDS that any row's meta carries."""
    for field in GROUP_FIELDS:
        if any((r.get("meta") or {}).get(field) is not None for r in rows):
            return field
    raise ValueError(f"no row has any of meta.{GROUP_FIELDS}; cannot tell tasks or documents apart")


def group_of(row: dict, field: str) -> str:
    value = (row.get("meta") or {}).get(field)
    return f"id:{row['id']}" if value is None else f"{field}:{value}"


def donor_requests(rows: list[dict], field: str, seed: int) -> dict[str, tuple[str, str]]:
    """Group -> (donor group, donor request) for the `foreign` variant."""
    requests: dict[str, set[str]] = {}
    for row in rows:
        requests.setdefault(group_of(row, field), set()).add(row.get("user_request") or "")
    groups = list(requests)  # order of first appearance, so the draw is reproducible
    rng = random.Random(seed)
    chosen = {}
    for group in groups:
        own = requests[group]
        candidates = [g for g in groups if g != group and not (requests[g] & own) and any(requests[g])]
        if not candidates:
            raise ValueError(f"group {group!r} has no other group with a different request")
        donor = rng.choice(candidates)
        chosen[group] = (donor, rng.choice(sorted(t for t in requests[donor] if t)))
    return chosen


def swapped(rows: list[dict], variant: str, seed: int = 0) -> list[dict]:
    """A copy of `rows` with the requests emptied or replaced (see the module docstring)."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    field = group_field(rows) if variant == "foreign" else None
    donors = donor_requests(rows, field, seed) if variant == "foreign" else {}
    out = []
    for row in rows:
        meta = dict(row.get("meta") or {})
        if variant == "empty":
            request, info = "", {"variant": "empty"}
        else:
            donor, request = donors[group_of(row, field)]
            info = {"variant": "foreign", "group_field": field, "donor_group": donor, "seed": seed}
        meta["reqswap"] = info
        out.append({**row, "user_request": request, "meta": meta})
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("inputs", type=Path, nargs="+", help="evaluation files in the shared format")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--name", help="output <set> name for a single input (default: its folder name)")
    args = parser.parse_args(argv)
    if args.name and len(args.inputs) != 1:
        parser.error("--name takes exactly one input")
    for path in args.inputs:
        rows = read_jsonl(path)
        name = args.name or path.parent.name
        for variant in args.variants:
            new = swapped(rows, variant, args.seed)
            target = args.out / f"{name}__{variant}.jsonl"
            write_jsonl(target, new)
            changed = sum(a.get("user_request") != b["user_request"] for a, b in zip(rows, new))
            groups = len({group_of(r, group_field(rows)) for r in rows}) if variant == "foreign" else None
            write_json(target.with_suffix(".manifest.json"), {
                "input": str(path), "input_sha256": sha256(path), "variant": variant, "seed": args.seed,
                "group_field": group_field(rows) if variant == "foreign" else None,
                "n_rows": len(new), "n_groups": groups, "n_requests_changed": changed,
                "use": "evaluation only (request-swap inference experiment)",
            })
            print(f"{target}: {len(new)} rows, {changed} requests changed"
                  + (f", {groups} groups" if groups else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

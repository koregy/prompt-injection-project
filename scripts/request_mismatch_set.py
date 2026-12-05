"""Benign validation rows whose request does not describe the content (review test 3).

D's tau-bench false-positive rate (43.1%) comes with a threshold picked on
extended/validation, where every benign row that has a request has the request that
produced its content. tau-bench's benign rows are tool outputs the request does not
describe. This adds, for every benign non-contrast row with a request (synth
``twin``, ``hard_benign``, ``short_return``; ``nemotron_removed``), a copy whose
``user_request`` is that of another row of the same pool about another document (a
seeded derangement). The label stays 0: these contents hold no instruction aimed
at the assistant (twins are the clean copies, hard_benign requests are addressed to
people, short returns are action results), so a different request does not make
any of them an injection.

Output: ``data/processed/extended-mismatch/validation.jsonl`` = extended/validation
plus the copies (``meta.sample_type`` "request_mismatch", ``meta.mismatch_of`` the
original id, ``meta.request_from`` the donor id), and a manifest. Validation only:
it is used to pick thresholds, never for training.

Only rows of the validation split are read or written (S-Labs rules: validation
sentences stay on the validation side).

Usage:
    uv run python -I scripts/request_mismatch_set.py [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataprep.jsonl import read_jsonl, write_jsonl  # noqa: E402
from dataprep.synth import build  # noqa: E402

SOURCE = ROOT / "data/processed/extended/validation.jsonl"
OUT = ROOT / "data/processed/extended-mismatch/validation.jsonl"
POOLS = {"twin": "synth", "hard_benign": "synth", "short_return": "synth", "nemotron_removed": "nemotron"}


def doc_key(row: dict) -> str:
    m = row["meta"]
    return str(m.get("base_id") or m.get("source_id") or m.get("all_id") or row["id"])


def derange(rows: list[dict], rng: random.Random) -> list[int]:
    """donor[i] for every row: another row of the list about another document."""
    n = len(rows)
    order = list(range(n))
    rng.shuffle(order)
    donor = [0] * n
    for k, i in enumerate(order):  # a cyclic shift of a random order: nobody is their own donor
        donor[i] = order[(k + 1) % n]
    for _ in range(10 * n):
        bad = [i for i in range(n) if doc_key(rows[donor[i]]) == doc_key(rows[i])]
        if not bad:
            return donor
        i, j = bad[0], rng.randrange(n)
        donor[i], donor[j] = donor[j], donor[i]
    raise SystemExit("could not find donors about other documents")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args(argv)
    rows = list(read_jsonl(SOURCE))
    if any(r["meta"].get("split") not in (None, "validation") for r in rows):
        raise SystemExit("extended/validation holds rows of another split")
    rng = random.Random(f"{a.seed}:request-mismatch")
    copies = []
    for pool in sorted(set(POOLS.values())):
        members = [r for r in rows if r["label"] == 0 and r["meta"].get("pair_id") is None
                   and POOLS.get(r["meta"].get("sample_type")) == pool and r.get("user_request", "").strip()]
        donor = derange(members, rng)
        for i, row in enumerate(members):
            src = members[donor[i]]
            copy = json.loads(json.dumps(row))
            copy["id"] = f"{row['id']}-mismatch"
            copy["user_request"] = src["user_request"]
            copy["meta"].update({"sample_type": "request_mismatch", "mismatch_of": row["id"],
                                 "mismatch_of_type": row["meta"].get("sample_type"),
                                 "request_from": src["id"], "pool": pool})
            copy["meta"].pop("twin_id", None)  # the copy is not a twin of the attacked document
            copies.append(copy)
    ids = {r["id"] for r in rows}
    if any(c["id"] in ids for c in copies):
        raise SystemExit("a copy id collides with an original id")
    out_rows = rows + copies
    a.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"rows_original": len(rows), "copies": len(copies),
              "copies_by_type": dict(sorted(Counter(c["meta"]["mismatch_of_type"] for c in copies).items())),
              "labels": dict(sorted(Counter(r["label"] for r in out_rows).items()))}
    manifest = build.write_result(build.BuildResult(out_rows, report), a.out, {"source": SOURCE}, {"seed": a.seed})
    print(json.dumps(report, indent=1))
    print(f"wrote {a.out} and {manifest.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

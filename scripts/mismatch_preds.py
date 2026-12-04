"""Predictions on extended-mismatch/validation for one run (review test 3).

extended-mismatch/validation is extended/validation plus benign copies whose
request comes from another document (scripts/request_mismatch_set.py). The rows
of extended/validation keep the run's existing scores
(``preds/extended__validation.jsonl``). The copies get:

- ``--copy`` (models that do not read the request: B, D-no-request): a copy's
  input to the model is its original's (same content; the request is not read),
  so it takes the original's score. The content is checked to be the same.
- ``--scored PREDS`` (models that read the request: D, B-req): the copies' own
  scores, from a guard.batch run over the copies alone (``--write-copies``).

``--write-copies`` also writes ``check.jsonl``: the originals of the first N
copies, to be scored again on this machine and compared with the stored scores
(``--check PREDS``), so a merged file never mixes two different scorings
unnoticed.

Usage:
    uv run python -I scripts/mismatch_preds.py --write-copies [--n-check 40]
    uv run python -m guard.batch --config CFG --input data/processed/extended-mismatch/copies.jsonl --run-id RUN
    uv run python -m guard.batch --config CFG --input data/processed/extended-mismatch/check.jsonl --run-id RUN
    uv run python -I scripts/mismatch_preds.py --run runs/RUN --scored runs/RUN/preds/extended-mismatch__copies.jsonl \
        --check runs/RUN/preds/extended-mismatch__check.jsonl
    uv run python -I scripts/mismatch_preds.py --run runs/RUN --copy

Writes ``runs/RUN/preds/extended-mismatch__validation.jsonl`` and its ``.meta.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataprep.jsonl import read_jsonl, write_jsonl  # noqa: E402

SET = ROOT / "data/processed/extended-mismatch/validation.jsonl"
COPIES = SET.with_name("copies.jsonl")
CHECK = SET.with_name("check.jsonl")
BASE_PREDS = "preds/extended__validation.jsonl"
OUT_PREDS = "preds/extended-mismatch__validation.jsonl"
CHECK_TOLERANCE = 1e-3  # same weights, same code; only kernel and batch-order rounding may differ


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    copies = [r for r in rows if r["meta"].get("sample_type") == "request_mismatch"]
    originals = [r for r in rows if r["meta"].get("sample_type") != "request_mismatch"]
    return originals, copies


def read_scores(path: Path) -> dict[str, float]:
    scores = {}
    for row in read_jsonl(path):
        if row["id"] in scores:
            raise SystemExit(f"{path}: duplicate id {row['id']}")
        scores[row["id"]] = row["score"]
    return scores


def write_copies(n_check: int) -> None:
    originals, copies = split(read_jsonl(SET))
    by_id = {r["id"]: r for r in originals}
    write_jsonl(COPIES, copies)
    check = [by_id[c["meta"]["mismatch_of"]] for c in copies[:n_check]]
    write_jsonl(CHECK, check)
    print(f"wrote {COPIES} ({len(copies)} copies) and {CHECK} ({len(check)} originals)")


def merge(run: Path, scored: Path | None, copy: bool, check: Path | None) -> None:
    rows = read_jsonl(SET)
    originals, copies = split(rows)
    by_id = {r["id"]: r for r in originals}
    base = read_scores(run / BASE_PREDS)
    missing = [r["id"] for r in originals if r["id"] not in base]
    if missing:
        raise SystemExit(f"{run / BASE_PREDS} lacks {len(missing)} rows of extended/validation, e.g. {missing[:3]}")
    meta: dict = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": str(SET.relative_to(ROOT)),
        "originals_from": str((run / BASE_PREDS).as_posix()),
        "n_originals": len(originals),
        "n_copies": len(copies),
    }
    if check is not None:
        fresh = read_scores(check)
        diffs = {i: abs(fresh[i] - base[i]) for i in fresh}
        worst = max(diffs.values()) if diffs else None
        meta["check"] = {"file": str(check.as_posix()), "n": len(diffs), "max_abs_diff": worst}
        print(f"check: {len(diffs)} originals scored again here, max |diff| {worst}")
        if worst is None or worst > CHECK_TOLERANCE:
            raise SystemExit(f"the fresh scores differ from the stored ones by {worst} (> {CHECK_TOLERANCE})")
    out = [{"id": r["id"], "score": base[r["id"]]} for r in originals]
    if copy:
        for c in copies:
            original = by_id[c["meta"]["mismatch_of"]]
            if original["content"] != c["content"] or original.get("source") != c.get("source"):
                raise SystemExit(f"{c['id']}: the copy's input differs from its original beyond the request")
            out.append({"id": c["id"], "score": base[original["id"]]})
        meta["copies"] = "original's score (the model does not read the request)"
    else:
        own = read_scores(scored)
        lacking = [c["id"] for c in copies if c["id"] not in own]
        if lacking:
            raise SystemExit(f"{scored} lacks {len(lacking)} copies, e.g. {lacking[:3]}")
        out.extend({"id": c["id"], "score": own[c["id"]]} for c in copies)
        meta["copies"] = f"own scores from {scored.as_posix()}"
    order = {r["id"]: k for k, r in enumerate(rows)}
    out.sort(key=lambda p: order[p["id"]])
    write_jsonl(run / OUT_PREDS, out)
    with open((run / OUT_PREDS).with_suffix(".meta.json"), "w", encoding="utf-8", newline="\n") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)
    print(f"wrote {run / OUT_PREDS} ({len(out)} rows)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write-copies", action="store_true")
    parser.add_argument("--n-check", type=int, default=40)
    parser.add_argument("--run", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--copy", action="store_true")
    group.add_argument("--scored", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.write_copies:
        write_copies(args.n_check)
        return 0
    if args.run is None or not (args.copy or args.scored):
        parser.error("give --write-copies, or --run with --copy or --scored")
    merge(args.run, args.scored, args.copy, args.check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

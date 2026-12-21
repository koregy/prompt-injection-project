"""tau-bench with one fixed, generic request on every row, scored by a request-reading guard (item 7).

    uv run python -m scripts.prof.fixed_request --kind D --run D-qwen3.5-4b-seed0

D blocks 43.1% of tau-bench's benign tool outputs, and none when the request
is blank. tau-bench requests are instructions to a user simulator ("You are
..., you want to ..."), unlike the requests D was trained with. This control
replaces every request by one ordinary sentence, FIXED_REQUEST below (fixed on
2026-12-21 before any score was seen; it fits both tau-bench domains). If the
false positives stay, the request's wording is not what causes them; if they
go, it is the simulator-style request rather than the tool outputs.

Writes data/processed/reqswap/tau-bench-matched__fixed.jsonl (ids, labels,
content unchanged; evaluation only), the predictions
runs/<run>/preds/reqswap__tau-bench-matched__fixed.jsonl and the report
runs/prof-followups/taufixed/<run>.json: thresholds from the run's own
combined-validation predictions, compared row by row with the run's original
tau-bench predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from scripts.prof import chain, lib

FIXED_REQUEST = "I need help with my order or reservation."
SOURCE = "data/processed/tau-bench-matched/test.jsonl"
OUT_DATA = Path("data/processed/reqswap/tau-bench-matched__fixed.jsonl")


def build() -> Path:
    data = OUT_DATA
    if lib.SMOKE:
        data = lib.OUT / "data" / "reqswap" / OUT_DATA.name
    if data.exists():
        return data
    rows = lib.read_jsonl(SOURCE)
    if lib.SMOKE:
        rows = [r for label in (0, 1) for r in [x for x in rows if x["label"] == label][:20]]
    out = []
    for row in rows:
        meta = dict(row.get("meta") or {})
        meta["reqswap"] = {"variant": "fixed", "request": FIXED_REQUEST}
        out.append({**row, "user_request": FIXED_REQUEST, "meta": meta})
    lib.write_jsonl(data, out)
    lib.write_json(data.with_suffix(".manifest.json"), {
        "source": SOURCE, "source_sha256": hashlib.sha256(Path(SOURCE).read_bytes()).hexdigest(),
        "variant": "fixed", "request": FIXED_REQUEST, "n": len(out),
        "note": "evaluation only; every user_request replaced by one sentence", "git_commit": lib.git_commit(),
    })
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", required=True, choices=sorted(chain.KINDS))
    parser.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    report = lib.OUT / "taufixed" / f"{args.run}.json"
    if report.exists():
        print(f"{report}: exists", flush=True)
        return 0
    data = build()
    name = chain.set_name(data.as_posix())
    preds_dir = Path("runs") / args.run / "preds"
    preds = preds_dir / f"{name}.jsonl"
    if not preds.exists():
        config = chain.guard_config(args.kind, args.run, lib.OUT / "guards" / f"{args.run}.yaml")
        lib.gpu_py("guard.batch", "--config", config, "--input", data, "--run-id", args.run)
    val_preds = preds_dir / "extended__validation.jsonl"
    cmd = ["-m", "eval.score", "--data", data, "--preds", preds, "--out", report, "--cluster-by", "content",
           "--breakdown-by", "tool"]
    original = preds_dir / "tau-bench-matched__test.jsonl"
    if lib.SMOKE:  # short copies: thresholds from the short validation copy, no paired comparison
        val_data = lib.OUT / "data" / "extended" / "validation.jsonl"
    else:
        val_data = Path(lib.EXT_VAL)
        if original.exists():
            cmd += ["--compare-preds", original, "--compare-threshold-preds", val_preds]
    if val_preds.exists() and val_data.exists():
        cmd += ["--threshold-data", val_data, "--threshold-preds", val_preds]
    lib.py(*cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())

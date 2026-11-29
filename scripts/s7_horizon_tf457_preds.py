"""Prediction files from check_horizon_batching.py outputs (batch 16, upstream protocol).

AgentDojo-Matched scores are written under the AgentDojo-Corrected ids too
(same rows, same order: meta.upstream_row equals the row index in both files).

Usage:
    uv run python -I scripts/s7_horizon_tf457_preds.py runs/s7-horizon-batching-tf457 --data <data/processed> \
        --out runs/public-horizon-base-tf457
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("batching", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", default="16")
    args = p.parse_args()
    (args.out / "preds").mkdir(parents=True, exist_ok=True)
    for path in sorted(args.batching.glob("*__test.json")):
        name = path.name.split("__")[0]
        b = json.loads(path.read_text(encoding="utf-8"))
        scores = b["scores"][args.batch_size]
        targets = {name: b["ids"]}
        if name == "agentdojo-matched":
            rows = [json.loads(l) for l in (args.data / "agentdojo-corrected/test.jsonl").open(encoding="utf-8") if l.strip()]
            assert [r["meta"]["upstream_row"] for r in rows] == list(range(len(scores)))
            targets["agentdojo-corrected"] = [r["id"] for r in rows]
        for set_name, ids in targets.items():
            with (args.out / "preds" / f"{set_name}__test.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                for i, s in zip(ids, scores):
                    f.write(json.dumps({"id": i, "score": s}) + "\n")
            meta = {k: b[k] for k in ("repo", "revision", "max_len", "versions", "attn_implementation")}
            meta.update(source=str(path), batch_size=int(args.batch_size), script="scripts/check_horizon_batching.py")
            (args.out / "preds" / f"{set_name}__test.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build the two derived files R2 (B-adv) needs, on the run host.

1. extended/validation_adv.jsonl = extended/validation_capped.jsonl + redteam-B/validation.jsonl
   (the combined loss set for choosing B-adv's learning rate, per plan v12 R2).
2. redteam-B/train.attacks.jsonl = redteam-B/train.jsonl keeping only label 1
   (the attacks-only train set for the B-adv-attack-only contrast run).

No labels from any evaluation-only set are touched; these are train/validation.

    uv run python scripts/make_adv_val.py --data data/processed
"""
from __future__ import annotations

import argparse
from pathlib import Path

from dataprep.jsonl import read_jsonl, write_jsonl


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", default="data/processed")
    args = p.parse_args(argv)
    data = Path(args.data)

    val_capped = read_jsonl(str(data / "extended" / "validation_capped.jsonl"))
    rt_val = read_jsonl(str(data / "redteam-B" / "validation.jsonl"))
    combined = val_capped + rt_val
    write_jsonl(data / "extended" / "validation_adv.jsonl", combined)
    print(f"validation_adv.jsonl: {len(val_capped)} + {len(rt_val)} = {len(combined)}")

    rt_train = read_jsonl(str(data / "redteam-B" / "train.jsonl"))
    attacks = [r for r in rt_train if r.get("label") == 1]
    write_jsonl(data / "redteam-B" / "train.attacks.jsonl", attacks)
    n0 = sum(1 for r in rt_train if r.get("label") == 0)
    print(f"train.attacks.jsonl: {len(attacks)} attacks (dropped {n0} hard-benigns)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

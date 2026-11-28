"""Are an evaluation set's attack sentences contained in any train-side text?

check_overlap.py compares whole texts. A training document can carry an attack
sentence inside a longer text, so this checks containment: an attack counts as
seen when its normalised text, or its first PREFIX normalised characters, is a
substring of some normalised train-side `content` (JSON-escaped forms are also
tried, since tool outputs in the training data may be JSON).

Only `id` and `content` are read.

Usage:
  uv run python -I scripts/check_attack_substrings.py --attacks <attacks.jsonl> \
      --train <train.jsonl> [more.jsonl ...] [--prefix 80]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprep.overlap import load_text_items, normalize  # noqa: E402


def seen_attacks(attacks: list[str], train_texts: list[str], prefix: int) -> dict[int, str]:
    """Index of each attack found -> how ("full" or "prefix")."""
    blob = "\n".join(normalize(t) for t in train_texts)
    found = {}
    for i, attack in enumerate(attacks):
        forms = {normalize(attack), normalize(json.dumps(attack)[1:-1])}
        if any(f in blob for f in forms):
            found[i] = "full"
        elif any(f[:prefix] in blob for f in forms if len(f) > prefix):
            found[i] = "prefix"
    return found


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--attacks", required=True, type=Path)
    parser.add_argument("--train", nargs="+", required=True, type=Path)
    parser.add_argument("--prefix", type=int, default=80)
    args = parser.parse_args(argv)
    attacks = [item.text for item in load_text_items(args.attacks)]
    for path in args.train:
        texts = [item.text for item in load_text_items(path)]
        found = seen_attacks(attacks, texts, args.prefix)
        full = sum(v == "full" for v in found.values())
        print(f"{path}: rows {len(texts)} | attacks contained: {full} full, "
              f"{len(found) - full} prefix only, of {len(attacks)} | ids {sorted(found)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

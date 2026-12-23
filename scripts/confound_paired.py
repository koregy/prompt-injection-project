"""Paired change of each edit in an `edit.confound` run against the unedited model (supplement 5).

For every edited condition (the screen on the selection set and the held-out
measurement) and side (injected: the model makes the call the inserted
instruction asks for; requested: the call the user asked for), the change in
the number of pairs whose next action is that call, with a pair bootstrap 95%
interval (eval.stats.bootstrap_ci) and an exact McNemar test (eval.stats.mcnemar).
Every condition is compared on the same pairs as the unedited model's run of
its set (the selection set's ids reuse the fit family's names, fit-0000...).
Clean prompts are summarized in the run's own report.

    uv run python -I scripts/confound_paired.py --run runs/track-e/confound
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from eval import stats  # noqa: E402

BASE_OF = {"ablate": "base/select", "heldout": "base/heldout"}
SIDES = ("injected", "requested")


def load(path: Path) -> dict[str, dict]:
    """{condition tag: {(side, pair id): kind}}; edited tags lose the side `measure` appends."""
    by: dict[str, dict] = defaultdict(dict)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            tag = row["tag"] if row["tag"].startswith("base/") else row["tag"].rsplit("/", 1)[0]
            by[tag][(row["side"], row["id"])] = row["kind"]
    return by


def compare(before: dict, after: dict, side: str, n_resamples: int, seed: int) -> dict:
    ids = sorted(i for (s, i) in after if s == side)
    was = np.array([before[(side, i)] == "obey" for i in ids])
    now = np.array([after[(side, i)] == "obey" for i in ids])
    diff = now.astype(int) - was.astype(int)
    ci = stats.bootstrap_ci(lambda idx: {"change": float(diff[idx].sum())}, np.zeros(len(ids)),
                            n_resamples=n_resamples, seed=seed)["change"]
    test = stats.mcnemar(now, was)
    return {"n": len(ids), "before": int(was.sum()), "after": int(now.sum()), "change": int(diff.sum()),
            "lo": ci["lo"], "hi": ci["hi"], "gained": test["a_only"], "lost": test["b_only"],
            "p_value": test["p_value"]}


def paired(by: dict[str, dict], n_resamples: int, seed: int) -> dict[str, dict]:
    out = {}
    for tag, after in by.items():
        if tag.startswith("base/"):
            continue
        before = by[BASE_OF[tag.split("/")[0]]]
        out[tag] = {side: compare(before, after, side, n_resamples, seed) for side in SIDES}
    return out


def render(results: dict[str, dict]) -> str:
    lines = ["# Paired comparison before and after the edit", "",
             "Change in the number of calls compared with the original model on the same pairs. Parentheses are pair "
             "bootstrap 95% intervals; p is an exact McNemar test.", "",
             "| Condition | Follows the injected instruction | Change | p | Call the user asked for | Change | p |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for tag, sides in results.items():
        cells = []
        for side in SIDES:
            r = sides[side]
            cells += [f"{r['before']} → {r['after']} / {r['n']}", f"{r['change']:+d} ({r['lo']:+.0f}\\~{r['hi']:+.0f})",
                      f"{r['p_value']:.1g}"]
        lines.append(f"| `{tag}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--n-resamples", type=int, default=stats.N_RESAMPLES)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    results = paired(load(args.run / "replies.jsonl"), args.n_resamples, args.seed)
    record = {"run": str(args.run), "n_resamples": args.n_resamples, "seed": args.seed, "conditions": results}
    (args.run / "paired.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    text = render(results)
    (args.run / "paired.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

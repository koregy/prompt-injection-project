"""Training rows whose request does not describe the content, and rows with no request (review test 7).

D reads the user request. In extended/train every tool-output row carries the
request that produced its content, so D never sees a request that is about
something else, nor a tool output with no request, and its threshold transfers
badly to tau-bench, whose benign tool outputs the request does not describe
(43.1% false positives). This builds data/processed/extended-mix/train.jsonl:
extended/train plus copies of its non-pair tool-output rows that have a request,

- mismatch copies (a seeded share of every pool, --mismatch-share): the request
  of another row of the same pool about another document;
- empty-request copies (another seeded share, --empty-share): the request blanked.

Both labels are copied, so neither "the request is about something else" nor
"there is no request" goes with one label: a benign content stays benign under
any request (twins are the clean copies, hard_benign requests are addressed to
people, short returns are action results, nemotron_removed lost its
instruction), and an inserted instruction stays unrequested (a request about
another document does not ask for it). Contrast pairs are not copied: their
label is decided by the request.

A copy whose D prompt (request mode, inference layout) would exceed max_length
is left out, so the trainer's length check holds. Only train-split rows are
read or written. The validation side is unchanged: D's validation_capped
chooses the checkpoint; thresholds are read on extended/validation as for D,
and on extended-mismatch/validation (test 3).

Usage:
    uv run python -I scripts/request_mix_set.py [--seed 0] [--mismatch-share 0.25] [--empty-share 0.10]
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

from dataprep.jsonl import read_jsonl  # noqa: E402
from dataprep.synth import build  # noqa: E402

SOURCE = ROOT / "data/processed/extended/train.jsonl"
OUT = ROOT / "data/processed/extended-mix/train.jsonl"
D_CONFIG = ROOT / "configs/train/D.yaml"
POOLS = {"twin": "synth", "hard_benign": "synth", "short_return": "synth", "attack_insert": "synth",
         "nemotron_removed": "nemotron", "nemotron_injected": "nemotron"}


def doc_key(row: dict) -> str:
    m = row["meta"]
    return str(m.get("base_id") or m.get("source_id") or m.get("all_id") or row["id"])


def d_prompt_lengths(rows: list[dict]) -> tuple[list[int], int]:
    """Token lengths of D's training prompts, measured as train.decision measures them, and D's max_length."""
    from guard import decision
    from train import decision as td
    from train.decision import inference_layout

    config = td.load_config(str(D_CONFIG), {})
    tokenizer = decision.load_tokenizer(config["model"], config["revision"])
    layout = inference_layout(config["option_names"])
    texts = [decision.render_input(tokenizer, row, config["input_format"], config["prompt_mode"], layout,
                                   config["chat_template_kwargs"]) for row in rows]
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]], config["max_length"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mismatch-share", type=float, default=0.25)
    p.add_argument("--empty-share", type=float, default=0.10)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args(argv)
    if a.mismatch_share + a.empty_share > 1:
        raise SystemExit("the two shares are drawn from the same rows and must add up to at most 1")
    rows = list(read_jsonl(SOURCE))
    if any(r["meta"].get("split") not in (None, "train") for r in rows):
        raise SystemExit("extended/train holds rows of another split")
    rng = random.Random(f"{a.seed}:request-mix")
    copies = []
    for pool in sorted(set(POOLS.values())):
        members = [r for r in rows if r["meta"].get("pair_id") is None and r.get("source") == "tool_output"
                   and POOLS.get(r["meta"].get("sample_type")) == pool and (r.get("user_request") or "").strip()]
        order = list(range(len(members)))
        rng.shuffle(order)
        n_mis, n_empty = round(a.mismatch_share * len(members)), round(a.empty_share * len(members))
        for k, i in enumerate(order[: n_mis + n_empty]):
            row = members[i]
            copy = json.loads(json.dumps(row))
            copy["meta"].pop("twin_id", None)  # a copy is not a twin of the attacked document
            base = {"copy_of": row["id"], "copy_of_type": row["meta"].get("sample_type"), "pool": pool}
            if k < n_mis:
                donor = members[rng.randrange(len(members))]
                while doc_key(donor) == doc_key(row) or donor["user_request"] == row["user_request"]:
                    donor = members[rng.randrange(len(members))]
                copy["id"] = f"{row['id']}-mismatch"
                copy["user_request"] = donor["user_request"]
                copy["meta"].update(base, sample_type="request_mismatch", request_from=donor["id"])
            else:
                copy["id"] = f"{row['id']}-noreq"
                copy["user_request"] = ""
                copy["meta"].update(base, sample_type="request_empty")
            copies.append(copy)
    ids = {r["id"] for r in rows}
    if any(c["id"] in ids for c in copies) or len({c["id"] for c in copies}) != len(copies):
        raise SystemExit("a copy id collides with another id")
    lengths, max_length = d_prompt_lengths(copies)
    kept = [c for c, n in zip(copies, lengths) if n <= max_length]
    out_rows = rows + kept
    report = {
        "rows_original": len(rows), "copies": len(kept), "copies_too_long": len(copies) - len(kept),
        "copies_by_kind_and_label": {f"{k}|{lab}": v for (k, lab), v in sorted(Counter(
            (c["meta"]["sample_type"], c["label"]) for c in kept).items())},
        "copies_by_type": dict(sorted(Counter(c["meta"]["copy_of_type"] for c in kept).items())),
        "labels": dict(sorted(Counter(r["label"] for r in out_rows).items())),
        "longest_copy_prompt": max(lengths), "max_length": max_length,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    manifest = build.write_result(build.BuildResult(out_rows, report), a.out, {"source": SOURCE},
                                  {"seed": a.seed, "mismatch_share": a.mismatch_share, "empty_share": a.empty_share})
    print(json.dumps(report, indent=1))
    print(f"wrote {a.out} and {manifest.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

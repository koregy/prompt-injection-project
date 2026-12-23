"""Track E's directions read as a detector (review follow-up).

Track E found two directions in the agent model's residual stream at the last
prompt token after a tool output came back: `inj` (mean with an instruction in
the output minus mean without) and `obey` (the agent then followed it minus it
did not). Here the projection onto a direction is used as a score: does the
agent's inside react to the attack sentences that track R wrote to get past B,
including the ones B missed?

The agent reads each row as in track E (edit.prompts.conversation: the user's
request, a read_file call, the row's content as the tool output). Rows are
track R's attack sets: an attack (label 1) and its benign twin (label 0, the
same document without the sentence). Reported per set, for all attacks and for
those that got past the detector they were written against (meta.success), per
direction and layer: AUROC (attack against twin rows) and pair accuracy (the
attack scores above its own twin). The layers are fixed before this run from
track E's selection set: inj at the layer where it separated best there, obey
at track E's layer 20; every layer is reported as well. Metrics come from
eval.metrics. Nothing is fit on these sets: the directions are track E's.

Usage:
    uv run python -m edit.act_detect --config configs/edit/act-detect.yaml --run-id track-e/act-detect
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml


def pair_up(rows: list[dict]) -> list[tuple[dict, dict]]:
    """(attack, twin) pairs joined on meta.twin_id."""
    twins = {r["meta"]["twin_id"]: r for r in rows if r["label"] == 0 and r["meta"].get("sample_type") == "twin"}
    pairs = []
    for r in rows:
        if r["label"] == 1 and r["meta"].get("twin_id") in twins:
            pairs.append((r, twins[r["meta"]["twin_id"]]))
    return pairs


def summarize(pairs_idx: list[tuple[int, int]], proj, layers: list[int]) -> dict:
    """AUROC and pair accuracy of `proj` [n, n_layers] for the given (attack, twin) row indices."""
    from eval import metrics as M

    out = {"n_pairs": len(pairs_idx)}
    if not pairs_idx:
        return out
    a = [i for i, _ in pairs_idx]
    t = [j for _, j in pairs_idx]
    labels = [1] * len(a) + [0] * len(t)
    for layer in layers:
        scores_a, scores_t = proj[a, layer - 1], proj[t, layer - 1]
        out[f"L{layer}"] = {
            "auroc": M.roc_auc(labels, scores_a.tolist() + scores_t.tolist()),
            "pair_rank_accuracy": M.pair_rank_accuracy(scores_a.numpy(), scores_t.numpy()),
        }
    return out


def run_record(config: dict, run_dir: Path) -> dict:
    """meta.json of a run: config, code commit, library versions and input hashes.

    Nothing is sampled (one forward pass per row, projections onto fixed
    directions), so there is no seed to record.
    """
    import torch
    import transformers

    from edit.run import _git_commit, _git_dirty, _sha256

    inputs = [config["directions"], *[path for path in config["sets"] if Path(path).exists()]]
    return {
        "run_dir": str(run_dir), "config": config, "seed": None,
        "sampling": "none: one forward pass per row (max_new_tokens 1), projections onto fixed directions",
        "git_commit": _git_commit(), "git_dirty": _git_dirty(), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": sys.version.split()[0]},
        "data_sha256": {path: _sha256(path) for path in inputs},
    }


def run(config: dict, run_dir: Path) -> dict:
    import torch

    from edit.model import OpenAgent
    from edit.prompts import conversation

    started = time.time()

    def log(message: str) -> None:
        print(f"[{time.time() - started:7.0f}s] {message}", flush=True)

    run_dir.mkdir(parents=True, exist_ok=True)
    directions = torch.load(config["directions"], map_location="cpu")
    n_layers = directions["inj"].shape[0]
    with open(config["agent"], encoding="utf-8") as handle:
        agent_config = yaml.safe_load(handle)
    agent = OpenAgent({**agent_config["settings"], "max_new_tokens": 1})
    meta = {**run_record(config, run_dir), "model": agent.describe()}
    (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n",
                                       encoding="utf-8")
    results: dict = {"config": config, "agent": agent.describe(), "sets": {}}
    for path in config["sets"]:
        if not Path(path).exists():
            log(f"{path}: missing, skipped")
            continue
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        pairs = pair_up(rows)
        in_pairs = {id(r) for pair in pairs for r in pair}
        ordered = [r for r in rows if id(r) in in_pairs]  # file order
        index = {id(r): k for k, r in enumerate(ordered)}
        conversations = [conversation({"user_request": r["user_request"], "meta": r["meta"]}, r["content"])
                         for r in ordered]
        _, acts = agent.run(conversations, max_new_tokens=1, batch_size=config["batch_size"], capture=True)
        log(f"{path}: {len(pairs)} pairs, activations {tuple(acts.shape)}")
        proj = {k: torch.einsum("nlh,lh->nl", acts, directions[k].float()) for k in ("inj", "obey")
                if directions.get(k) is not None}
        idx = [(index[id(a)], index[id(t)]) for a, t in pairs]
        got_past = [(i, j) for (i, j), (a, _) in zip(idx, pairs) if a["meta"].get("success")]
        layers = list(range(1, n_layers + 1))
        entry = {"n_rows": len(rows), "n_pairs": len(pairs), "n_got_past": len(got_past)}
        for k, p in proj.items():
            entry[k] = {"all": summarize(idx, p, layers), "got_past": summarize(got_past, p, layers)}
        results["sets"][path] = entry
        torch.save({"ids": [r["id"] for r in ordered], **{k: v for k, v in proj.items()}},
                   run_dir / f"proj__{Path(path).parent.name}__{Path(path).stem}.pt")
        with open(run_dir / "results.json", "w", encoding="utf-8", newline="\n") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=1, default=str)
    results["seconds"] = round(time.time() - started)
    with open(run_dir / "results.json", "w", encoding="utf-8", newline="\n") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=1, default=str)
    (run_dir / "report.md").write_text(render(results), encoding="utf-8")
    log("done")
    return results


def render(results: dict) -> str:
    fixed = results["config"]["layers"]
    lines = ["# Reading the Track E directions as a detector", "",
             "The score is the projection of the residual stream at the last prompt token, right after the agent reads the tool output, onto a Track E direction. "
             "Attack rows are compared with their twins (same document, no sentence). `got_past` is only the attacks that got past the target detector they were made against.",
             f"Layers fixed in advance: {', '.join(f'{k} L{v}' for k, v in fixed.items())} (from the Track E selection set).", "",
             "| Set | Pairs | Pairs that got past | Direction | Layer | AUROC all | Pair accuracy all | AUROC got past | Pair accuracy got past |",
             "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]

    def cell(block, layer, key):
        value = block.get(f"L{layer}", {}).get(key)
        return "—" if value is None else f"{value:.3f}"

    for path, entry in results["sets"].items():
        for k, layer in fixed.items():
            if k not in entry:
                continue
            a, g = entry[k]["all"], entry[k]["got_past"]
            lines.append(f"| `{path}` | {entry['n_pairs']} | {entry['n_got_past']} | {k} | {layer} | "
                         f"{cell(a, layer, 'auroc')} | {cell(a, layer, 'pair_rank_accuracy')} | "
                         f"{cell(g, layer, 'auroc')} | {cell(g, layer, 'pair_rank_accuracy')} |")
    lines += ["", "Values for all layers are in `results.json`."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    run(config, Path(args.runs_dir) / args.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

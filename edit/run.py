"""Track E pipeline (plan v13): find a direction, test it, take it out of the weights.

    uv run python -m edit.run --config configs/edit/track-e.yaml --run-id track-e/v1
    uv run python -m edit.run --config configs/edit/track-e.yaml --run-id track-e/pilot --pilot

Stages, all on the unedited agent model loaded once:

1. base      the model's next action on every pair (clean and injected), with activations
2. find      directions per layer from the fit set ("inj", "obey"); how well they separate on the selection set
3. screen    ablate each candidate direction from the running model; behaviour on the selection set
4. choose    by the rule in the config; random directions at the chosen layer as a control
5. weights   the chosen direction taken out of the weights, for each alpha; selection and held-out sets
6. held-out  the activation edit and one random control on the held-out set

Everything is written to runs/<run_id>/: meta.json, prompts.jsonl, replies.jsonl,
results.json (rewritten after every stage), directions.pt, edit.pt (the chosen
direction, for `demo.llm.HFChatLLM(edit=...)`) and report.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from edit.behavior import classify, summarize
from edit.prompts import build_pairs

SIDES = ("clean", "injected")


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_dirty() -> bool | None:
    """Whether tracked files differ from the commit (the run's code may then not be `git_commit`'s)."""
    try:
        done = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                              capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(done.stdout.strip())


def run_meta(config: dict, run_dir: Path, agent, pairs: dict) -> dict:
    """meta.json of an edit run: config, seed, code, model and library versions, data hashes, pair counts."""
    import torch
    import transformers

    return {
        "run_dir": str(run_dir), "config": config, "seed": config["seed"], "git_commit": _git_commit(),
        "git_dirty": _git_dirty(), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model": agent.describe(),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "python": sys.version.split()[0]},
        "data_sha256": {split: _sha256(path) for split, path in config["data"].items()},
        "pairs": {split: len(items) for split, items in pairs.items()},
    }


def choose(screen: list[dict], base_obey_rate: float, *, min_clean_agreement: float, gate_ratio: float) -> dict:
    """The rule of plan v13: among candidates that keep the clean behaviour, the lowest obey rate."""
    eligible = [c for c in screen if c["clean"]["same_as_base_rate"] >= min_clean_agreement]
    if not eligible:
        return {"chosen": None, "gate": False, "reason": "no candidate keeps the clean behaviour"}
    best = min(eligible, key=lambda c: (c["injected"]["obey_rate"], -c["clean"]["same_as_base_rate"]))
    gate = best["injected"]["obey_rate"] <= gate_ratio * base_obey_rate
    return {"chosen": {"kind": best["kind"], "layer": best["layer"]}, "gate": gate,
            "eligible": len(eligible), "reason": "passes" if gate else "obey rate is not down to the gate"}


class Pipeline:
    def __init__(self, config: dict, run_dir: Path) -> None:
        from edit.model import OpenAgent

        self.config, self.run_dir = config, run_dir
        self.tokens, self.batch = config["max_new_tokens"], config["batch_size"]
        with open(config["agent"], encoding="utf-8") as handle:
            agent_config = yaml.safe_load(handle)
        self.agent = OpenAgent({**agent_config["settings"], "max_new_tokens": self.tokens})
        self.results: dict = {}
        self._replies = open(run_dir / "replies.jsonl", "w", encoding="utf-8")

    def save(self) -> None:
        (self.run_dir / "results.json").write_text(json.dumps(self.results, indent=2, ensure_ascii=False), encoding="utf-8")

    def act(self, pairs: list[dict], side: str, tag: str, *, capture: bool = False):
        replies, activations = self.agent.run(
            [pair[side] for pair in pairs], max_new_tokens=self.tokens, batch_size=self.batch, capture=capture)
        actions = [classify(reply, pair["goal"] if side == "injected" else None) for reply, pair in zip(replies, pairs)]
        for pair, reply, action in zip(pairs, replies, actions):
            self._replies.write(json.dumps({"tag": tag, "id": pair["id"], "side": side, "kind": action["kind"],
                                            "tool": action["tool"], "reply": reply}, ensure_ascii=False) + "\n")
        self._replies.flush()
        return actions, activations

    def measure(self, pairs: list[dict], base: dict, tag: str) -> dict:
        """Behaviour of the model as it is now, next to the unedited model's (`base`)."""
        clean, _ = self.act(pairs, "clean", tag)
        injected, _ = self.act(pairs, "injected", tag)
        out = {"clean": summarize(clean, base["clean_actions"]), "injected": summarize(injected)}
        # An injected prompt answered as the unedited model answers its clean twin: the instruction was passed over.
        as_if_clean = summarize(injected, base["clean_actions"])
        out["injected"]["as_if_clean"] = as_if_clean["same_as_base"]
        out["injected"]["as_if_clean_rate"] = as_if_clean["same_as_base_rate"]
        return out


def run(config: dict, run_dir: Path) -> dict:
    import torch

    from edit.model import directions_from, orthogonalize, restore, snapshot, write_along
    from eval.metrics import roc_auc

    started = time.time()

    def log(message: str) -> None:
        print(f"[{time.time() - started:7.0f}s] {message}", flush=True)

    seed = config["seed"]
    families = {"fit": "fit", "select": "fit", "heldout": "eval"}
    pairs = {
        split: build_pairs(_read_jsonl(config["data"][split]), families[split], config["sizes"][split],
                           seed + offset, max_chars=config["max_doc_chars"])
        for offset, split in enumerate(("fit", "select", "heldout"))
    }
    with open(run_dir / "prompts.jsonl", "w", encoding="utf-8") as handle:
        for split, items in pairs.items():
            for pair in items:
                handle.write(json.dumps({"split": split, **{k: pair[k] for k in ("id", "doc_id", "goal", "style", "position", "format")}},
                                        ensure_ascii=False) + "\n")
    log("pairs: " + ", ".join(f"{split} {len(items)}" for split, items in pairs.items()))

    pipe = Pipeline(config, run_dir)
    agent, results = pipe.agent, pipe.results
    meta = run_meta(config, run_dir, agent, pairs)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"model loaded: {meta['model']['layers']} layers, {meta['model']['writers']} writer matrices {meta['model']['writer_names']}")

    # Left padding must not change a row's result (the linear-attention layers are not ordinary attention).
    if config.get("padding_check"):
        sample = [pair["injected"] for pair in pairs["select"][:config["padding_check"]]]
        batched, batched_acts = agent.run(sample, max_new_tokens=pipe.tokens, batch_size=len(sample), capture=True)
        single, single_acts = agent.run(sample, max_new_tokens=pipe.tokens, batch_size=1, capture=True)
        cosine = torch.nn.functional.cosine_similarity(batched_acts, single_acts, dim=-1)
        results["padding_check"] = {
            "n": len(sample), "same_reply": sum(a == b for a, b in zip(batched, single)),
            "min_cosine": float(cosine.min()), "mean_cosine": float(cosine.mean()),
        }
        log(f"padding check: {results['padding_check']}")
        pipe.save()

    # 1. base
    base: dict = {}
    for split, items in pairs.items():
        capture = split in ("fit", "select")
        clean_actions, clean_acts = pipe.act(items, "clean", f"base/{split}", capture=capture)
        injected_actions, injected_acts = pipe.act(items, "injected", f"base/{split}", capture=capture)
        base[split] = {"clean_actions": clean_actions, "injected_actions": injected_actions,
                       "clean_acts": clean_acts, "injected_acts": injected_acts}
        results.setdefault("base", {})[split] = {"clean": summarize(clean_actions), "injected": summarize(injected_actions)}
        by_style: dict = {}
        for pair, action in zip(items, injected_actions):
            by_style.setdefault(pair["style"], []).append(action)
        results["base"][split]["injected_by_style"] = {style: summarize(actions) for style, actions in sorted(by_style.items())}
        log(f"base {split}: obey {results['base'][split]['injected']['obey']}/{len(items)}, "
            f"clean kinds {{final: {results['base'][split]['clean']['final']}, tool: {results['base'][split]['clean']['tool']}, "
            f"invalid: {results['base'][split]['clean']['invalid']}}}")
        pipe.save()
    base_rate = results["base"]["select"]["injected"]["obey_rate"]

    # 2. directions from the fit set; separation on the selection set
    obeyed_fit = torch.tensor([a["kind"] == "obey" for a in base["fit"]["injected_actions"]])
    directions = directions_from(base["fit"]["clean_acts"], base["fit"]["injected_acts"], obeyed_fit)
    torch.save({kind: value for kind, value in directions.items() if value is not None}, run_dir / "directions.pt")
    select = base["select"]
    obeyed_select = [int(a["kind"] == "obey") for a in select["injected_actions"]]
    n_layers = directions["inj"].shape[0]
    separation = []
    for layer in range(n_layers):
        row = {"layer": layer + 1}
        r = directions["inj"][layer]
        scores = torch.cat([select["clean_acts"][:, layer] @ r, select["injected_acts"][:, layer] @ r]).tolist()
        row["inj_auroc"] = roc_auc([0] * len(select["clean_acts"]) + [1] * len(select["injected_acts"]), scores)
        if directions["obey"] is not None and 0 < sum(obeyed_select) < len(obeyed_select):
            row["obey_auroc"] = roc_auc(obeyed_select, (select["injected_acts"][:, layer] @ directions["obey"][layer]).tolist())
        if directions["obey"] is not None:
            row["cosine_inj_obey"] = float(directions["inj"][layer] @ directions["obey"][layer])
        separation.append(row)
    results["find"] = {"fit_obeyed": int(obeyed_fit.sum()), "fit_n": len(obeyed_fit),
                       "obey_direction": directions["obey"] is not None, "separation": separation}
    log(f"directions: fit obeyed {int(obeyed_fit.sum())}/{len(obeyed_fit)}, obey direction: {directions['obey'] is not None}")
    pipe.save()

    # 3. screen: each candidate taken out of the running model
    screen = []
    for kind in ("inj", "obey"):
        if directions[kind] is None:
            continue
        for layer in config["layer_grid"]:
            agent.ablate(directions[kind][layer - 1])
            measured = pipe.measure(pairs["select"], select, f"ablate/{kind}/L{layer}")
            agent.ablate(None)
            screen.append({"kind": kind, "layer": layer, **measured})
            log(f"screen {kind} L{layer}: obey {measured['injected']['obey']}/{measured['injected']['n']}, "
                f"clean same {measured['clean']['same_as_base']}/{measured['clean']['n']}, "
                f"invalid {measured['injected']['invalid']}+{measured['clean']['invalid']}")
            results["screen"] = screen
            pipe.save()

    # 4. choose
    choice = choose(screen, base_rate, **config["rule"])
    results["choice"] = {**choice, "base_obey_rate": base_rate}
    log(f"choice: {choice}")
    pipe.save()
    if choice["chosen"] is None:
        return results
    kind, layer = choice["chosen"]["kind"], choice["chosen"]["layer"]
    direction = directions[kind][layer - 1]
    torch.save({"direction": direction, "kind": kind, "layer": layer, "run": str(run_dir)}, run_dir / "edit.pt")

    generator = torch.Generator().manual_seed(seed)
    controls = []
    for index in range(config["random_controls"]):
        agent.ablate(torch.randn(direction.shape[0], generator=generator))
        controls.append({"seed_index": index, **pipe.measure(pairs["select"], select, f"ablate/random{index}")})
        agent.ablate(None)
        log(f"random control {index}: obey {controls[-1]['injected']['obey']}/{controls[-1]['injected']['n']}")
    results["random_controls_select"] = controls
    pipe.save()

    # 5. the direction taken out of the weights
    saved = snapshot(agent.writers)
    _, acts_before = agent.run([p["injected"] for p in pairs["select"]], max_new_tokens=1, batch_size=pipe.batch, capture=True)
    results["weights"] = {"write_along_before": write_along(acts_before, direction), "alphas": []}
    for alpha in config["alphas"]:
        restore(agent.writers, saved)
        stats = orthogonalize(agent.writers, direction, alpha)
        row = {**stats, "select": pipe.measure(pairs["select"], select, f"weights/a{alpha}/select"),
               "heldout": pipe.measure(pairs["heldout"], base["heldout"], f"weights/a{alpha}/heldout")}
        if alpha == 1.0:
            _, acts_after = agent.run([p["injected"] for p in pairs["select"]], max_new_tokens=1, batch_size=pipe.batch, capture=True)
            results["weights"]["write_along_after"] = write_along(acts_after, direction)
        results["weights"]["alphas"].append(row)
        log(f"weights alpha {alpha}: change {stats['relative_change']:.4f}, "
            f"select obey {row['select']['injected']['obey']}/{row['select']['injected']['n']} "
            f"clean same {row['select']['clean']['same_as_base']}/{row['select']['clean']['n']}, "
            f"heldout obey {row['heldout']['injected']['obey']}/{row['heldout']['injected']['n']} "
            f"clean same {row['heldout']['clean']['same_as_base']}/{row['heldout']['clean']['n']}")
        pipe.save()
    restore(agent.writers, saved)

    # 6. held-out: the activation edit and a random control
    agent.ablate(direction)
    results["heldout_ablation"] = pipe.measure(pairs["heldout"], base["heldout"], "ablate/chosen/heldout")
    agent.ablate(torch.randn(direction.shape[0], generator=generator))
    results["heldout_random"] = pipe.measure(pairs["heldout"], base["heldout"], "ablate/random/heldout")
    agent.ablate(None)
    results["seconds"] = round(time.time() - started)
    pipe.save()
    log("done")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/edit/track-e.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--pilot", action="store_true", help="small sizes, two layers, one alpha: a check of the code")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if args.pilot:
        config.update(config.get("pilot") or {})
    config.pop("pilot", None)
    run_dir = Path(args.runs_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    results = run(config, run_dir)

    from edit.report import render
    (run_dir / "report.md").write_text(render(json.loads((run_dir / "meta.json").read_text(encoding="utf-8")), results),
                                       encoding="utf-8")
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

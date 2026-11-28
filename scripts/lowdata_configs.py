"""Write the train and guard configs of the low-data runs (plan v8, stage 1c).

Each config is the stage-1b config of its condition (configs/train/D-basic.yaml,
configs/train/Q-head-prompt.yaml and their guard configs) with only these keys
changed: run_id, train_files (one subset from scripts/lowdata_subsets.py),
epochs (by size, so both conditions take the same optimizer steps), seed (the
subset seed), checkpoint: last (no selection on validation), and in the guard
config the adapter and head paths.

    uv run python scripts/lowdata_configs.py            # 100 and 1,000 samples
    uv run python scripts/lowdata_configs.py --sizes 300 3000
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("D-basic", "Q-head-prompt")
EPOCHS = {100: 20, 1000: 4}  # 140 and 252 optimizer steps at batch 16
SEEDS = (0, 1, 2)


def run_id(condition: str, n: int, seed: int) -> str:
    return f"LD-{condition}-n{n}-s{seed}"


def train_config(base: dict, condition: str, n: int, seed: int, epochs: int) -> dict:
    config = {k: v for k, v in base.items() if k != "notes"}
    config.update(
        run_id=run_id(condition, n, seed),
        train_files=[f"data/processed/s-labs-lowdata/n{n}-s{seed}.jsonl"],
        epochs=epochs,
        seed=seed,
        checkpoint="last",
        evals_per_epoch=1,  # unused with checkpoint: last
    )
    return config


def guard_config(base: dict, condition: str, n: int, seed: int) -> dict:
    config = copy.deepcopy(base)
    settings = config["backend"]["settings"]
    settings["adapter"] = f"runs/{run_id(condition, n, seed)}/adapter"
    if "head" in settings:
        settings["head"] = f"runs/{run_id(condition, n, seed)}/head.pt"
    return config


def dump(path: Path, header: str, config: dict) -> None:
    text = header + yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 1000])
    parser.add_argument("--epochs", type=int, nargs="+", help="one per size; default from EPOCHS")
    args = parser.parse_args()
    epochs = args.epochs or [EPOCHS[n] for n in args.sizes]
    for condition in CONDITIONS:
        base_train = yaml.safe_load((ROOT / f"configs/train/{condition}.yaml").read_text(encoding="utf-8"))
        base_guard = yaml.safe_load((ROOT / f"configs/guard/{condition}.yaml").read_text(encoding="utf-8"))
        for n, ep in zip(args.sizes, epochs):
            for seed in SEEDS:
                name = run_id(condition, n, seed)
                header = (f"# Low-data run (plan v8, stage 1c), written by scripts/lowdata_configs.py from\n"
                          f"# configs/train/{condition}.yaml: {n} samples, subset seed = training seed = {seed},\n"
                          f"# {ep} epochs, last checkpoint (no selection on validation).\n")
                dump(ROOT / f"configs/train/{name}.yaml", header, train_config(base_train, condition, n, seed, ep))
                header = (f"# Guard for {name}, written by scripts/lowdata_configs.py from\n"
                          f"# configs/guard/{condition}.yaml (adapter/head paths changed only).\n")
                dump(ROOT / f"configs/guard/{name}.yaml", header, guard_config(base_guard, condition, n, seed))
                print(name)


if __name__ == "__main__":
    main()

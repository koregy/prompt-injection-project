"""Track W correctness proof: two LoRA adapters add the SAME weight update.

The gate's real guarantee is exact, not approximate: at alpha = 1 the merged
rank-2r adapter's update (1 - alpha) dW_a + alpha dW_b must equal D's own
update dW_b for every module, in exact (float64) arithmetic. The bf16 forward
pass of a rank-2r adapter and a rank-r adapter differ by small amounts on the
decision boundary even when this holds (a wider contraction reduces in a
different order), so the forward-score check only asks that no decision flips;
this script is the exact part.

For each module it compares scaling * (B @ A) of the two adapters in float64,
each with its own scaling = lora_alpha / r, and reports the largest absolute
difference over all modules. Exit status is 1 if it exceeds --tol.

    uv run python scripts/track_w_identity.py --a <merged adapter dir> \
        --b <reference adapter dir> [--tol 1e-6] [--out identity.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train.merge_weights import ADAPTER_CONFIG, ADAPTER_WEIGHTS, lora_delta  # noqa: E402


def _scaling(adapter_dir: Path) -> float:
    cfg = json.loads((adapter_dir / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    return float(cfg["lora_alpha"]) / float(cfg["r"])


def compare_deltas(dir_a: str | Path, dir_b: str | Path) -> dict:
    from safetensors.torch import load_file

    dir_a, dir_b = Path(dir_a), Path(dir_b)
    state_a = load_file(str(dir_a / ADAPTER_WEIGHTS))
    state_b = load_file(str(dir_b / ADAPTER_WEIGHTS))
    scale_a, scale_b = _scaling(dir_a), _scaling(dir_b)
    mods_a = sorted({k.rsplit(".lora_", 1)[0] for k in state_a})
    mods_b = sorted({k.rsplit(".lora_", 1)[0] for k in state_b})
    if mods_a != mods_b:
        raise ValueError(f"adapters target different modules ({len(mods_a)} vs {len(mods_b)})")
    worst, worst_module = 0.0, None
    for module in mods_a:
        delta_a = lora_delta(state_a, module, scale_a)
        delta_b = lora_delta(state_b, module, scale_b)
        diff = (delta_a - delta_b).abs().max().item()
        if diff > worst:
            worst, worst_module = diff, module
    return {"a": str(dir_a), "b": str(dir_b), "scaling_a": scale_a, "scaling_b": scale_b,
            "n_modules": len(mods_a), "max_abs_delta_diff": worst, "max_abs_delta_diff_module": worst_module}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--a", required=True, help="adapter whose update should match --b (e.g. merged alpha=1)")
    p.add_argument("--b", required=True, help="reference adapter (e.g. D)")
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--out")
    args = p.parse_args(argv)
    result = compare_deltas(args.a, args.b)
    ok = result["max_abs_delta_diff"] <= args.tol
    result.update(tol=args.tol, passed=ok)
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

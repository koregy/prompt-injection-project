"""Interpolate two trained models in weight space (plan v12, tracks W and R). No training.

Two cases:

lora      Two LoRA adapters on the same base model (e.g. D-noreq and D, same
          rank, same targets). The result is ONE adapter of rank r_a + r_b whose
          update is exactly (1 - alpha) * dW_a + alpha * dW_b:

              A' = [A_a; A_b]                          (rows: rank)
              B' = [(1 - alpha) * B_a, alpha * B_b]    (columns: rank)
              B' A' = (1 - alpha) B_a A_a + alpha B_b A_b

          with the scaling lora_alpha / r kept identical (lora_alpha is doubled
          with the rank). There are no cross terms; A and B are never averaged
          separately (that would give ((1-a)B_a + aB_b)((1-a)A_a + aA_b), which
          is not an interpolation of the updates). alpha = 0 gives model a's
          update, alpha = 1 model b's (exactly: the other half is multiplied by 0).
          Only plain LoRA is accepted: DoRA, rsLoRA, rank/alpha patterns,
          modules_to_save, trainable tokens, LoRA biases or any tensor that is
          not lora_A / lora_B stop the merge with an error.

encoder   Two full checkpoints of the same architecture (e.g. two ModernBERT
          classifiers): W = (1 - alpha) * W_a + alpha * W_b for every floating
          tensor, the classification head included. Integer buffers must be
          equal and are copied. config.json (apart from bookkeeping fields) and
          every non-weight file (tokenizer) must be identical in both folders.

    uv run python -m train.merge_weights lora --a <adapter dir a> --b <adapter dir b> --alpha 0.5 --out <dir>
    uv run python -m train.merge_weights encoder --a <model dir a> --b <model dir b> --alpha 0.5 --out <dir>

The config checks import nothing heavy; torch and safetensors are imported
inside the functions that touch tensors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

LORA_A, LORA_B = ".lora_A.weight", ".lora_B.weight"
ADAPTER_CONFIG, ADAPTER_WEIGHTS = "adapter_config.json", "adapter_model.safetensors"

# Config keys that must be false / empty / None for plain LoRA.
_MUST_BE_EMPTY = (
    "use_dora", "use_rslora", "modules_to_save", "rank_pattern", "alpha_pattern", "lora_bias",
    "trainable_token_indices", "target_parameters", "layer_replication", "use_qalora", "use_bdlora",
    "alora_invocation_tokens",
)
# Config keys that must agree between the two adapters.
_MUST_MATCH = (
    "peft_type", "r", "lora_alpha", "base_model_name_or_path", "revision", "bias", "fan_in_fan_out",
    "layers_to_transform", "layers_pattern", "exclude_modules", "task_type",
)
# Encoder config fields that may differ between two checkpoints of one model.
_ENCODER_CONFIG_IGNORED = ("_name_or_path", "transformers_version")
_ENCODER_WEIGHT_FILES = ("model.safetensors", "model.safetensors.index.json")
# tokenizer_config.json / special_tokens_map.json carry loader metadata that a
# continue-trained checkpoint rewrites (padding side, truncation, name_or_path);
# compared as JSON with those keys dropped. tokenizer.json (the tokenizer itself)
# is not in this set and must still match byte for byte.
_LENIENT_JSON_SIDE = ("tokenizer_config.json", "special_tokens_map.json")
_JSON_SIDE_IGNORED = frozenset((
    "name_or_path", "_name_or_path", "transformers_version", "is_local",
    "max_length", "stride", "padding_side", "truncation_side",
    "truncation_strategy", "pad_token_type_id",
))


def _json_side_equal(path_a: Path, path_b: Path) -> bool:
    """Two JSON side files equal once loader-metadata and null-valued keys drop.

    A null-valued key is treated as absent, so a key present as null in one file
    and missing in the other (how different transformers saves differ) is not a
    difference; a null against a real value still is.
    """
    def strip(d: dict) -> dict:
        return {k: v for k, v in d.items() if k not in _JSON_SIDE_IGNORED and v is not None}
    return strip(json.loads(path_a.read_text(encoding="utf-8"))) == \
        strip(json.loads(path_b.read_text(encoding="utf-8")))


class MergeError(ValueError):
    """The two inputs cannot be interpolated as asked."""


def _check_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise MergeError(f"alpha must be in [0, 1], got {alpha}")
    return alpha


# --------------------------------------------------------------------------
# LoRA
# --------------------------------------------------------------------------

def check_plain_lora_config(config: dict, name: str = "adapter") -> None:
    """Refuse anything but a plain LoRA adapter (see the module docstring)."""
    if config.get("peft_type") != "LORA":
        raise MergeError(f"{name}: peft_type is {config.get('peft_type')!r}, expected 'LORA'")
    for key in _MUST_BE_EMPTY:
        if config.get(key):
            raise MergeError(f"{name}: {key} = {config[key]!r}; only plain LoRA can be merged")
    if config.get("bias", "none") != "none":
        raise MergeError(f"{name}: bias = {config['bias']!r}; only bias 'none' can be merged")
    r = config.get("r")
    if not isinstance(r, int) or isinstance(r, bool) or r < 1:
        raise MergeError(f"{name}: r = {r!r} is not a positive integer")
    if not isinstance(config.get("lora_alpha"), (int, float)) or config["lora_alpha"] <= 0:
        raise MergeError(f"{name}: lora_alpha = {config.get('lora_alpha')!r}")


def _targets(config: dict):
    t = config.get("target_modules")
    return sorted(t) if isinstance(t, (list, tuple, set)) else t


def merged_lora_config(config_a: dict, config_b: dict) -> dict:
    """Config of the concatenated adapter: rank r_a + r_b, same scaling lora_alpha / r."""
    check_plain_lora_config(config_a, "adapter a")
    check_plain_lora_config(config_b, "adapter b")
    for key in _MUST_MATCH:
        if config_a.get(key) != config_b.get(key):
            raise MergeError(f"{key} differs: {config_a.get(key)!r} vs {config_b.get(key)!r}")
    if _targets(config_a) != _targets(config_b):
        raise MergeError(f"target_modules differ: {_targets(config_a)} vs {_targets(config_b)}")
    r = config_a["r"]
    merged = dict(config_b)
    merged["r"] = 2 * r
    # scaling = lora_alpha / r must stay the same: double lora_alpha with the rank.
    merged["lora_alpha"] = 2 * config_a["lora_alpha"]
    merged["inference_mode"] = True
    return merged


def lora_modules(state: dict) -> list[str]:
    """Module prefixes of a LoRA state dict; every key must be one module's lora_A or lora_B."""
    prefixes_a, prefixes_b = set(), set()
    for key in state:
        if key.endswith(LORA_A):
            prefixes_a.add(key[: -len(LORA_A)])
        elif key.endswith(LORA_B):
            prefixes_b.add(key[: -len(LORA_B)])
        else:
            raise MergeError(f"tensor {key!r} is not a lora_A / lora_B weight; only plain LoRA can be merged")
    if prefixes_a != prefixes_b:
        raise MergeError(f"modules without both lora_A and lora_B: {sorted(prefixes_a ^ prefixes_b)[:5]}")
    return sorted(prefixes_a)


def check_lora_state(state: dict, r: int, name: str = "adapter") -> list[str]:
    modules = lora_modules(state)
    if not modules:
        raise MergeError(f"{name}: no LoRA weights")
    for m in modules:
        a, b = state[m + LORA_A], state[m + LORA_B]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != r or b.shape[1] != r:
            raise MergeError(f"{name}: {m}: lora_A {tuple(a.shape)} / lora_B {tuple(b.shape)} do not have rank {r}")
    return modules


def concat_lora_state(state_a: dict, state_b: dict, alpha: float, r: int) -> dict:
    """State dict of the rank-2r adapter whose update is (1 - alpha) dW_a + alpha dW_b."""
    import torch

    alpha = _check_alpha(alpha)
    modules = check_lora_state(state_a, r, "adapter a")
    if check_lora_state(state_b, r, "adapter b") != modules:
        raise MergeError("the two adapters target different modules")
    out = {}
    for m in modules:
        a1, a2 = state_a[m + LORA_A], state_b[m + LORA_A]
        b1, b2 = state_a[m + LORA_B], state_b[m + LORA_B]
        if a1.shape != a2.shape or b1.shape != b2.shape:
            raise MergeError(f"{m}: shapes differ ({tuple(a1.shape)}, {tuple(b1.shape)}) vs "
                             f"({tuple(a2.shape)}, {tuple(b2.shape)})")
        if a1.dtype != a2.dtype or b1.dtype != b2.dtype:
            raise MergeError(f"{m}: dtypes differ")
        out[m + LORA_A] = torch.cat([a1, a2], dim=0).contiguous()
        out[m + LORA_B] = torch.cat([(1.0 - alpha) * b1, alpha * b2], dim=1).to(b1.dtype).contiguous()
    return out


def lora_delta(state: dict, module: str, scaling: float):
    """scaling * B @ A of one module (float64), the weight update the adapter adds."""
    a = state[module + LORA_A].double()
    b = state[module + LORA_B].double()
    return scaling * (b @ a)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prepare_out(out: Path, sources: list[Path]) -> None:
    resolved = out.resolve()
    if any(resolved == s.resolve() for s in sources):
        raise MergeError(f"{out} is one of the inputs")
    if out.exists() and any(out.iterdir()):
        raise MergeError(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)


def interpolate_lora(dir_a: str | Path, dir_b: str | Path, alpha: float, out: str | Path) -> dict:
    """Write the concatenated adapter for (1 - alpha) * a + alpha * b to `out`; return its merge info."""
    from safetensors.torch import load_file, save_file

    alpha = _check_alpha(alpha)
    dir_a, dir_b, out = Path(dir_a), Path(dir_b), Path(out)
    config_a = json.loads((dir_a / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    config_b = json.loads((dir_b / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    config = merged_lora_config(config_a, config_b)
    extra = [p.name for d in (dir_a, dir_b) for p in d.iterdir()
             if p.suffix in (".safetensors", ".bin", ".pt") and p.name != ADAPTER_WEIGHTS]
    if extra:
        raise MergeError(f"unexpected weight files next to the adapters: {extra}")
    state = concat_lora_state(load_file(str(dir_a / ADAPTER_WEIGHTS)), load_file(str(dir_b / ADAPTER_WEIGHTS)),
                              alpha, config_a["r"])
    _prepare_out(out, [dir_a, dir_b])
    save_file(state, str(out / ADAPTER_WEIGHTS), metadata={"format": "pt"})
    (out / ADAPTER_CONFIG).write_text(json.dumps(config, indent=2), encoding="utf-8")
    info = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": "lora",
        "formula": "dW = (1 - alpha) * dW_a + alpha * dW_b; A' = [A_a; A_b], B' = [(1 - alpha) B_a, alpha B_b]",
        "alpha": alpha,
        "a": str(dir_a), "a_sha256": _sha256(dir_a / ADAPTER_WEIGHTS),
        "b": str(dir_b), "b_sha256": _sha256(dir_b / ADAPTER_WEIGHTS),
        "rank": config["r"], "lora_alpha": config["lora_alpha"],
        "scaling": config["lora_alpha"] / config["r"],
        "n_modules": len(state) // 2,
    }
    (out / "merge_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


# --------------------------------------------------------------------------
# Full encoder checkpoints
# --------------------------------------------------------------------------

def interpolate_state(state_a: dict, state_b: dict, alpha: float) -> dict:
    """(1 - alpha) * a + alpha * b for every floating tensor; other tensors must be equal."""
    import torch

    alpha = _check_alpha(alpha)
    if state_a.keys() != state_b.keys():
        diff = sorted(set(state_a) ^ set(state_b))
        raise MergeError(f"the checkpoints have different tensors, e.g. {diff[:5]}")
    out = {}
    for key, ta in state_a.items():
        tb = state_b[key]
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            raise MergeError(f"{key}: {tuple(ta.shape)} {ta.dtype} vs {tuple(tb.shape)} {tb.dtype}")
        if ta.is_floating_point():
            mixed = (1.0 - alpha) * ta.double() + alpha * tb.double()
            out[key] = mixed.to(ta.dtype).contiguous()
        else:
            if not torch.equal(ta, tb):
                raise MergeError(f"{key}: non-floating tensors differ")
            out[key] = ta.clone().contiguous()
    return out


def _load_model_weights(model_dir: Path) -> dict:
    from safetensors.torch import load_file

    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise MergeError(f"{model_dir}: no .safetensors weights")
    if (model_dir / "pytorch_model.bin").exists():
        raise MergeError(f"{model_dir}: has pytorch_model.bin as well; expected safetensors only")
    state: dict = {}
    for f in files:
        part = load_file(str(f))
        if state.keys() & part.keys():
            raise MergeError(f"{f}: repeats tensors of another shard")
        state.update(part)
    return state


def check_encoder_configs(config_a: dict, config_b: dict) -> None:
    strip = lambda c: {k: v for k, v in c.items() if k not in _ENCODER_CONFIG_IGNORED}  # noqa: E731
    a, b = strip(config_a), strip(config_b)
    if a != b:
        keys = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        raise MergeError(f"config.json differs in {keys}")


def interpolate_encoder(dir_a: str | Path, dir_b: str | Path, alpha: float, out: str | Path) -> dict:
    """Write (1 - alpha) * a + alpha * b (all weights, head included) as a model folder."""
    from safetensors.torch import save_file

    alpha = _check_alpha(alpha)
    dir_a, dir_b, out = Path(dir_a), Path(dir_b), Path(out)
    config_a = json.loads((dir_a / "config.json").read_text(encoding="utf-8"))
    config_b = json.loads((dir_b / "config.json").read_text(encoding="utf-8"))
    check_encoder_configs(config_a, config_b)
    side_files = sorted(p.name for p in dir_a.iterdir()
                        if p.is_file() and p.suffix != ".safetensors" and p.name not in _ENCODER_WEIGHT_FILES)
    side_b = sorted(p.name for p in dir_b.iterdir()
                    if p.is_file() and p.suffix != ".safetensors" and p.name not in _ENCODER_WEIGHT_FILES)
    if side_files != side_b:
        raise MergeError(f"the folders hold different files: {sorted(set(side_files) ^ set(side_b))}")
    for name in side_files:
        if name == "config.json":
            continue  # compared leniently by check_encoder_configs above
        if name in _LENIENT_JSON_SIDE:
            if not _json_side_equal(dir_a / name, dir_b / name):
                raise MergeError(f"{name} differs between the two folders (beyond loader metadata)")
        elif _sha256(dir_a / name) != _sha256(dir_b / name):
            raise MergeError(f"{name} differs between the two folders")
    state = interpolate_state(_load_model_weights(dir_a), _load_model_weights(dir_b), alpha)
    _prepare_out(out, [dir_a, dir_b])
    save_file(state, str(out / "model.safetensors"), metadata={"format": "pt"})
    for name in side_files:
        shutil.copyfile(dir_a / name, out / name)
    info = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": "encoder",
        "formula": "W = (1 - alpha) * W_a + alpha * W_b (every floating tensor, head included)",
        "alpha": alpha,
        "a": str(dir_a), "b": str(dir_b),
        "n_tensors": len(state),
    }
    (out / "merge_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m train.merge_weights", description=__doc__.split("\n\n")[0])
    p.add_argument("kind", choices=("lora", "encoder"))
    p.add_argument("--a", required=True, help="model at alpha = 0")
    p.add_argument("--b", required=True, help="model at alpha = 1")
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    fn = interpolate_lora if args.kind == "lora" else interpolate_encoder
    try:
        info = fn(args.a, args.b, args.alpha, args.out)
    except MergeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

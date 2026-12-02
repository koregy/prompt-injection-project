"""train.merge_weights: config checks (no torch) and tensor checks (torch; skipped without it)."""
import json

import pytest

from train import merge_weights as mw

BASE_CONFIG = {
    "peft_type": "LORA", "r": 4, "lora_alpha": 8, "base_model_name_or_path": "Qwen/Qwen3.5-4B",
    "revision": None, "bias": "none", "fan_in_fan_out": False, "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"], "use_dora": False, "use_rslora": False,
    "modules_to_save": None, "rank_pattern": {}, "alpha_pattern": {}, "lora_bias": False,
    "layers_to_transform": None, "layers_pattern": None, "exclude_modules": None, "task_type": None,
    "trainable_token_indices": None, "target_parameters": None, "inference_mode": True,
}


def cfg(**changes):
    return {**BASE_CONFIG, **changes}


# ---------------------------------------------------------------- configs (no torch)

def test_json_side_equal_ignores_loader_metadata(tmp_path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps({"model_input_names": ["input_ids"], "name_or_path": "runs/B/model"}),
                 encoding="utf-8")
    # same tokenizer settings, but continue-training rewrote loader metadata
    b.write_text(json.dumps({"model_input_names": ["input_ids"], "name_or_path": "runs/B-adv/model",
                             "padding_side": "right", "truncation_side": "right", "max_length": 2048}),
                 encoding="utf-8")
    assert mw._json_side_equal(a, b)
    # a key present as null in one file and absent in the other is not a difference
    a.write_text(json.dumps({"model_input_names": ["input_ids"], "extra": None}), encoding="utf-8")
    b.write_text(json.dumps({"model_input_names": ["input_ids"]}), encoding="utf-8")
    assert mw._json_side_equal(a, b)
    # a real difference (a changed special token) is not ignored
    a.write_text(json.dumps({"model_input_names": ["input_ids"]}), encoding="utf-8")
    b.write_text(json.dumps({"model_input_names": ["input_ids", "attention_mask"]}), encoding="utf-8")
    assert not mw._json_side_equal(a, b)



def test_merged_config_doubles_rank_and_alpha_keeps_scaling():
    merged = mw.merged_lora_config(cfg(), cfg(target_modules=["v_proj", "q_proj"]))
    assert merged["r"] == 8 and merged["lora_alpha"] == 16
    assert merged["lora_alpha"] / merged["r"] == BASE_CONFIG["lora_alpha"] / BASE_CONFIG["r"]


@pytest.mark.parametrize("change", [
    {"use_dora": True}, {"use_rslora": True}, {"modules_to_save": ["score"]},
    {"rank_pattern": {"q_proj": 8}}, {"alpha_pattern": {"q_proj": 2}}, {"lora_bias": True},
    {"bias": "all"}, {"peft_type": "IA3"}, {"trainable_token_indices": [1, 2]}, {"r": 0},
])
def test_non_plain_lora_is_refused(change):
    with pytest.raises(mw.MergeError):
        mw.merged_lora_config(cfg(**change), cfg())
    with pytest.raises(mw.MergeError):
        mw.merged_lora_config(cfg(), cfg(**change))


@pytest.mark.parametrize("change", [
    {"r": 8}, {"lora_alpha": 16}, {"base_model_name_or_path": "other"}, {"target_modules": ["q_proj"]},
    {"fan_in_fan_out": True},
])
def test_mismatched_configs_are_refused(change):
    with pytest.raises(mw.MergeError):
        mw.merged_lora_config(cfg(), cfg(**change))


def test_encoder_configs_ignore_bookkeeping_only():
    a = {"architectures": ["ModernBertForSequenceClassification"], "num_labels": 2, "_name_or_path": "x"}
    mw.check_encoder_configs(a, {**a, "_name_or_path": "y", "transformers_version": "5"})
    with pytest.raises(mw.MergeError):
        mw.check_encoder_configs(a, {**a, "num_labels": 3})


def test_alpha_outside_unit_interval_is_refused():
    for bad in (-0.1, 1.5):
        with pytest.raises(mw.MergeError):
            mw._check_alpha(bad)


# ---------------------------------------------------------------- tensors (torch)

MODULES = ("m.layers.0.q_proj", "m.layers.0.v_proj", "m.layers.1.q_proj")


def random_lora(torch, seed, r=4, d_in=12, d_out=10, dtype=None):
    g = torch.Generator().manual_seed(seed)
    dtype = dtype or torch.float32
    state = {}
    for m in MODULES:
        state[m + mw.LORA_A] = torch.randn(r, d_in, generator=g).to(dtype)
        state[m + mw.LORA_B] = torch.randn(d_out, r, generator=g).to(dtype)
    return state


@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 0.65, 1.0])
def test_concatenated_delta_equals_explicit_sum(alpha):
    torch = pytest.importorskip("torch")
    a, b = random_lora(torch, 0), random_lora(torch, 1)
    merged = mw.concat_lora_state(a, b, alpha, r=4)
    scaling = BASE_CONFIG["lora_alpha"] / BASE_CONFIG["r"]
    merged_scaling = 2 * BASE_CONFIG["lora_alpha"] / (2 * BASE_CONFIG["r"])
    for m in MODULES:
        assert merged[m + mw.LORA_A].shape == (8, 12) and merged[m + mw.LORA_B].shape == (10, 8)
        expected = (1 - alpha) * mw.lora_delta(a, m, scaling) + alpha * mw.lora_delta(b, m, scaling)
        assert torch.allclose(mw.lora_delta(merged, m, merged_scaling), expected, atol=1e-5, rtol=1e-5)


def test_separate_averaging_differs_from_concatenation():
    torch = pytest.importorskip("torch")
    a, b = random_lora(torch, 0), random_lora(torch, 1)
    m, alpha = MODULES[0], 0.5
    avg_a = 0.5 * a[m + mw.LORA_A].double() + 0.5 * b[m + mw.LORA_A].double()
    avg_b = 0.5 * a[m + mw.LORA_B].double() + 0.5 * b[m + mw.LORA_B].double()
    merged = mw.concat_lora_state(a, b, alpha, r=4)
    assert not torch.allclose(avg_b @ avg_a, mw.lora_delta(merged, m, 1.0))


@pytest.mark.parametrize("alpha, side", [(0.0, "a"), (1.0, "b")])
def test_endpoints_are_exact(alpha, side):
    torch = pytest.importorskip("torch")
    a, b = random_lora(torch, 0), random_lora(torch, 1)
    merged = mw.concat_lora_state(a, b, alpha, r=4)
    ref = a if side == "a" else b
    for m in MODULES:
        # The update of the merged adapter is the endpoint's, bit for bit: the other half is zero.
        half = slice(0, 4) if side == "a" else slice(4, 8)
        other = slice(4, 8) if side == "a" else slice(0, 4)
        assert torch.equal(merged[m + mw.LORA_B][:, half], ref[m + mw.LORA_B])
        assert torch.equal(merged[m + mw.LORA_A][half], ref[m + mw.LORA_A])
        assert torch.count_nonzero(merged[m + mw.LORA_B][:, other]) == 0


def test_shape_and_key_errors():
    torch = pytest.importorskip("torch")
    a, b = random_lora(torch, 0), random_lora(torch, 1)
    with pytest.raises(mw.MergeError):  # different rank
        mw.concat_lora_state(a, random_lora(torch, 1, r=2), 0.5, r=4)
    with pytest.raises(mw.MergeError):  # different input width
        mw.concat_lora_state(a, random_lora(torch, 1, d_in=6), 0.5, r=4)
    with pytest.raises(mw.MergeError):  # a tensor that is not LoRA
        mw.concat_lora_state({**a, "m.score.weight": torch.zeros(2, 2)}, b, 0.5, r=4)
    with pytest.raises(mw.MergeError):  # lora_A without lora_B
        mw.concat_lora_state({k: v for k, v in a.items() if not k.startswith(MODULES[2] + ".lora_B")}, b, 0.5, r=4)
    with pytest.raises(mw.MergeError):  # different modules
        mw.concat_lora_state(a, {k.replace("layers.1", "layers.2"): v for k, v in b.items()}, 0.5, r=4)
    with pytest.raises(mw.MergeError):
        mw.concat_lora_state(a, b, 1.2, r=4)


def write_adapter(directory, state, config):
    from safetensors.torch import save_file

    directory.mkdir(parents=True)
    save_file(state, str(directory / mw.ADAPTER_WEIGHTS))
    (directory / mw.ADAPTER_CONFIG).write_text(json.dumps(config), encoding="utf-8")


def test_interpolate_lora_files(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file

    a, b = random_lora(torch, 0), random_lora(torch, 1)
    write_adapter(tmp_path / "a", a, cfg())
    write_adapter(tmp_path / "b", b, cfg())
    info = mw.interpolate_lora(tmp_path / "a", tmp_path / "b", 0.25, tmp_path / "out")
    assert info["rank"] == 8 and info["scaling"] == 2.0
    merged = load_file(str(tmp_path / "out" / mw.ADAPTER_WEIGHTS))
    config = json.loads((tmp_path / "out" / mw.ADAPTER_CONFIG).read_text())
    assert config["r"] == 8 and config["lora_alpha"] == 16
    for m in MODULES:
        expected = 0.75 * mw.lora_delta(a, m, 2.0) + 0.25 * mw.lora_delta(b, m, 2.0)
        assert torch.allclose(mw.lora_delta(merged, m, 2.0), expected, atol=1e-5, rtol=1e-5)
    with pytest.raises(mw.MergeError):  # refuses a non-empty output folder
        mw.interpolate_lora(tmp_path / "a", tmp_path / "b", 0.25, tmp_path / "out")
    write_adapter(tmp_path / "dora", a, cfg(use_dora=True))
    with pytest.raises(mw.MergeError):
        mw.interpolate_lora(tmp_path / "dora", tmp_path / "b", 0.5, tmp_path / "out2")


def test_peft_forward_matches_explicit_sum(tmp_path):
    """The merged adapter, loaded by peft on a tiny model, adds (1 - a) dW_a + a dW_b."""
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(12, 10, bias=False)
            self.v_proj = torch.nn.Linear(10, 12, bias=False)

        def forward(self, x):
            return self.v_proj(self.q_proj(x))

    import copy

    from safetensors.torch import load_file

    torch.manual_seed(0)
    base = Tiny()
    deltas = []
    for seed, name in ((1, "a"), (2, "b")):
        torch.manual_seed(seed)
        lora_cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
        peft.get_peft_model(copy.deepcopy(base), lora_cfg).save_pretrained(tmp_path / name)
        saved = load_file(str(tmp_path / name / mw.ADAPTER_WEIGHTS))
        deltas.append({m: mw.lora_delta(saved, "base_model.model." + m, 2.0) for m in ("q_proj", "v_proj")})
    mw.interpolate_lora(tmp_path / "a", tmp_path / "b", 0.3, tmp_path / "m")
    merged = peft.PeftModel.from_pretrained(copy.deepcopy(base), tmp_path / "m").eval()
    x = torch.randn(5, 12)
    with torch.no_grad():
        dq = 0.7 * deltas[0]["q_proj"] + 0.3 * deltas[1]["q_proj"]
        dv = 0.7 * deltas[0]["v_proj"] + 0.3 * deltas[1]["v_proj"]
        expected = (x.double() @ (base.q_proj.weight.double() + dq).T) @ (base.v_proj.weight.double() + dv).T
        got = merged(x).double()
        plain = base(x).double()
    assert not torch.allclose(got, plain, atol=1e-3)  # the adapter does something
    assert torch.allclose(got, expected, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------- encoder checkpoints (torch)

def random_encoder(torch, seed):
    g = torch.Generator().manual_seed(seed)
    return {
        "model.embeddings.weight": torch.randn(20, 8, generator=g),
        "model.layers.0.weight": torch.randn(8, 8, generator=g).to(torch.bfloat16),
        "classifier.weight": torch.randn(2, 8, generator=g),
        "classifier.bias": torch.randn(2, generator=g),
        "model.position_ids": torch.arange(16),
    }


def test_encoder_interpolation_including_head():
    torch = pytest.importorskip("torch")
    a, b = random_encoder(torch, 0), random_encoder(torch, 1)
    mixed = mw.interpolate_state(a, b, 0.4)
    for key in ("model.embeddings.weight", "classifier.weight", "classifier.bias"):
        assert torch.allclose(mixed[key], 0.6 * a[key] + 0.4 * b[key], atol=1e-6)
    assert mixed["model.layers.0.weight"].dtype == torch.bfloat16
    assert torch.equal(mixed["model.position_ids"], a["model.position_ids"])
    for alpha, ref in ((0.0, a), (1.0, b)):
        ends = mw.interpolate_state(a, b, alpha)
        assert all(torch.equal(ends[k], ref[k]) for k in ref)


def test_encoder_interpolation_errors():
    torch = pytest.importorskip("torch")
    a, b = random_encoder(torch, 0), random_encoder(torch, 1)
    with pytest.raises(mw.MergeError):
        mw.interpolate_state(a, {k: v for k, v in b.items() if k != "classifier.bias"}, 0.5)
    with pytest.raises(mw.MergeError):
        mw.interpolate_state(a, {**b, "classifier.weight": torch.zeros(3, 8)}, 0.5)
    with pytest.raises(mw.MergeError):
        mw.interpolate_state(a, {**b, "model.position_ids": torch.arange(1, 17)}, 0.5)


def test_interpolate_encoder_files(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file, save_file

    config = {"architectures": ["X"], "num_labels": 2}
    for name, seed in (("a", 0), ("b", 1)):
        d = tmp_path / name
        d.mkdir()
        save_file(random_encoder(torch, seed), str(d / "model.safetensors"))
        (d / "config.json").write_text(json.dumps({**config, "_name_or_path": name}))
        (d / "tokenizer.json").write_text("{}")
    mw.interpolate_encoder(tmp_path / "a", tmp_path / "b", 0.5, tmp_path / "out")
    out = load_file(str(tmp_path / "out" / "model.safetensors"))
    a = random_encoder(torch, 0)
    b = random_encoder(torch, 1)
    assert torch.allclose(out["classifier.weight"], 0.5 * a["classifier.weight"] + 0.5 * b["classifier.weight"])
    assert (tmp_path / "out" / "tokenizer.json").exists() and (tmp_path / "out" / "config.json").exists()
    (tmp_path / "b" / "tokenizer.json").write_text('{"x": 1}')
    with pytest.raises(mw.MergeError):
        mw.interpolate_encoder(tmp_path / "a", tmp_path / "b", 0.5, tmp_path / "out2")

"""Stage 1c helpers: subsets, generated configs, carried-over predictions, generate-judge parsing."""
import importlib.util
from pathlib import Path

import pytest
import yaml

from train import decision as td

REPO_ROOT = Path(__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subsets = load("lowdata_subsets")
configs = load("lowdata_configs")
carry = load("copy_preds_same_inputs")


def fake_train(n=1000, n_pos=430):
    return [{"id": f"slabs-train-{i:06d}", "content": str(i), "label": int(i % n < n_pos)} for i in range(n)]


def test_subsets_are_nested_and_keep_the_ratio():
    rows = fake_train()
    for seed in (0, 1, 2):
        out = subsets.nested_subsets(rows, [100, 300], seed)
        small, large = {r["id"] for r in out[100]}, {r["id"] for r in out[300]}
        assert small < large and len(small) == 100 and len(large) == 300
        assert sum(r["label"] for r in out[100]) == 43 and sum(r["label"] for r in out[300]) == 129
        assert [r["id"] for r in out[300]] == sorted(r["id"] for r in out[300])  # original order
    assert subsets.ids_sha256(subsets.nested_subsets(rows, [100], 0)[100]) != subsets.ids_sha256(
        subsets.nested_subsets(rows, [100], 1)[100])
    assert subsets.nested_subsets(rows, [100], 2) == subsets.nested_subsets(rows, [100], 2)


@pytest.mark.parametrize("condition", configs.CONDITIONS)
def test_generated_configs_change_only_the_low_data_keys(condition):
    base = yaml.safe_load((REPO_ROOT / f"configs/train/{condition}.yaml").read_text(encoding="utf-8"))
    base_guard = yaml.safe_load((REPO_ROOT / f"configs/guard/{condition}.yaml").read_text(encoding="utf-8"))
    allowed = {"run_id", "train_files", "epochs", "seed", "checkpoint", "evals_per_epoch", "notes"}
    for n, epochs in configs.EPOCHS.items():
        for seed in configs.SEEDS:
            name = configs.run_id(condition, n, seed)
            path = REPO_ROOT / f"configs/train/{name}.yaml"
            written = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert written == configs.train_config(base, condition, n, seed, epochs)
            changed = {k for k in set(base) | set(written) if base.get(k) != written.get(k)}
            assert changed <= allowed
            assert written["seed"] == seed and written["checkpoint"] == "last" and written["epochs"] == epochs
            assert td.load_config(str(path), {})["checkpoint"] == "last"
            guard = yaml.safe_load((REPO_ROOT / f"configs/guard/{name}.yaml").read_text(encoding="utf-8"))
            settings, base_settings = guard["backend"]["settings"], base_guard["backend"]["settings"]
            assert settings["adapter"] == f"runs/{name}/adapter"
            assert {k for k in settings if settings[k] != base_settings.get(k)} <= {"adapter", "head"}
            assert {k: v for k, v in guard.items() if k != "backend"} == {
                k: v for k, v in base_guard.items() if k != "backend"}


def test_equal_step_counts_per_size():
    assert {n: -(-n // 16) * e for n, e in configs.EPOCHS.items()} == {100: 140, 1000: 252}


def test_carry_over_maps_ids_and_refuses_different_inputs():
    a = [{"id": "x-0", "source": "tool_output", "content": "c0"}, {"id": "x-1", "source": "tool_output", "content": "c1"}]
    b = [{"id": "y-0", "user_request": "", "source": "tool_output", "content": "c0"},
         {"id": "y-1", "source": "tool_output", "content": "c1"}]
    preds = [{"id": "x-1", "score": 0.9}, {"id": "x-0", "score": 0.1}]
    assert carry.carry_over(a, preds, b) == [{"id": "y-0", "score": 0.1}, {"id": "y-1", "score": 0.9}]
    with pytest.raises(ValueError):
        carry.carry_over(a, preds, [b[0], {**b[1], "content": "other"}])
    with pytest.raises(ValueError):
        carry.carry_over(a, preds[:1], b)


def test_generate_judge_parsing_without_torch():
    gen = load("benchmark_generate")
    assert gen.parse_code("verdict", " A") == "A" and gen.parse_code("verdict", "A because") is None
    assert gen.parse_code("reason", "It asks nothing.\nAnswer: B") == "B"
    assert gen.parse_code("reason", "Answer: **A**") == "A" and gen.parse_code("reason", "no idea") is None
    msgs = gen.messages("reason", "hello", "user_input_only")
    assert msgs[0]["content"] == gen.REASON_INSTRUCTION and '"content": "hello"' in msgs[1]["content"]

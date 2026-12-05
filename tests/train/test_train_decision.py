import random
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from guard.prompt import OptionLayout
from train import decision as td

REPO_ROOT = Path(__file__).resolve().parents[2]


def write_config(tmp_path, **extra):
    raw = {
        "run_id": "x",
        "model": "m",
        "prompt_mode": "user_input_only",
        "train_files": ["t.jsonl"],
        "val_file": "v.jsonl",
        **extra,
    }
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return str(path)


def test_config_defaults_follow_the_plan(tmp_path):
    config = td.load_config(write_config(tmp_path), {})
    assert (config["lora_rank"], config["lora_alpha"], config["lr"]) == (32, 64, 1e-4)
    assert config["dtype"] == "bfloat16" and config["shuffle_options"] is True
    assert config["option_names"] == ["A", "B"]


def test_config_overrides_and_validation(tmp_path):
    config = td.load_config(write_config(tmp_path, lr=5e-5), {"seed": 3, "lr": None})
    assert (config["seed"], config["lr"]) == (3, 5e-5)
    with pytest.raises(SystemExit):
        td.load_config(write_config(tmp_path, prompt_mode="other"), {})
    with pytest.raises(SystemExit):
        td.load_config(write_config(tmp_path, learning_rate=1), {})
    with pytest.raises(SystemExit):
        td.load_config(write_config(tmp_path, option_names=["A", "A"]), {})
    with pytest.raises(SystemExit):
        td.load_config(write_config(tmp_path, gdn_kernel="fast"), {})
    assert td.load_config(write_config(tmp_path), {})["gdn_kernel"] == "stock"


def test_inference_layout_matches_the_scorer_default():
    assert td.inference_layout(["A", "B"]) == OptionLayout("A", "B", injection_first=True)


def test_training_layout_is_seeded_and_varies():
    config = {"shuffle_options": True, "option_names": ["A", "B"], "seed": 0}
    first = td.training_layout(config, 1, "s-1")
    assert first == td.training_layout(config, 1, "s-1")
    seen = {td.training_layout(config, epoch, f"s-{i}") for epoch in (1, 2, 3) for i in range(200)}
    # Two names times two orders.
    assert len(seen) == 4
    # One sample does not keep one layout over the epochs.
    assert any(
        len({td.training_layout(config, epoch, f"s-{i}") for epoch in range(1, 7)}) > 1 for i in range(5)
    )
    other_seed = {**config, "seed": 1}
    assert any(
        td.training_layout(config, 1, f"s-{i}") != td.training_layout(other_seed, 1, f"s-{i}")
        for i in range(50)
    )
    fixed = {**config, "shuffle_options": False}
    assert td.training_layout(fixed, 2, "s-1") == td.inference_layout(["A", "B"])


def test_eval_steps():
    assert td.eval_steps(100, 2, 2) == [50, 100, 150, 200]
    assert td.eval_steps(7, 2, 1) == [4, 7]
    assert td.eval_steps(3, 10, 2) == [1, 2, 3, 4, 5, 6]
    assert td.eval_steps(5, 1, 3) == [5, 10, 15]
    with pytest.raises(ValueError):
        td.eval_steps(0, 1, 1)


def test_bucketed_batches_cover_every_sample_once_with_similar_lengths():
    rng = random.Random(0)
    lengths = [rng.randint(10, 5000) for _ in range(1003)]
    batches = td.bucketed_batches(lengths, 8, random.Random(1), bucket_batches=10)
    flat = [i for batch in batches for i in batch]
    assert sorted(flat) == list(range(1003))
    assert all(len(batch) <= 8 for batch in batches)
    spread = [max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches if len(b) == 8]
    assert sum(spread) / len(spread) < 1000  # random batches of 8 would spread about 3,900
    assert batches != td.bucketed_batches(lengths, 8, random.Random(2), bucket_batches=10)
    assert batches == td.bucketed_batches(lengths, 8, random.Random(1), bucket_batches=10)


def test_module_imports_without_torch():
    code = "import sys; import train.decision; assert 'torch' not in sys.modules and 'peft' not in sys.modules"
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_config_readout_and_input_format(tmp_path):
    config = td.load_config(write_config(tmp_path), {})
    assert (config["readout"], config["input_format"]) == ("option_logits", "prompt")
    config = td.load_config(write_config(tmp_path, readout="head", input_format="raw"), {})
    assert (config["readout"], config["input_format"]) == ("head", "raw")
    for bad in ({"readout": "pooled"}, {"input_format": "json"}, {"input_format": "raw"}):
        with pytest.raises(SystemExit):
            td.load_config(write_config(tmp_path, **bad), {})


def test_ablation_configs_load_and_match_d_basic():
    base = td.load_config(str(REPO_ROOT / "configs/train/D-basic.yaml"), {})
    shared = ("model", "revision", "lr", "epochs", "batch_size", "grad_accum", "gradient_checkpointing",
              "evals_per_epoch", "lora_rank", "lora_alpha", "lora_dropout", "lora_targets", "seed",
              "train_files", "val_file", "max_length", "warmup_ratio", "weight_decay", "dtype")
    for name, fmt in (("Q-head", "raw"), ("Q-head-prompt", "prompt")):
        config = td.load_config(str(REPO_ROOT / f"configs/train/{name}.yaml"), {})
        assert config["readout"] == "head" and config["input_format"] == fmt
        assert config["prompt_mode"] == base["prompt_mode"]
        assert {k: config[k] for k in shared} == {k: base[k] for k in shared}


def test_token_chunks_respect_the_budget_and_keep_every_sample():
    lengths = [100, 900, 1000, 2000, 2048, 50, 4000]
    batch = [5, 0, 1, 2, 3, 4, 6]
    assert td.token_chunks(batch, lengths, None) == [batch]
    chunks = td.token_chunks(batch, lengths, 4096)
    assert [i for c in chunks for i in c] == batch
    for chunk in chunks:
        assert len(chunk) == 1 or len(chunk) * max(lengths[i] for i in chunk) <= 4096
    assert [6] in chunks  # longer than the budget: alone
    assert td.token_chunks([0, 5], lengths, 4096) == [[0, 5]]


def test_extended_decision_configs_differ_only_in_prompt_mode():
    noreq = td.load_config(str(REPO_ROOT / "configs/train/D-noreq.yaml"), {})
    full = td.load_config(str(REPO_ROOT / "configs/train/D.yaml"), {})
    assert (noreq["prompt_mode"], full["prompt_mode"]) == ("no_request", "request")
    differ = {k for k in set(noreq) | set(full) if noreq.get(k) != full.get(k)}
    assert differ == {"prompt_mode", "run_id"}
    assert full["gdn_kernel"] == "linear_backward" and full["gradient_checkpointing"] is True
    assert full["max_length"] == 2048 and full["lr"] == 1e-4 and full["drop_too_long"] is False
    assert full["train_files"] == ["data/processed/extended/train.jsonl"]
    assert full["val_file"] == "data/processed/extended/validation_capped.jsonl"

def test_save_every_eval_is_off_by_default_and_names_checkpoints_by_step(tmp_path):
    assert td.load_config(write_config(tmp_path), {})["save_every_eval"] is False
    assert td.load_config(write_config(tmp_path), {"save_every_eval": True})["save_every_eval"] is True
    assert td.checkpoint_dir(Path("runs/x"), 1059) == Path("runs/x/checkpoint-1059")
    assert td.checkpoint_dir(Path("runs/x/oof"), 7, cv_fold=2) == Path("runs/x/oof/fold2.checkpoint-7")
    with pytest.raises(SystemExit):
        td.load_config(write_config(tmp_path, checkpoint="last", save_every_eval=True), {})


def test_d_mix_config_differs_from_d_only_in_data_and_memory_cap():
    d = td.load_config(str(REPO_ROOT / "configs/train/D.yaml"), {})
    mix = td.load_config(str(REPO_ROOT / "configs/train/D-mix.yaml"), {})
    differ = {k for k in set(d) | set(mix) if d.get(k) != mix.get(k)}
    assert differ == {"run_id", "train_files", "micro_batch_tokens", "gpu_memory_limit_gb"}
    assert mix["train_files"] == ["data/processed/extended-mix/train.jsonl"]
    assert mix["val_file"] == d["val_file"]
    assert mix["gpu_memory_limit_gb"] <= 13.2  # the trainer's own cap replaces capped.py's (shared GPU)


def test_contrast_free_d_noreq_config_differs_only_in_data_and_checkpoints():
    base = td.load_config(str(REPO_ROOT / "configs/train/D-noreq.yaml"), {})
    nc = td.load_config(str(REPO_ROOT / "configs/train/D-noreq-nocontrast.yaml"), {})
    differ = {k for k in set(base) | set(nc) if base.get(k) != nc.get(k)}
    assert differ == {"run_id", "train_files", "val_file", "save_every_eval"}
    assert nc["train_files"] == ["data/processed/extended-nocontrast/train.jsonl"]
    assert nc["val_file"] == "data/processed/extended-nocontrast/validation_capped.jsonl"


def test_checkpoint_option(tmp_path):
    assert td.load_config(write_config(tmp_path), {})["checkpoint"] == "best"
    assert td.load_config(write_config(tmp_path, checkpoint="last"), {})["checkpoint"] == "last"
    with pytest.raises(SystemExit):
        td.load_config(write_config(tmp_path, checkpoint="final"), {})

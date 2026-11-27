from pathlib import Path

import pytest
import yaml

from train import encoder as te

REPO_ROOT = Path(__file__).resolve().parents[2]


def write_config(tmp_path, **extra):
    raw = {"run_id": "x", "model": "m", "train_files": ["t.jsonl"], "val_file": "v.jsonl", **extra}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return str(path)


def test_default_readout_is_the_classification_head(tmp_path):
    assert te.load_config(write_config(tmp_path), {})["readout"] == "head"


def test_mask_readout_settings_are_checked(tmp_path):
    config = te.load_config(write_config(tmp_path, readout="mask_options"), {})
    assert config["prompt_mode"] == "user_input_only" and config["shuffle_options"] is True
    for bad in (
        {"readout": "cls"},
        {"readout": "mask_options", "prompt_mode": "other"},
        {"readout": "mask_options", "option_names": ["A", "A"]},
        {"readout": "mask_options", "class_weights": [1.0, 2.0]},
    ):
        with pytest.raises(SystemExit):
            te.load_config(write_config(tmp_path, **bad), {})


def test_a_decision_config_keeps_a_training_settings():
    a = te.load_config(str(REPO_ROOT / "configs/train/A.yaml"), {})
    ad = te.load_config(str(REPO_ROOT / "configs/train/A-decision.yaml"), {})
    keys = ("model", "lr", "epochs", "batch_size", "seed", "weight_decay", "warmup_ratio", "dtype",
            "train_files", "val_file")
    assert {k: ad[k] for k in keys} == {k: a[k] for k in keys}
    assert ad["readout"] == "mask_options" and a["readout"] == "head"
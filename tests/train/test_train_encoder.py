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

def test_micro_batch_tokens_needs_no_class_weights(tmp_path):
    assert te.load_config(write_config(tmp_path, micro_batch_tokens=8192), {})["micro_batch_tokens"] == 8192
    # mask_options too (A-decision on the extended data: long prompts in chunks)
    masked = te.load_config(write_config(tmp_path, micro_batch_tokens=8192, readout="mask_options"), {})
    assert masked["micro_batch_tokens"] == 8192
    with pytest.raises(SystemExit):
        te.load_config(write_config(tmp_path, micro_batch_tokens=8192, class_weights=[1.0, 2.0]), {})


def test_b_config_keeps_a_training_settings_on_the_extended_data():
    a = te.load_config(str(REPO_ROOT / "configs/train/A.yaml"), {})
    b = te.load_config(str(REPO_ROOT / "configs/train/B.yaml"), {})
    keys = ("model", "epochs", "batch_size", "seed", "weight_decay", "warmup_ratio", "dtype", "readout")
    assert {k: b[k] for k in keys} == {k: a[k] for k in keys}
    assert b["train_files"] == ["data/processed/extended/train.jsonl"]
    assert b["val_file"] == "data/processed/extended/validation_capped.jsonl"

def test_request_input_is_checked(tmp_path):
    assert te.load_config(write_config(tmp_path), {})["input"] == "content"
    assert te.load_config(write_config(tmp_path, input="request_content"), {})["input"] == "request_content"
    for bad in ({"input": "request"}, {"input": "request_content", "readout": "mask_options"}):
        with pytest.raises(SystemExit):
            te.load_config(write_config(tmp_path, **bad), {})


def test_b_req_config_differs_from_b_only_in_the_input():
    b = te.load_config(str(REPO_ROOT / "configs/train/B.yaml"), {})
    br = te.load_config(str(REPO_ROOT / "configs/train/B-req.yaml"), {})
    differ = {k for k in set(b) | set(br) if b.get(k) != br.get(k)}
    assert differ <= {"run_id", "input", "revision", "micro_batch_tokens", "notes"}
    assert br["input"] == "request_content" and b["input"] == "content"
    # B's recorded base commit, so both start from the same weights
    info = REPO_ROOT / "runs/B-modernbert-large-lr5e-5-seed0/run_info.json"
    if info.exists():
        import json

        assert br["revision"] == json.loads(info.read_text(encoding="utf-8"))["base_model_commit"]


def test_contrast_free_b_config_differs_from_b_only_in_data():
    b = te.load_config(str(REPO_ROOT / "configs/train/B.yaml"), {})
    nc = te.load_config(str(REPO_ROOT / "configs/train/B-nocontrast.yaml"), {})
    differ = {k for k in set(b) | set(nc) if b.get(k) != nc.get(k)}
    assert differ <= {"run_id", "train_files", "val_file", "notes"}
    assert nc["train_files"] == ["data/processed/extended-nocontrast/train.jsonl"]
    assert nc["val_file"] == "data/processed/extended-nocontrast/validation_capped.jsonl"

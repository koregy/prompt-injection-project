"""Fine-tune an encoder classifier on shared-format samples (conditions A, B, track S).

The model reads `content` only. The best epoch by validation loss is kept.
Scoring of evaluation sets goes through `guard.batch`, not through this file.

Usage:
    uv run python -m train.encoder --config configs/train/A.yaml
    uv run python -m train.encoder --config configs/train/A.yaml --cv-fold 0   # one of 5 folds

With --cv-fold k the validation file is not used: the train files are split
into stratified folds, the model trains on the other folds and writes
out-of-fold scores for fold k to runs/<run_id>/oof/fold<k>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

DEFAULTS = {
    "max_length": 256,
    "lr": 2e-5,
    "epochs": 4,
    "batch_size": 32,
    "eval_batch_size": 128,
    "weight_decay": 0.01,
    "warmup_ratio": 0.06,
    "seed": 0,
    "cv_folds": 5,
    "cv_seed": 0,
    "class_weights": None,  # e.g. [1.0, 1.3] for [benign, injection]
    "dtype": "bfloat16",
}
REQUIRED = ("run_id", "model", "train_files", "val_file")


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_config(path: str, overrides: dict) -> dict:
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    unknown = set(raw) - set(DEFAULTS) - set(REQUIRED) - {"frozen", "notes"}
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    missing = [key for key in REQUIRED if key not in raw]
    if missing:
        raise SystemExit(f"missing config keys: {missing}")
    config = {**DEFAULTS, **raw}
    config.update({k: v for k, v in overrides.items() if v is not None})
    return config


def stratified_folds(labels: list[int], n_folds: int, seed: int) -> np.ndarray:
    """Fold index per sample, balanced per label, fixed by `seed`."""
    rng = np.random.default_rng(seed)
    folds = np.empty(len(labels), dtype=int)
    labels_arr = np.asarray(labels)
    for label in np.unique(labels_arr):
        idx = np.flatnonzero(labels_arr == label)
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % n_folds
    return folds


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--cv-fold", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = load_config(
        args.config, {"run_id": args.run_id, "seed": args.seed, "lr": args.lr, "epochs": args.epochs}
    )

    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    train = [row for path in config["train_files"] for row in read_jsonl(path)]
    if args.cv_fold is None:
        val = read_jsonl(config["val_file"])
        out_dir = Path("runs") / config["run_id"]
    else:
        folds = stratified_folds([r["label"] for r in train], config["cv_folds"], config["cv_seed"])
        val = [r for r, f in zip(train, folds) if f == args.cv_fold]
        train = [r for r, f in zip(train, folds) if f != args.cv_fold]
        out_dir = Path("runs") / config["run_id"] / "oof"
    out_dir.mkdir(parents=True, exist_ok=True)
    if any("label" not in row for row in train + val):
        raise SystemExit("every training and validation sample needs a label")

    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    # Master weights in float32 whatever the checkpoint stores: transformers 5
    # loads the checkpoint's dtype by default, and DeBERTa-v3 is stored in
    # float16, where AdamW turns the weights into NaN after the first step.
    # Mixed precision comes from autocast (`dtype`) only.
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model"], num_labels=2, dtype=torch.float32
    )
    model.to(args.device)
    dtype = getattr(torch, config["dtype"])

    def encode(rows: list[dict]) -> dict:
        return tokenizer(
            [row["content"] for row in rows],
            truncation=True,
            max_length=config["max_length"],
            padding=True,
            return_tensors="pt",
        )

    n_truncated = sum(
        len(ids) > config["max_length"]
        for ids in tokenizer([row["content"] for row in train], add_special_tokens=True)["input_ids"]
    )

    weights = None
    if config["class_weights"]:
        weights = torch.tensor(config["class_weights"], dtype=torch.float32, device=args.device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
            "weight_decay": config["weight_decay"],
        },
        {
            "params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(params, lr=float(config["lr"]))
    steps_per_epoch = math.ceil(len(train) / config["batch_size"])
    total_steps = steps_per_epoch * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(config["warmup_ratio"] * total_steps), total_steps
    )

    def evaluate(rows: list[dict]) -> tuple[float, np.ndarray]:
        model.eval()
        losses, probs = [], []
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["content"]))
        with torch.inference_mode():
            for start in range(0, len(order), config["eval_batch_size"]):
                batch_idx = order[start : start + config["eval_batch_size"]]
                batch = [rows[i] for i in batch_idx]
                enc = encode(batch).to(args.device)
                labels = torch.tensor([r["label"] for r in batch], device=args.device)
                with torch.autocast("cuda", dtype=dtype, enabled=args.device.startswith("cuda")):
                    logits = model(**enc).logits
                logits = logits.float()
                losses.append(torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item())
                probs.extend(zip(batch_idx, torch.softmax(logits, dim=-1)[:, 1].tolist()))
        scores = np.empty(len(rows))
        for i, p in probs:
            scores[i] = p
        return sum(losses) / len(rows), scores

    def f1_at_half(rows: list[dict], scores: np.ndarray) -> float:
        labels = np.array([r["label"] for r in rows])
        pred = scores > 0.5
        tp = int((pred & (labels == 1)).sum())
        fp = int((pred & (labels == 0)).sum())
        fn = int((~pred & (labels == 1)).sum())
        return 2 * tp / (2 * tp + fp + fn) if tp else 0.0

    rng = random.Random(seed)
    best = {"val_loss": float("inf")}
    best_scores = None
    log_path = out_dir / (f"fold{args.cv_fold}.log.jsonl" if args.cv_fold is not None else "train_log.jsonl")
    log_path.write_text("", encoding="utf-8")
    started = time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        running = 0.0
        for start in range(0, len(order), config["batch_size"]):
            batch = [train[i] for i in order[start : start + config["batch_size"]]]
            enc = encode(batch).to(args.device)
            labels = torch.tensor([r["label"] for r in batch], device=args.device)
            with torch.autocast("cuda", dtype=dtype, enabled=args.device.startswith("cuda")):
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), labels)
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite training loss at epoch {epoch}, batch start {start}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += loss.item() * len(batch)
        val_loss, scores = evaluate(val)
        record = {
            "epoch": epoch,
            "train_loss": running / len(train),
            "val_loss": val_loss,
            "val_f1_at_0.5": f1_at_half(val, scores),
            "elapsed_s": round(time.time() - started, 1),
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if val_loss < best["val_loss"]:
            best = record
            best_scores = scores
            if args.cv_fold is None:
                model.save_pretrained(out_dir / "model")
                tokenizer.save_pretrained(out_dir / "model")

    if args.cv_fold is not None:
        with (out_dir / f"fold{args.cv_fold}.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for row, score in zip(val, best_scores):
                handle.write(json.dumps({"id": row["id"], "score": float(score)}) + "\n")

    info = {
        "config": config,
        "cv_fold": args.cv_fold,
        "best": best,
        "n_train": len(train),
        "n_val": len(val),
        "n_train_truncated": int(n_truncated),
        "train_seconds": round(time.time() - started, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "git_commit": git_commit(),
    }
    info_name = f"fold{args.cv_fold}.run_info.json" if args.cv_fold is not None else "run_info.json"
    (out_dir / info_name).write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("best:", json.dumps(best))


if __name__ == "__main__":
    main()

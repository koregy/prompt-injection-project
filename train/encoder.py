"""Fine-tune an encoder classifier on shared-format samples (conditions A, B, track S).

The model reads `content` only (`input: content`, the default), or the user
request and the content as a text pair (`input: request_content`, review test 6:
[CLS] request [SEP] content [SEP]; only the content is ever truncated). The best
epoch by validation loss is kept.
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

from train.cv import split_fold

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
    # head: a new classification head over `content` (A, B). mask_options
    # (A-decision, plan v7): the masked LM reads the D-basic prompt as plain
    # text (guard.mlm.render) and the loss is the cross-entropy over the
    # pretrained MLM head's logits of the two option tokens at the mask.
    "readout": "head",
    "prompt_mode": "user_input_only",  # mask_options only
    "option_names": ["A", "B"],  # mask_options only: inference layout as in train.decision
    "shuffle_options": True,  # mask_options only: seeded per sample and epoch
    # Memory cap for long inputs (stage 5, condition B). None: a batch runs in
    # one forward pass. A number: a batch whose padded size (samples x longest
    # input, after truncation) exceeds it runs in consecutive chunks of similar
    # length; chunk losses are weighted by their share of the batch, so the
    # gradient is that of the whole batch (up to float rounding).
    "micro_batch_tokens": None,
    # head only: what the classifier reads (see the module notes)
    "input": "content",
    # hub commit of `model`; None takes what `main` resolves to (A and B ran so
    # and record the commit they got as base_model_commit in run_info.json)
    "revision": None,
}
REQUIRED = ("run_id", "model", "train_files", "val_file")
READOUTS = ("head", "mask_options")
INPUTS = ("content", "request_content")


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
    if config["readout"] not in READOUTS:
        raise SystemExit(f"readout must be one of {READOUTS}")
    if config["input"] not in INPUTS:
        raise SystemExit(f"input must be one of {INPUTS}")
    if config["input"] != "content" and config["readout"] != "head":
        raise SystemExit("input 'request_content' needs readout 'head' (mask_options has its own prompt_mode)")
    if config["readout"] == "mask_options":
        from guard.prompt import PROMPT_MODES

        if config["prompt_mode"] not in PROMPT_MODES:
            raise SystemExit(f"prompt_mode must be one of {PROMPT_MODES}")
        names = config["option_names"]
        if not isinstance(names, list) or len(names) < 2 or len(set(names)) != len(names):
            raise SystemExit("option_names must be a list of at least two distinct codes")
        if config["class_weights"]:
            raise SystemExit("class_weights is not supported with readout 'mask_options'")
    if config["micro_batch_tokens"] is not None and config["class_weights"]:
        # Chunk weights by sample count are exact only for an unweighted mean loss.
        raise SystemExit("micro_batch_tokens needs no class_weights")
    return config


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _model_commit(model: str, revision: str | None = None) -> str | None:
    """Commit of the cached hub snapshot of `model` (None for a local folder or no cache)."""
    if Path(model).exists():
        return None
    from guard.decision import resolve_commit

    return resolve_commit(model, revision)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--cv-fold", type=int)
    parser.add_argument("--limit-train", type=int, help="seeded random subset, for quick checks")
    parser.add_argument("--limit-val", type=int, help="seeded random subset, for quick checks")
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
        train, val = split_fold(train, config["cv_folds"], config["cv_seed"], args.cv_fold)
        out_dir = Path("runs") / config["run_id"] / "oof"
    if any(str(row.get("id", "")).startswith(("s-labs-test-", "slabs-test-")) for row in train + val):
        raise SystemExit("the S-Labs test split must not be used for training or validation")
    subset_rng = random.Random(seed)
    if args.limit_train is not None:
        train = subset_rng.sample(train, min(args.limit_train, len(train)))
    if args.limit_val is not None:
        val = subset_rng.sample(val, min(args.limit_val, len(val)))
    out_dir.mkdir(parents=True, exist_ok=True)
    if any("label" not in row for row in train + val):
        raise SystemExit("every training and validation sample needs a label")

    revision = config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=revision)
    # Master weights in float32 whatever the checkpoint stores: transformers 5
    # loads the checkpoint's dtype by default, and DeBERTa-v3 is stored in
    # float16, where AdamW turns the weights into NaN after the first step.
    # Mixed precision comes from autocast (`dtype`) only.
    mask_readout = config["readout"] == "mask_options"
    if mask_readout:
        from transformers import AutoModelForMaskedLM

        from guard import decision as guard_decision
        from guard import mlm
        from train.decision import inference_layout, training_layout

        model = AutoModelForMaskedLM.from_pretrained(config["model"], revision=revision, dtype=torch.float32)
        code_ids = mlm.option_token_ids(tokenizer, config["option_names"])
        fixed_layout = inference_layout(config["option_names"])
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            config["model"], revision=revision, num_labels=2, dtype=torch.float32
        )
        code_ids, fixed_layout = None, None
    model.to(args.device)
    dtype = getattr(torch, config["dtype"])

    pair_input = config["input"] == "request_content"

    def text_args(rows: list[dict]) -> list:
        """Tokenizer positional arguments: the contents, or (requests, contents)."""
        contents = [row["content"] for row in rows]
        return [[row.get("user_request") or "" for row in rows], contents] if pair_input else [contents]

    def encode(rows: list[dict]) -> dict:
        return tokenizer(
            *text_args(rows),
            truncation="only_second" if pair_input else True,
            max_length=config["max_length"],
            padding=True,
            return_tensors="pt",
        )

    def token_lengths(rows: list[dict]) -> list[int]:
        return [len(ids) for ids in tokenizer(*text_args(rows), add_special_tokens=True)["input_ids"]]

    def render_mask(row: dict, layout) -> str:
        return mlm.render(row, config["prompt_mode"], layout, tokenizer.mask_token)

    def class_logits(rows: list[dict], layouts=None):
        """(batch, 2) logits, column 1 injection. Call under autocast."""
        if not mask_readout:
            return model(**encode(rows).to(args.device)).logits
        enc, positions = mlm.encode_batch(
            tokenizer, [render_mask(r, l) for r, l in zip(rows, layouts)], config["max_length"]
        )
        enc = enc.to(args.device)
        pairs = torch.tensor([guard_decision.pair_ids(l, code_ids) for l in layouts], device=args.device)
        return mlm.mask_option_logits(
            model, enc["input_ids"], enc["attention_mask"], positions.to(args.device), pairs
        )

    input_lengths = None
    if mask_readout:
        # The mask is at the end: an input that does not fit is an error, never truncated.
        input_lengths = [
            len(ids)
            for ids in tokenizer([render_mask(r, fixed_layout) for r in train + val], add_special_tokens=True)[
                "input_ids"
            ]
        ]
        if max(input_lengths) > config["max_length"]:
            raise SystemExit(
                f"an input has {max(input_lengths)} tokens, max_length is {config['max_length']}"
            )
        n_truncated = 0
    else:
        raw_lengths = token_lengths(train)
        n_truncated = sum(n > config["max_length"] for n in raw_lengths)
    micro_tokens = config["micro_batch_tokens"]
    train_tokens = val_tokens = None
    if micro_tokens is not None:
        from train.decision import token_chunks

        micro_tokens = int(micro_tokens)
        if mask_readout:
            # Lengths of the fixed layout; a shuffled layout swaps the two option
            # lines and has the same length up to the tokens of the codes.
            train_tokens, val_tokens = input_lengths[: len(train)], input_lengths[len(train):]
        else:
            train_tokens = [min(n, config["max_length"]) for n in raw_lengths]
            val_tokens = [min(n, config["max_length"]) for n in token_lengths(val)]

    def chunks_of(batch_idx: list[int], lengths) -> list[list[int]]:
        """The batch in one piece, or in chunks of similar length under the token cap."""
        if lengths is None:
            return [batch_idx]
        return token_chunks(sorted(batch_idx, key=lambda i: lengths[i]), lengths, micro_tokens)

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

    def evaluate(rows: list[dict], lengths=None) -> tuple[float, np.ndarray]:
        model.eval()
        losses, probs = [], []
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["content"]))
        with torch.inference_mode():
            for start in range(0, len(order), config["eval_batch_size"]):
                for batch_idx in chunks_of(order[start : start + config["eval_batch_size"]], lengths):
                    batch = [rows[i] for i in batch_idx]
                    labels = torch.tensor([r["label"] for r in batch], device=args.device)
                    with torch.autocast("cuda", dtype=dtype, enabled=args.device.startswith("cuda")):
                        logits = class_logits(batch, [fixed_layout] * len(batch))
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
    on_gpu = str(args.device).startswith("cuda")
    if on_gpu:  # --device cpu: quick checks only
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        running = 0.0
        for start in range(0, len(order), config["batch_size"]):
            full_batch = order[start : start + config["batch_size"]]
            for batch_idx in chunks_of(full_batch, train_tokens):
                batch = [train[i] for i in batch_idx]
                layouts = (
                    [training_layout(config, epoch, str(r["id"])) for r in batch] if mask_readout else None
                )
                labels = torch.tensor([r["label"] for r in batch], device=args.device)
                with torch.autocast("cuda", dtype=dtype, enabled=args.device.startswith("cuda")):
                    logits = class_logits(batch, layouts)
                loss = loss_fn(logits.float(), labels)
                if not torch.isfinite(loss):
                    raise SystemExit(f"non-finite training loss at epoch {epoch}, batch start {start}")
                (loss * (len(batch_idx) / len(full_batch))).backward()
                running += loss.item() * len(batch)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        val_loss, scores = evaluate(val, val_tokens)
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
        "input_tokens": None if input_lengths is None else {
            "median": int(np.median(input_lengths)),
            "p99": int(np.percentile(input_lengths, 99)),
            "max": int(max(input_lengths)),
        },
        "option_token_ids": code_ids,
        "base_model_commit": _model_commit(config["model"], revision),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "train_seconds": round(time.time() - started, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if on_gpu else None,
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

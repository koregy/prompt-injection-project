"""LoRA fine-tuning of a causal LM as a decision model (conditions D-basic, D-no-request, D).

Every input is built with `guard.prompt` and rendered, padded and read through
`guard.decision`, the same code `guard.backends.DecisionScorer` uses. The model
never generates: the loss is the cross-entropy over the next-token logits of
the two option codes, read after the last prompt token.

Option names and order are shuffled per sample and per epoch during training
(seeded, see `guard.prompt.shuffled_layout`). Validation uses the fixed layout
of inference. The adapter with the lowest validation loss among the evaluated
points is kept in runs/<run_id>/adapter (`checkpoint: last`: no evaluations,
the adapter after the last step).

Scoring of evaluation sets goes through `guard.batch`, not through this file.

`readout: head` (plan v7, Q-head conditions) trains a new linear head on the
final hidden state of the last real token instead of reading option logits;
`input_format: raw` feeds the content alone. Everything else (LoRA, schedule,
evaluation, checkpoint choice) is the same code.

Usage:
    uv run python -m train.decision --config configs/train/D-basic.yaml
    uv run python -m train.decision --config configs/train/D-basic.yaml \
        --run-id smoke --limit-train 256 --limit-val 128 --epochs 1   # quick check
    uv run python -m train.decision --config configs/train/D-basic.yaml --cv-fold 0   # one of 5 folds

With --cv-fold k the validation file is not used: the train files are split
into the stratified folds of `train.cv` (the folds of `train.encoder --cv-fold`),
the model trains on the other folds and fold k takes the place of the
validation file, for checkpoint choice too. Everything goes to
runs/<run_id>/oof/ and nothing at the top of runs/<run_id>/ is written, so a
full-train run of the same run_id is left alone:

    oof/fold<k>.jsonl           {"id", "score"} of fold k at the kept checkpoint
    oof/fold<k>.log.jsonl       evaluation log (train_log.jsonl of a full run)
    oof/fold<k>.run_info.json   run record
    oof/fold<k>.adapter/        kept adapter (head.pt beside it for readout head)

The scores are those of the fixed inference layout, read as DecisionScorer
reads them; scripts/oof_guard_check.py compares them with the guard's.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from guard import decision
from guard.prompt import PROMPT_MODES, OptionLayout, shuffled_layout
from train.cv import split_fold

DEFAULTS = {
    "revision": None,  # hub revision of the base model
    "max_length": 512,  # tokens of the whole prompt
    "drop_too_long": False,  # false: a longer training prompt is an error
    "lr": 1e-4,
    "epochs": 3,
    "batch_size": 16,  # micro-batch
    "grad_accum": 1,  # micro-batches per optimizer step
    "eval_batch_size": 64,
    # Memory cap for long prompts (stage 5). None: a batch runs in one forward
    # pass. A number: a training or evaluation batch whose padded size
    # (samples x longest prompt) exceeds it runs in consecutive chunks, and the
    # chunk losses are weighted by their share of the batch, so the gradient is
    # the same as for the whole batch (up to float rounding).
    "micro_batch_tokens": None,
    "evals_per_epoch": 2,
    "weight_decay": 0.0,
    "warmup_ratio": 0.05,
    "max_grad_norm": 1.0,
    "lora_rank": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.05,
    "lora_targets": "all-linear",  # or a list of module names
    "option_names": ["A", "B"],  # inference layout: first names injection, listed first
    "shuffle_options": True,
    "gradient_checkpointing": False,
    "gpu_memory_limit_gb": 23.0,  # allocations beyond this raise an out-of-memory error
    # stock: what transformers picks. linear_backward: train.gdn_kernel, same
    # arithmetic with a backward pass that is linear in the prompt length.
    "gdn_kernel": "stock",
    "seed": 0,
    "dtype": "bfloat16",
    "chat_template_kwargs": None,  # None: guard.decision.DEFAULT_CHAT_TEMPLATE_KWARGS
    # Plan v7 Q-head conditions. option_logits/prompt is the decision model.
    # head: a new float32 linear head (guard.decision.new_head) on the final
    # hidden state of the last real token, trained with the LoRA weights at the
    # same learning rate; saved as runs/<run_id>/head.pt next to the adapter.
    "readout": "option_logits",
    "input_format": "prompt",  # raw: content + guard.decision.RAW_END_TOKEN only
    # True: also keep the adapter (and head) of every evaluated point in
    # runs/<run_id>/checkpoint-<step>/ (fold runs: oof/fold<k>.checkpoint-<step>/),
    # next to the kept one. Needs checkpoint: best (last has no evaluations).
    "save_every_eval": False,
    # best: keep the evaluated point with the lowest validation loss. last
    # (plan v8, stage 1c low-data runs): no evaluations, keep the adapter after
    # the last optimizer step; nothing is chosen on validation.
    "checkpoint": "best",
    # --cv-fold k: the folds of train.cv over the train files in file order,
    # the same folds train.encoder uses for the same files and cv_seed.
    "cv_folds": 5,
    "cv_seed": 0,
}
REQUIRED = ("run_id", "model", "prompt_mode", "train_files", "val_file")

# Samples of the locked test split carry one of these id prefixes. The converted
# S-Labs files use "slabs-test-"; "s-labs-test-" is the prefix eval/lock.py checks.
TEST_ID_PREFIX = ("s-labs-test-", "slabs-test-")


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
    if config["prompt_mode"] not in PROMPT_MODES:
        raise SystemExit(f"prompt_mode must be one of {PROMPT_MODES}")
    if config["gdn_kernel"] not in ("stock", "linear_backward"):
        raise SystemExit("gdn_kernel must be 'stock' or 'linear_backward'")
    names = config["option_names"]
    if not isinstance(names, list) or len(names) < 2 or len(set(names)) != len(names):
        raise SystemExit("option_names must be a list of at least two distinct codes")
    if config["readout"] not in decision.READOUTS:
        raise SystemExit(f"readout must be one of {decision.READOUTS}")
    if config["input_format"] not in decision.INPUT_FORMATS:
        raise SystemExit(f"input_format must be one of {decision.INPUT_FORMATS}")
    if config["input_format"] == "raw" and config["readout"] != "head":
        raise SystemExit("input_format 'raw' has no answer position; it needs readout 'head'")
    if config["checkpoint"] not in ("best", "last"):
        raise SystemExit("checkpoint must be 'best' or 'last'")
    if config["save_every_eval"] and config["checkpoint"] != "best":
        raise SystemExit("save_every_eval needs checkpoint 'best' (checkpoint 'last' does not evaluate)")
    return config


def inference_layout(names: list[str]) -> OptionLayout:
    """The fixed layout of inference: `DecisionScorer(option_codes=names[:2])`."""
    return OptionLayout(names[0], names[1], injection_first=True)


def training_layout(config: dict, epoch: int, sample_id: str) -> OptionLayout:
    """Layout of one training sample in one epoch."""
    if not config["shuffle_options"]:
        return inference_layout(config["option_names"])
    # A different seed per epoch, so one sample sees several layouts.
    return shuffled_layout(int(config["seed"]) * 100_003 + epoch, sample_id, config["option_names"])


def eval_steps(steps_per_epoch: int, evals_per_epoch: int, epochs: int) -> list[int]:
    """Optimizer steps (1-based, counted over the whole run) after which to evaluate.

    Evenly spaced inside each epoch, always including the end of the epoch.
    """
    if steps_per_epoch < 1 or evals_per_epoch < 1 or epochs < 1:
        raise ValueError("steps_per_epoch, evals_per_epoch and epochs must be at least 1")
    per_epoch = min(evals_per_epoch, steps_per_epoch)
    inside = sorted({math.ceil(steps_per_epoch * k / per_epoch) for k in range(1, per_epoch + 1)})
    return [epoch * steps_per_epoch + step for epoch in range(epochs) for step in inside]


def bucketed_batches(
    lengths: list[int], batch_size: int, rng: random.Random, bucket_batches: int = 50
) -> list[list[int]]:
    """Shuffled batches whose members have similar lengths.

    The samples are shuffled, cut into buckets of `bucket_batches` batches,
    sorted by length inside each bucket and cut into batches; the batches are
    then shuffled. Padding stays small when lengths vary a lot, and the batch
    composition still changes every epoch.
    """
    order = list(range(len(lengths)))
    rng.shuffle(order)
    bucket = batch_size * bucket_batches
    batches = []
    for start in range(0, len(order), bucket):
        chunk = sorted(order[start : start + bucket], key=lambda i: lengths[i])
        batches.extend(chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size))
    rng.shuffle(batches)
    return batches


def token_chunks(batch: list[int], lengths: list[int], max_tokens: int | None) -> list[list[int]]:
    """Split one batch into consecutive chunks of at most `max_tokens` padded tokens.

    The padded size of a chunk is its number of samples times its longest
    prompt. A sample longer than `max_tokens` gets a chunk of its own.
    """
    if max_tokens is None:
        return [list(batch)]
    chunks: list[list[int]] = []
    current: list[int] = []
    longest = 0
    for index in batch:
        new_longest = max(longest, lengths[index])
        if current and (len(current) + 1) * new_longest > max_tokens:
            chunks.append(current)
            current, new_longest = [], lengths[index]
        current.append(index)
        longest = new_longest
    if current:
        chunks.append(current)
    return chunks


def checkpoint_dir(out_dir: Path, step: int, cv_fold: int | None = None) -> Path:
    """Where `save_every_eval` keeps the adapter of the point after `step` optimizer steps.

    `out_dir` is `output_paths(...)["dir"]`; a fold run prefixes the fold.
    """
    name = f"checkpoint-{step}" if cv_fold is None else f"fold{cv_fold}.checkpoint-{step}"
    return Path(out_dir) / name


def output_paths(run_id: str, cv_fold: int | None) -> dict[str, Path]:
    """Where a run writes. A fold run writes only under runs/<run_id>/oof/.

    Keys: dir, log, info, adapter, head, scores (the trainer's validation
    scores of a full run; the out-of-fold scores of a fold run).
    """
    run_dir = Path("runs") / run_id
    if cv_fold is None:
        return {
            "dir": run_dir,
            "log": run_dir / "train_log.jsonl",
            "info": run_dir / "run_info.json",
            "adapter": run_dir / "adapter",
            "head": run_dir / "head.pt",
            "scores": run_dir / "trainer_val_scores.jsonl",
        }
    oof = run_dir / "oof"
    return {
        "dir": oof,
        "log": oof / f"fold{cv_fold}.log.jsonl",
        "info": oof / f"fold{cv_fold}.run_info.json",
        "adapter": oof / f"fold{cv_fold}.adapter",
        "head": oof / f"fold{cv_fold}.adapter" / "head.pt",
        "scores": oof / f"fold{cv_fold}.jsonl",
    }


def write_scores(path: Path, rows: list[dict], scores) -> None:
    """`{"id", "score"}` lines, written to a side file and then moved into place."""
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        for row, score in zip(rows, scores):
            handle.write(json.dumps({"id": row["id"], "score": float(score)}) + "\n")
    partial.replace(path)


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
    parser.add_argument("--cv-fold", type=int, help="train on the other folds, score this one (see above)")
    parser.add_argument("--limit-train", type=int, help="seeded random subset, for quick checks")
    parser.add_argument("--limit-val", type=int, help="seeded random subset, for quick checks")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-every-eval", action="store_const", const=True,
                        help="keep every evaluated adapter in runs/<run_id>/checkpoint-<step>/")
    args = parser.parse_args()
    config = load_config(
        args.config, {"run_id": args.run_id, "seed": args.seed, "lr": args.lr, "epochs": args.epochs,
                      "save_every_eval": args.save_every_eval}
    )

    import peft
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import get_linear_schedule_with_warmup

    started_at_commit = git_commit()  # the checkout may move on while this runs
    if config["gdn_kernel"] == "linear_backward":
        from train import gdn_kernel

        gdn_kernel.install()

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    train = [row for path in config["train_files"] for row in read_jsonl(path)]
    if any(str(row.get("id", "")).startswith(TEST_ID_PREFIX) for row in train):
        raise SystemExit("the S-Labs test split must not be used for training or validation")
    if args.cv_fold is None:
        val = read_jsonl(config["val_file"])
    else:
        if any("label" not in row for row in train):
            raise SystemExit("every training and validation sample needs a label")
        train, val = split_fold(train, int(config["cv_folds"]), int(config["cv_seed"]), args.cv_fold)
    if any(str(row.get("id", "")).startswith(TEST_ID_PREFIX) for row in train + val):
        raise SystemExit("the S-Labs test split must not be used for training or validation")
    if any("label" not in row for row in train + val):
        raise SystemExit("every training and validation sample needs a label")
    subset_rng = random.Random(seed)
    if args.limit_train is not None:
        train = subset_rng.sample(train, min(args.limit_train, len(train)))
    if args.limit_val is not None:
        val = subset_rng.sample(val, min(args.limit_val, len(val)))

    paths = output_paths(config["run_id"], args.cv_fold)
    paths["dir"].mkdir(parents=True, exist_ok=True)

    mode = config["prompt_mode"]
    names = config["option_names"]
    template_kwargs = config["chat_template_kwargs"]
    readout, input_format = config["readout"], config["input_format"]
    tokenizer = decision.load_tokenizer(config["model"], config["revision"])
    code_ids = decision.option_token_ids(tokenizer, names) if readout == "option_logits" else None
    if input_format == "raw":
        decision.check_raw_end_token(tokenizer)
    fixed_layout = inference_layout(names)

    def render(row: dict, layout: OptionLayout) -> str:
        return decision.render_input(tokenizer, row, input_format, mode, layout, template_kwargs)

    def token_lengths(rows: list[dict]) -> list[int]:
        texts = [render(row, fixed_layout) for row in rows]
        return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]

    # Lengths under the inference layout. Shuffling renames and reorders the
    # same pieces, so the batch check below only guards against a small drift.
    train_lengths = token_lengths(train)
    val_lengths = token_lengths(val)
    max_length = int(config["max_length"])
    micro_tokens = None if config["micro_batch_tokens"] is None else int(config["micro_batch_tokens"])
    too_long = [i for i, n in enumerate(train_lengths) if n > max_length]
    if too_long and not config["drop_too_long"]:
        raise SystemExit(
            f"{len(too_long)} training prompts exceed max_length={max_length} "
            f"(longest {max(train_lengths)}); raise it or set drop_too_long"
        )
    if too_long:
        dropped = set(too_long)
        train = [row for i, row in enumerate(train) if i not in dropped]
        train_lengths = [n for i, n in enumerate(train_lengths) if i not in dropped]
    if max(val_lengths) > max_length:
        raise SystemExit(f"a validation prompt has {max(val_lengths)} tokens, max_length is {max_length}")

    if args.device.startswith("cuda"):
        # Under Windows/WSL the driver can spill into shared system memory
        # instead of failing, and training then crawls. The cap makes a run that
        # does not fit stop with an out-of-memory error.
        total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(config["gpu_memory_limit_gb"]) / total_gb))

    lm = decision.load_base_model(config["model"], config["revision"], config["dtype"])
    base_commit = decision.resolve_commit(config["model"], config["revision"])
    if config["gradient_checkpointing"]:
        lm.gradient_checkpointing_enable()
    lora = LoraConfig(
        r=int(config["lora_rank"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        target_modules=config["lora_targets"],
        bias="none",
    )
    # The base weights stay frozen in bf16; peft keeps the LoRA weights in
    # float32 and casts the LoRA branch back to the layer's dtype. No autocast
    # here or in DecisionScorer, so both run the same arithmetic.
    hidden_size = lm.get_decoder().config.hidden_size
    init_std = float(getattr(lm.config, "initializer_range", 0.02))
    model = get_peft_model(lm, lora).to(args.device)
    head = None
    if readout == "head":
        # Created after the LoRA weights, so the base and LoRA initialisation
        # draw the same random numbers as in a decision-model run.
        head = decision.new_head(hidden_size, init_std).to(args.device)
        head.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if head is not None:
        trainable += list(head.parameters())
    n_trainable = sum(p.numel() for p in trainable)

    def forward(rows: list[dict], layouts: list[OptionLayout]):
        """Class logits (batch, 2: benign, injection) and labels for a batch."""
        encoded = decision.encode_batch(tokenizer, [render(r, l) for r, l in zip(rows, layouts)])
        if encoded["input_ids"].shape[1] > max_length:
            raise ValueError(f"prompt has {encoded['input_ids'].shape[1]} tokens, max_length is {max_length}")
        encoded = encoded.to(args.device)
        labels = torch.tensor([int(r["label"]) for r in rows], device=args.device)
        if head is not None:
            logits = decision.head_logits(model, head, encoded["input_ids"], encoded["attention_mask"])
            return logits, labels
        pairs = torch.tensor([decision.pair_ids(l, code_ids) for l in layouts], device=args.device)
        logits = decision.option_pair_logits(model, encoded["input_ids"], encoded["attention_mask"], pairs)
        return logits, labels

    def evaluate() -> tuple[float, np.ndarray]:
        model.eval()
        scores = np.empty(len(val))
        total = 0.0
        with torch.inference_mode():
            for batch_idx in decision.length_sorted_batches(val_lengths, config["eval_batch_size"]):
                for chunk in token_chunks(batch_idx, val_lengths, micro_tokens):
                    rows = [val[i] for i in chunk]
                    logits, labels = forward(rows, [fixed_layout] * len(rows))
                    total += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
                    scores[chunk] = torch.softmax(logits, dim=-1)[:, 1].tolist()
        model.train()
        return total / len(val), scores

    def f1_at_half(scores: np.ndarray) -> float:
        labels = np.array([r["label"] for r in val])
        pred = scores > 0.5
        tp = int((pred & (labels == 1)).sum())
        fp = int((pred & (labels == 0)).sum())
        fn = int((~pred & (labels == 1)).sum())
        return 2 * tp / (2 * tp + fp + fn) if tp else 0.0

    optimizer = torch.optim.AdamW(trainable, lr=float(config["lr"]), weight_decay=config["weight_decay"])
    batch_size, accum = int(config["batch_size"]), int(config["grad_accum"])
    steps_per_epoch = math.ceil(math.ceil(len(train) / batch_size) / accum)
    total_steps = steps_per_epoch * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(config["warmup_ratio"] * total_steps), total_steps
    )
    evaluate_after = set(eval_steps(steps_per_epoch, config["evals_per_epoch"], config["epochs"]))
    if config["checkpoint"] == "last":
        evaluate_after = set()

    rng = random.Random(seed)
    best = {"val_loss": float("inf")}
    best_scores = None
    log_path = paths["log"]
    log_path.write_text("", encoding="utf-8")
    started = time.time()
    eval_seconds = 0.0
    diverged = False
    step = 0
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for epoch in range(1, config["epochs"] + 1):
        batches = bucketed_batches(train_lengths, batch_size, rng)
        running, seen = 0.0, 0
        for number, batch_idx in enumerate(batches, start=1):
            batch_loss = 0.0
            for chunk in token_chunks(batch_idx, train_lengths, micro_tokens):
                rows = [train[i] for i in chunk]
                layouts = [training_layout(config, epoch, str(r["id"])) for r in rows]
                logits, labels = forward(rows, layouts)
                loss = torch.nn.functional.cross_entropy(logits, labels)
                if not torch.isfinite(loss):
                    diverged = True
                    break
                # Weighted by the chunk's share, the chunk gradients add up to
                # the gradient of the mean loss over the whole batch.
                (loss * (len(chunk) / len(batch_idx)) / accum).backward()
                batch_loss += loss.item() * len(chunk)
            if diverged:
                break
            running += batch_loss
            seen += len(batch_idx)
            if number % accum and number != len(batches):
                continue
            torch.nn.utils.clip_grad_norm_(trainable, config["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                print(
                    json.dumps({"step": step, "of": total_steps, "train_loss": round(running / seen, 4),
                                "elapsed_s": round(time.time() - started, 1)}),
                    flush=True,
                )
            if step not in evaluate_after:
                continue
            eval_started = time.time()
            val_loss, scores = evaluate()
            eval_seconds += time.time() - eval_started
            record = {
                "step": step,
                "epoch": round(step / steps_per_epoch, 3),
                "train_loss": running / seen,
                "val_loss": val_loss,
                "val_f1_at_0.5": f1_at_half(scores),
                "elapsed_s": round(time.time() - started, 1),
            }
            running, seen = 0.0, 0
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            if not math.isfinite(val_loss):
                diverged = True
                break
            if config["save_every_eval"]:
                model.save_pretrained(checkpoint_dir(paths["dir"], step, args.cv_fold))
                if head is not None:
                    decision.save_head(head, checkpoint_dir(paths["dir"], step, args.cv_fold) / "head.pt")
            if val_loss < best["val_loss"]:
                best = record
                best_scores = scores
                model.save_pretrained(paths["adapter"])
                if head is not None:
                    decision.save_head(head, paths["head"])
                if args.cv_fold is None:
                    # The trainer's own scores at the kept checkpoint. Reported
                    # numbers come from guard.batch; this file only lets one check
                    # that both paths give the same scores.
                    write_scores(paths["scores"], val, scores)
        if diverged:
            break

    if config["checkpoint"] == "last" and not diverged:
        best = {"checkpoint": "last", "step": step, "epoch": round(step / steps_per_epoch, 3)}
        model.save_pretrained(paths["adapter"])
        if head is not None:
            decision.save_head(head, paths["head"])
    if args.cv_fold is not None and not diverged and best_scores is not None:
        # Written once, at the end: a fold whose file exists is complete.
        write_scores(paths["scores"], val, best_scores)

    info = {
        "config": config,
        "config_file": args.config,
        "cv_fold": args.cv_fold,
        "limit_train": args.limit_train,
        "limit_val": args.limit_val,
        "diverged": diverged,
        "best": best,
        "n_train": len(train),
        "n_val": len(val),
        "n_train_dropped_too_long": len(too_long),
        "train_prompt_tokens": {
            "median": int(np.median(train_lengths)),
            "p99": int(np.percentile(train_lengths, 99)),
            "max": int(max(train_lengths)),
        },
        "optimizer_steps": step,
        "steps_per_epoch": steps_per_epoch,
        "trainable_parameters": n_trainable,
        "head": None if head is None else {"init_std": init_std, "hidden_size": hidden_size, "lr": float(config["lr"])},
        "option_token_ids": code_ids,
        "padding_side": tokenizer.padding_side,
        "chat_template_kwargs": decision.DEFAULT_CHAT_TEMPLATE_KWARGS if template_kwargs is None else template_kwargs,
        "base_model_commit": base_commit,
        "train_seconds": round(time.time() - started, 1),  # whole loop, evaluations included
        "eval_seconds": round(eval_seconds, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_gpu_mem_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "git_commit": started_at_commit,
    }
    paths["info"].write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("best:", json.dumps(best))
    if diverged:
        raise SystemExit("training diverged (non-finite loss); lower the learning rate")


if __name__ == "__main__":
    main()

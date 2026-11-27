"""Generate raw base documents with an open model on one GPU.

Usage (on the GPU PC, inside the lane checkout):
    CUDA_VISIBLE_DEVICES=1 uv run python -m dataprep.basedocs.generate --config configs/basedocs/trainval.yaml
    uv run python -m dataprep.basedocs.generate --config configs/basedocs/trainval.yaml --dry-run 3

The plan (see ``plan.py``) is deterministic. Each finished batch is appended to
``runs/<run_id>/raw.jsonl`` at once, one line per spec, so an interrupted run
continues where it stopped: specs that already have a line are skipped. Nothing
is filtered here; ``build.py`` parses and filters the raw outputs, which lets
the filters change without generating again.

Raw line: ``{"spec": {...}, "raw": "<model output>", "finished": bool,
"n_new_tokens": int, "model": "<id>"}``.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import zlib
from pathlib import Path

import yaml

from dataprep.basedocs.inventories import tool_by_name
from dataprep.basedocs.plan import MAX_NEW_TOKENS, build_prompt, make_plan

DEFAULTS = {
    "seed": 0,
    "hard_share": 0.2,
    "temperature": 1.0,
    "top_p": 0.95,
    "chat_template_kwargs": {},
    # Upper bound of (prompt + new) tokens in one batch; sets the batch size per bucket.
    "token_budget": 20000,
    "max_batch_size": 48,
    "prompt_tokens_estimate": 520,
    "gpu_memory_fraction": 0.92,
    "dtype": "bfloat16",
    "notes": "",
}
REQUIRED = ("run_id", "inventory", "model", "n_docs", "n_short")


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    gen = raw.get("generate", {})
    unknown = set(gen) - set(DEFAULTS) - set(REQUIRED)
    if unknown:
        raise SystemExit(f"unknown generate keys: {sorted(unknown)}")
    missing = [key for key in REQUIRED if key not in gen]
    if missing:
        raise SystemExit(f"missing generate keys: {missing}")
    return {**DEFAULTS, **gen}


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def drop_cut_off_tail(path: Path) -> None:
    """Remove a last line without a line break (an interrupted write) so that appending stays valid."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def read_done(path: Path) -> set[str]:
    done: set[str] = set()
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    try:
                        done.add(json.loads(line)["spec"]["spec_id"])
                    except (json.JSONDecodeError, KeyError):
                        continue  # a line cut off by an interruption
    return done


def make_batches(specs: list[dict], config: dict) -> list[list[dict]]:
    """Batches of one bucket each, sized by the token budget, in a fixed shuffled order."""
    batches: list[list[dict]] = []
    by_bucket: dict[str, list[dict]] = {}
    for spec in specs:
        by_bucket.setdefault(spec["bucket"], []).append(spec)
    for bucket, items in sorted(by_bucket.items()):
        # Rows of one tool and format have similar lengths, so a batch wastes fewer
        # steps waiting for its longest row. The batch order is shuffled below.
        items = sorted(items, key=lambda s: (s["tool"], s["format"] == "text", s["kind"], s["spec_id"]))
        per_row = config["prompt_tokens_estimate"] + MAX_NEW_TOKENS[bucket]
        size = max(1, min(config["max_batch_size"], config["token_budget"] // per_row))
        batches += [items[i : i + size] for i in range(0, len(items), size)]
    random.Random(config["seed"]).shuffle(batches)
    return batches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, help="only the first N document specs and N//10 short specs (smoke test)")
    parser.add_argument("--run-id", help="override the run id (smoke tests)")
    parser.add_argument("--dry-run", type=int, metavar="N", help="print N prompts and stop; no model is loaded")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # names with accents; the Windows console default cannot print them
    config = load_config(args.config)
    if args.run_id:
        config["run_id"] = args.run_id

    n_docs, n_short = config["n_docs"], config["n_short"]
    if args.limit:
        n_docs, n_short = min(n_docs, args.limit), min(n_short, max(1, args.limit // 10))
    plan = make_plan(config["seed"], config["inventory"], n_docs, n_short, config["hard_share"])

    if args.dry_run:
        for spec in random.Random(0).sample(plan, min(args.dry_run, len(plan))):
            print("=" * 100)
            print(json.dumps(spec, ensure_ascii=False))
            print("-" * 100)
            print(build_prompt(spec, tool_by_name(spec["inventory"], spec["tool"])))
        return

    out_dir = Path("runs") / config["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"
    drop_cut_off_tail(raw_path)
    done = read_done(raw_path)
    todo = [spec for spec in plan if spec["spec_id"] not in done]
    batches = make_batches(todo, config)
    print(f"plan={len(plan)} done={len(done)} todo={len(todo)} batches={len(batches)}", flush=True)
    if not todo:
        return

    # The cache grows by one token per step, so the allocator sees a new block size
    # every step. Without these two settings its reserved memory creeps up to the
    # whole card, and under WSL the driver then spills into shared system memory
    # instead of failing: generation keeps running several times slower.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(float(config["gpu_memory_fraction"]))

    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_started = time.time()
    model = AutoModelForCausalLM.from_pretrained(config["model"], dtype=getattr(torch, config["dtype"]))
    model.to(args.device)
    model.eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tokenizer.eos_token_id}
    eos_ids.discard(None)
    revision = getattr(model.config, "_commit_hash", None)

    info = {
        "config": config,
        "limit": args.limit,
        "model_revision": revision,
        "eos_token_ids": sorted(eos_ids),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "git_commit": git_commit(),
        "load_seconds": round(time.time() - load_started, 1),
        "sessions": [],
    }
    info_path = out_dir / "run_info.json"
    if info_path.exists():
        info["sessions"] = json.loads(info_path.read_text(encoding="utf-8")).get("sessions", [])
    session = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_todo": len(todo), "n_written": 0, "seconds": 0.0, "new_tokens": 0}
    info["sessions"].append(session)

    def run_batch(specs: list[dict], seed: int) -> list[dict]:
        prompts = [build_prompt(spec, tool_by_name(spec["inventory"], spec["tool"])) for spec in specs]
        enc = tokenizer.apply_chat_template(
            [[{"role": "user", "content": prompt}] for prompt in prompts],
            add_generation_prompt=True,
            padding=True,
            return_tensors="pt",
            return_dict=True,
            **config["chat_template_kwargs"],
        ).to(args.device)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            out = model.generate(
                **enc,
                do_sample=True,
                temperature=float(config["temperature"]),
                top_p=float(config["top_p"]),
                max_new_tokens=MAX_NEW_TOKENS[specs[0]["bucket"]],
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        new = out[:, enc["input_ids"].shape[1] :]
        rows = []
        for spec, ids in zip(specs, new.tolist()):
            finished = any(token in eos_ids for token in ids)
            # Count tokens up to the first end token; the rest is padding.
            length = next((i for i, token in enumerate(ids) if token in eos_ids), len(ids))
            rows.append(
                {
                    "spec": spec,
                    "raw": tokenizer.decode(ids[:length], skip_special_tokens=True),
                    "finished": finished,
                    "n_new_tokens": length,
                    "model": config["model"],
                }
            )
        return rows

    started = time.time()
    torch.cuda.reset_peak_memory_stats()
    queue = list(enumerate(batches))
    with raw_path.open("a", encoding="utf-8", newline="\n") as handle:
        while queue:
            index, specs = queue.pop(0)
            try:
                rows = run_batch(specs, config["seed"] * 1_000_003 + zlib.crc32(specs[0]["spec_id"].encode()) % 1_000_000)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(specs) == 1:
                    raise
                half = len(specs) // 2
                print(f"out of memory at batch size {len(specs)}; splitting", flush=True)
                queue[:0] = [(index, specs[:half]), (index, specs[half:])]
                continue
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
            handle.flush()
            session["n_written"] += len(rows)
            session["new_tokens"] += sum(row["n_new_tokens"] for row in rows)
            session["seconds"] = round(time.time() - started, 1)
            session["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
            rate = session["n_written"] / max(session["seconds"], 1e-6)
            remaining = len(todo) - session["n_written"]
            print(
                f"batch {index + 1}/{len(batches)} bucket={specs[0]['bucket']} size={len(specs)} "
                f"written={session['n_written']}/{len(todo)} elapsed={session['seconds']:.0f}s "
                f"eta={remaining / max(rate, 1e-6) / 60:.0f}min finished={sum(r['finished'] for r in rows)}/{len(rows)}",
                flush=True,
            )
    print("generation complete", flush=True)


if __name__ == "__main__":
    main()

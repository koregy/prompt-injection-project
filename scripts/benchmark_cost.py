"""Cost of one guard condition on one GPU (plan v7, "Cost measurement").

measure: loads the guard from its config and measures, through the real code
path (`Guard.check`, windowing included):

- latency per check at batch 1 (median, p95) for content of about 50, 200,
  1,000 and 4,000 tokens of the scorer's tokenizer, cut from real tool-output
  text (`--text-file`, e.g. basedocs eval) repeated to length;
- throughput (checks per second) at several scorer batch sizes, on contents of
  one length, windows included;
- input tokens: content tokens and the tokens the prompt adds, over a sample
  file (`--token-file`, e.g. S-Labs validation) and at each benchmark length;
- peak GPU memory (allocated by torch) after loading, per length at batch 1,
  and per throughput batch;
- parameter count (base, LoRA, head) and FLOPs per check counted by
  torch.utils.flop_counter (matmul, convolution and attention ops only; the
  elementwise work of the recurrent layers is not counted), next to the
  2 x parameters x input tokens estimate;
- the GPU load: nvidia-smi before, during (sampled every 2 s) and after. The
  memory other processes hold on the measured GPU is nvidia-smi's used memory
  minus what this process reserved; utilisation cannot be split per process.

collect: training cost from run folders (run_info.json and folder sizes).

Labels are never read.

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/benchmark_cost.py measure --config configs/guard/D-basic.yaml \
        --name D-basic --text-file data/processed/basedocs/eval.jsonl \
        --token-file data/processed/s-labs/validation.jsonl --out runs/cost-benchmark/D-basic.json
    uv run python scripts/benchmark_cost.py collect --out runs/cost-benchmark/training.json runs/<run_id> ...
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guard.config import load_config  # noqa: E402
from guard.guard import Guard  # noqa: E402
from guard.windowing import text_windows  # noqa: E402


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def nvidia_smi() -> list[dict]:
    fields = "index,memory.used,memory.total,utilization.gpu"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.strip().splitlines():
        index, used, total, util = (x.strip() for x in line.split(","))
        rows.append({"index": int(index), "memory_used_mb": int(used), "memory_total_mb": int(total),
                     "utilization_pct": int(util)})
    return rows


class LoadSampler:
    """Samples nvidia-smi every `period` seconds while measurements run."""

    def __init__(self, torch, physical_index: int | None, period: float = 2.0) -> None:
        self.torch, self.index, self.period = torch, physical_index, period
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            rows = nvidia_smi()
            reserved_mb = self.torch.cuda.memory_reserved() / 2**20
            self.samples.append({"t": time.time(), "rows": rows, "own_reserved_mb": reserved_mb})
            self._stop.wait(self.period)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def summary(self) -> dict:
        own, other_gpus = [], {}
        for sample in self.samples:
            for row in sample["rows"]:
                if row["index"] == self.index:
                    own.append({"util": row["utilization_pct"],
                                "foreign_mb": row["memory_used_mb"] - sample["own_reserved_mb"]})
                else:
                    other_gpus.setdefault(row["index"], []).append(row["utilization_pct"])
        return {
            "n_samples": len(self.samples),
            "measured_gpu": self.index,
            # nvidia-smi used memory minus this process's reserved memory; the
            # CUDA context of this process (~0.3-0.6 GB) is included.
            "measured_gpu_foreign_memory_mb_max": max((o["foreign_mb"] for o in own), default=None),
            "measured_gpu_utilization_pct_median": statistics.median([o["util"] for o in own]) if own else None,
            "other_gpus_utilization_pct_median": {
                str(k): statistics.median(v) for k, v in other_gpus.items()
            },
        }


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def input_token_counter(scorer):
    """record -> tokens the model reads for it (special tokens included)."""
    tokenizer = scorer._tokenizer
    kind = scorer.describe()["type"]
    if kind in ("decision", "reason_judge", "d3"):  # prompt tokens; generated tokens are counted apart
        return lambda r: len(tokenizer(scorer.render(r), add_special_tokens=False)["input_ids"])
    if kind == "masked_lm":
        return lambda r: len(tokenizer(scorer.render(r), add_special_tokens=True)["input_ids"])
    if kind == "encoder":
        return lambda r: len(tokenizer(r["content"], add_special_tokens=True)["input_ids"])
    raise ValueError(f"no token counter for backend {kind!r}")


def parameter_counts(scorer) -> dict:
    runtime = getattr(scorer._model, "runtime", None)
    if runtime is not None and hasattr(runtime, "parameter_count"):  # d3: backbone + readout
        readout = runtime.readout.numel()
        total = runtime.parameter_count()
        return {"total": total, "base": total - readout, "lora": 0, "head": readout}
    model = scorer._model
    total = sum(p.numel() for p in model.parameters())
    lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    head = getattr(scorer, "_head", None)
    head_n = 0 if head is None else sum(p.numel() for p in head.parameters())
    return {"total": total + head_n, "base": total - lora, "lora": lora, "head": head_n}


def window_records(guard: Guard, content: str, source: str = "tool_output") -> list[dict]:
    """The records `Guard._score` would send to the scorer for this content."""
    config = guard.config
    if config.window_tokens is None:
        ranges = [(0, len(content))]
    else:
        ranges = text_windows(content, guard._token_spans(content), config.window_tokens, config.window_stride)
    return [{"id": f"w{i}", "user_request": "", "source": source, "content": content[a:b]}
            for i, (a, b) in enumerate(ranges)]


def content_of_length(text: str, spans, start_token: int, n_tokens: int) -> str:
    """Characters of tokens [start_token, start_token + n_tokens) of `text`."""
    first = spans[start_token][0]
    last = spans[start_token + n_tokens - 1][1]
    return text[first:last]


def measure(args) -> dict:
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    physical = int(visible.split(",")[0]) if visible and visible.split(",")[0].isdigit() else None
    if torch.cuda.is_available():
        total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        # Under WSL an over-full GPU spills to system memory instead of failing.
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_limit_gb / total_gb))
    report = {"name": args.name, "config_file": args.config, "gpu_before": nvidia_smi(),
              "cuda_visible_devices": visible, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}

    config = load_config(args.config)
    torch.cuda.reset_peak_memory_stats()
    load_started = time.perf_counter()
    guard = Guard(config)
    torch.cuda.synchronize()
    report["load_seconds"] = round(time.perf_counter() - load_started, 2)
    scorer = guard.scorer
    report["backend"] = scorer.describe()
    report["window"] = {"max_tokens": config.window_tokens, "stride": config.window_stride}
    report["parameters"] = parameter_counts(scorer)
    report["memory_after_load_gb"] = round(torch.cuda.memory_allocated() / 2**30, 3)
    count_input = input_token_counter(scorer)
    spans_of = guard._token_spans

    # Input tokens over a real sample file (S-Labs validation: short user inputs).
    rows = read_jsonl(args.token_file)
    content_tokens, input_tokens = [], []
    for row in rows:
        content_tokens.append(len(spans_of(row["content"])))
        input_tokens.append(sum(count_input(r) for r in window_records(guard, row["content"], row["source"])))
    added = [i - c for i, c in zip(input_tokens, content_tokens)]
    report["token_file"] = {
        "file": args.token_file, "n": len(rows),
        "content_tokens_median": statistics.median(content_tokens),
        "input_tokens_median": statistics.median(input_tokens),
        "added_tokens_median": statistics.median(added),
        "content_share_of_input_mean": statistics.mean(c / i for c, i in zip(content_tokens, input_tokens)),
    }

    # Long tool-output text for the benchmark lengths.
    docs = read_jsonl(args.text_file)
    text = "\n\n".join(d["content"] for d in docs)
    spans = spans_of(text)
    need = max(args.lengths) + max(args.throughput_lengths) * args.throughput_contents
    while len(spans) < need:
        text = text + "\n\n" + text
        spans = spans_of(text)

    results = []
    with LoadSampler(torch, physical) as sampler:
        for n in args.lengths:
            content = content_of_length(text, spans, 0, n)
            records = window_records(guard, content)
            entry = {
                "content_tokens_target": n,
                "content_tokens": len(spans_of(content)),
                "n_windows": len(records),
                "input_tokens": sum(count_input(r) for r in records),
            }
            for _ in range(args.warmup):
                guard.check("", "tool_output", content)
            torch.cuda.reset_peak_memory_stats()
            latencies = []
            log = getattr(scorer, "generation_log", None)  # generating judge only
            log_start = None if log is None else len(log)
            for _ in range(args.reps):
                result = guard.check("", "tool_output", content)
                if result.score is None:
                    raise RuntimeError(f"check failed: {result.error}")
                latencies.append(result.latency_ms)
            entry["latency_ms_median"] = round(statistics.median(latencies), 2)
            entry["latency_ms_p90"] = round(percentile(latencies, 0.90), 2)
            entry["latency_ms_p95"] = round(percentile(latencies, 0.95), 2)
            entry["reps"], entry["warmup"] = args.reps, args.warmup
            entry["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            if log is not None:
                generated = [e["generated_tokens"] for e in log[log_start:]]
                entry["generated_tokens_median"] = statistics.median(generated)
                entry["generated_tokens_mean"] = round(statistics.mean(generated), 2)
                entry["read_paths"] = sorted({e["path"] for e in log[log_start:]})
            # torch's counter asserts on grouped-query attention (Qwen3.5's
            # attention layers): then no counted value is reported. Generation
            # and d3's own runtime can fail it in other ways; same treatment.
            try:
                flops = FlopCounterMode(display=False)
                with flops:
                    scorer.score(records)
                entry["flops_counted"] = int(flops.get_total_flops())
            except Exception as exc:  # noqa: BLE001 - a missing count, not a failed benchmark
                entry["flops_counted"] = None
                entry["flops_counter_error"] = f"{type(exc).__name__} in torch.utils.flop_counter"
            entry["flops_estimate_2_params_tokens"] = 2 * report["parameters"]["total"] * entry["input_tokens"]
            results.append(entry)
            print(json.dumps(entry), flush=True)
        report["batch1"] = results

        throughput = []
        original_batch = scorer.batch_size
        for n in args.throughput_lengths:
            contents = [content_of_length(text, spans, k * n, n) for k in range(args.throughput_contents)]
            records = [r for c in contents for r in window_records(guard, c)]
            for b in args.batch_sizes:
                scorer.batch_size = b
                try:
                    scorer.score(records[:b])  # warm-up at this shape
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    scorer.score(records)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - started
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    throughput.append({"content_tokens": n, "batch_size": b, "oom": True})
                    break
                entry = {
                    "content_tokens": n, "batch_size": b, "n_contents": len(contents), "n_windows": len(records),
                    "checks_per_second": round(len(contents) / seconds, 2),
                    "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                }
                throughput.append(entry)
                print(json.dumps(entry), flush=True)
        scorer.batch_size = original_batch
        report["throughput"] = throughput
    report["load_during_measurement"] = sampler.summary()
    report["gpu_after"] = nvidia_smi()
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    report["versions"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
                          "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    try:
        import transformers

        report["versions"]["transformers"] = transformers.__version__
    except ImportError:
        pass
    return report


def folder_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def collect(run_dirs: list[str]) -> list[dict]:
    rows = []
    for run_dir in map(Path, run_dirs):
        info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
        saved = {}
        for name in ("model", "adapter", "head.pt"):
            path = run_dir / name
            if path.exists():
                saved[name] = folder_bytes(path.resolve())
        rows.append({
            "run": run_dir.name,
            "train_seconds": info.get("train_seconds"),
            "eval_seconds": info.get("eval_seconds"),
            "peak_gpu_mem_gb": info.get("peak_gpu_mem_gb"),
            "peak_gpu_mem_reserved_gb": info.get("peak_gpu_mem_reserved_gb"),
            "trainable_parameters": info.get("trainable_parameters"),
            "n_train": info.get("n_train"),
            "epochs": info.get("config", {}).get("epochs"),
            "best": info.get("best"),
            "saved_bytes": saved,
            "gpu": info.get("gpu"),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--config", required=True)
    m.add_argument("--name", required=True)
    m.add_argument("--text-file", required=True, help="JSONL with `content` (tool outputs) for the lengths")
    m.add_argument("--token-file", required=True, help="JSONL in the shared format for input-token counts")
    m.add_argument("--out", required=True)
    m.add_argument("--lengths", type=int, nargs="+", default=[50, 200, 1000, 4000])
    m.add_argument("--reps", type=int, default=30)
    m.add_argument("--warmup", type=int, default=3)
    m.add_argument("--throughput-lengths", type=int, nargs="+", default=[50, 200, 1000])
    m.add_argument("--throughput-contents", type=int, default=128)
    m.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16, 64])
    m.add_argument("--memory-limit-gb", type=float, default=22.0)
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    c.add_argument("runs", nargs="+")
    args = parser.parse_args()

    report = measure(args) if args.mode == "measure" else {"runs": collect(args.runs)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k not in ("batch1", "throughput")}, indent=1)[:3000])


if __name__ == "__main__":
    main()

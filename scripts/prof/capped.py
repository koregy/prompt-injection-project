"""Run a module with this process's CUDA memory capped (shared GPU).

    python -m scripts.prof.capped guard.batch --config ... --input ...

When PF_GPU_CAP_MIB is set (the queue sets it only when another process already
holds memory on the card: free memory at the start minus a margin), the
process's memory fraction on device 0 is set to that share, and any later call
that would raise it (train.decision sets its own from gpu_memory_limit_gb) is
clamped to it. Past the cap the run stops with out-of-memory instead of
crowding the other job. Without the variable the module runs unchanged.
"""
from __future__ import annotations

import os
import runpy
import sys


def apply_cap() -> float | None:
    cap = os.environ.get("PF_GPU_CAP_MIB")
    if not cap:
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    total = torch.cuda.get_device_properties(0).total_memory
    fraction = max(0.01, min(1.0, int(cap) * 2**20 / total))
    original = torch.cuda.set_per_process_memory_fraction
    original(fraction, 0)

    def clamped(value, device=None):
        return original(min(float(value), fraction), device)

    torch.cuda.set_per_process_memory_fraction = clamped
    print(f"capped: CUDA memory fraction {fraction:.3f} of device 0 (PF_GPU_CAP_MIB={cap})", flush=True)
    return fraction


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m scripts.prof.capped <module> [args...]")
    module = sys.argv[1]
    sys.argv = sys.argv[1:]
    apply_cap()
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()

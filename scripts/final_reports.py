"""Produce the few eval.score reports the final tables need that did not exist.

Each job in the registry's ``generate`` list is one ``python -m eval.score``
call on an existing prediction file. The threshold source is copied from the
args of an existing report (``threshold_from``: its --threshold-data and
--threshold-preds), or is a frozen config; nothing is chosen here. The S-Labs
test set is refused outright.

Usage (worktree root):
    uv run python -I scripts/final_reports.py [--registry configs/final/conditions.yaml]
        [--main-root PATH] [--runs DIR ...] [--out-root runs] [--force] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def default_main_root() -> Path:
    parts = ROOT.parts
    return Path(*parts[: parts.index(".claude")]) if ".claude" in parts else ROOT


class RefusedJob(ValueError):
    pass


def _resolve(path: str, main_root: Path) -> Path:
    """Paths in reports' args are relative to the repository root they ran in."""
    p = Path(path)
    if p.is_absolute():
        return p
    return main_root / p


def _find(rel: str, roots: list[Path]) -> Path | None:
    for r in roots:
        if (r / rel).exists():
            return r / rel
    return None


def _forbid_test(*paths) -> None:
    for p in paths:
        s = str(p).replace("\\", "/").lower()
        if p and ("s-labs/test" in s or "s-labs__test" in s or "test.labels" in s):
            raise RefusedJob(f"{p}: the S-Labs test set is never scored or read here")


def build_command(job: dict, main_root: Path, roots: list[Path], out_root: Path) -> list[str]:
    """The eval.score argument list for one job (raises RefusedJob / FileNotFoundError)."""
    data = _resolve(job["data"], main_root)
    preds = _resolve(job["preds"], main_root)
    _forbid_test(job["data"], job["preds"], job.get("threshold_from"))
    cmd = ["--data", str(data), "--preds", str(preds), "--out", str(out_root / job["out"])]
    if job.get("threshold_from"):
        src = _find(job["threshold_from"], roots)
        if src is None:
            raise FileNotFoundError(f"threshold source report {job['threshold_from']} not found in {roots}")
        args = json.loads(src.read_text(encoding="utf-8"))["args"]
        td, tp = args.get("threshold_data"), args.get("threshold_preds")
        if not td or not tp:
            raise RefusedJob(f"{src}: has no --threshold-data/--threshold-preds to copy")
        _forbid_test(td, tp)
        tp_path = _resolve(tp, main_root)
        if not tp_path.exists() and str(tp).startswith("/"):
            raise FileNotFoundError(f"{src}: threshold preds {tp} are a remote path")
        cmd += ["--threshold-data", str(_resolve(td, main_root)), "--threshold-preds", str(tp_path)]
    if job.get("frozen_config"):
        cmd += ["--frozen-config", str(ROOT / job["frozen_config"])]
    if not job.get("threshold_from") and not job.get("frozen_config"):
        raise RefusedJob(f"{job['out']}: needs threshold_from or frozen_config")
    for p in (data, preds):
        if not p.exists():
            raise FileNotFoundError(str(p))
    return cmd


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--registry", type=Path, default=ROOT / "configs/final/conditions.yaml")
    p.add_argument("--main-root", type=Path, default=default_main_root())
    p.add_argument("--runs", type=Path, action="append", default=[],
                   help="runs roots to look up threshold_from reports (default: main runs/, ./runs)")
    p.add_argument("--out-root", type=Path, default=ROOT / "runs")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    roots = a.runs or [a.main_root / "runs", ROOT / "runs"]
    reg = yaml.safe_load(a.registry.read_text(encoding="utf-8"))
    failed = 0
    for job in reg.get("generate", []):
        out = a.out_root / job["out"]
        if out.exists() and not a.force:
            print(f"exists: {out}")
            continue
        try:
            cmd = build_command(job, a.main_root, roots, a.out_root)
        except (RefusedJob, FileNotFoundError) as e:
            print(f"skipped {job['out']}: {e}", file=sys.stderr)
            failed += 1
            continue
        print("eval.score " + " ".join(cmd))
        if a.dry_run:
            continue
        r = subprocess.run([sys.executable, "-m", "eval.score", *cmd], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print(f"failed {job['out']}: {r.stderr.strip()}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

"""Track W, W0: score mixing of D and D-noreq from existing prediction files (no model run).

For one checkpoint pair (same seed, same step) this writes derived prediction
files, one run folder per setting, that `eval.score` then scores
(`scripts/track_w_w0.sh`). No metric is computed here and no label is read.

  avg-l<λ>   (1 - λ) * s_Dnoreq + λ * s_D for every λ of the grid. λ = 0 is
             D-noreq alone (its own no-request prompt), λ = 1 is D alone.
             The decision threshold is picked later by eval.score, max F1 on
             extended/validation, the rule stage 5b used for every checkpoint.
  and        "block only if both block", each model at its own frozen
             threshold (max F1 on extended/validation of that checkpoint, read
             from the stage 5b report). The score written is
             min(r(s_D; t_D), r(s_N; t_N)) with r a monotone map that sends a
             model's threshold to 0.5:
                 r(s; t) = s / (2t)                          for s <= t
                 r(s; t) = max(0.5 + (s - t) / (2(1 - t)), next float above 0.5)   for s > t
             so "score > 0.5" holds exactly when both models flag (checked
             row by row before writing). It is scored with a frozen threshold 0.5.

    uv run python scripts/track_w_w0.py --d-preds <D run>/preds --n-preds <D-noreq run>/preds \
        --d-threshold-report <D ext-val report> --n-threshold-report <D-noreq ext-val report> \
        --out runs/track-w/w0/step2822
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.ensemble_preds import read_member  # noqa: E402

GRID = (0.0, 0.25, 0.5, 0.65, 0.75, 0.85, 1.0)
ABOVE_HALF = math.nextafter(0.5, 1.0)


def setting_name(lam: float) -> str:
    return f"avg-l{lam:.2f}"


def mix(n: dict[str, float], d: dict[str, float], lam: float) -> dict[str, float]:
    """(1 - lam) * n + lam * d per id; both files must cover the same ids."""
    if n.keys() != d.keys():
        raise ValueError("the two prediction files cover different ids")
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lambda must be in [0, 1], got {lam}")
    return {i: (1.0 - lam) * n[i] + lam * d[i] for i in d}


def rescale(s: float, t: float) -> float:
    """Monotone map of [0, 1] onto [0, 1] with s > t  <=>  rescale(s, t) > 0.5."""
    if not 0.0 < t < 1.0:
        raise ValueError(f"threshold must be in (0, 1), got {t}")
    if s <= t:
        return min(s / (2.0 * t), 0.5)
    return min(max(0.5 + (s - t) / (2.0 * (1.0 - t)), ABOVE_HALF), 1.0)


def both_block(n: dict[str, float], d: dict[str, float], t_n: float, t_d: float) -> dict[str, float]:
    """Score that is above 0.5 exactly when s_N > t_N and s_D > t_D (checked)."""
    if n.keys() != d.keys():
        raise ValueError("the two prediction files cover different ids")
    out = {}
    for i in d:
        score = min(rescale(n[i], t_n), rescale(d[i], t_d))
        if (score > 0.5) != (n[i] > t_n and d[i] > t_d):
            raise AssertionError(f"{i}: the derived score does not reproduce the both-block decision")
        out[i] = score
    return out


def threshold_from_report(path: str | Path) -> float:
    """Max-F1 threshold of a stage 5b extended/validation report (self_max_f1)."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    return float(report["results"]["full"]["self_max_f1"]["threshold"]["point"])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, scores: dict[str, float], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for i, s in scores.items():
            handle.write(json.dumps({"id": i, "score": s}) + "\n")
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--d-preds", required=True, help="preds/ folder of D at this step")
    p.add_argument("--n-preds", required=True, help="preds/ folder of D-noreq at this step")
    p.add_argument("--d-threshold-report", required=True)
    p.add_argument("--n-threshold-report", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    d_dir, n_dir, out = Path(args.d_preds), Path(args.n_preds), Path(args.out)
    sets = sorted(f.stem for f in d_dir.glob("*.jsonl") if (n_dir / f.name).exists())
    if not sets:
        raise SystemExit("no prediction file present in both folders")
    t_d, t_n = threshold_from_report(args.d_threshold_report), threshold_from_report(args.n_threshold_report)
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for name in sets:
        d_path, n_path = d_dir / f"{name}.jsonl", n_dir / f"{name}.jsonl"
        d, n = read_member(d_path), read_member(n_path)
        source = {"d_preds": str(d_path), "d_sha256": _sha256(d_path),
                  "n_preds": str(n_path), "n_sha256": _sha256(n_path), "created": created,
                  "script": "scripts/track_w_w0.py"}
        for lam in GRID:
            _write(out / setting_name(lam) / "preds" / f"{name}.jsonl", mix(n, d, lam),
                   {**source, "rule": "(1 - lambda) * s_Dnoreq + lambda * s_D", "lambda": lam})
        _write(out / "and" / "preds" / f"{name}.jsonl", both_block(n, d, t_n, t_d),
               {**source, "rule": "both block: min(r(s_D; t_D), r(s_N; t_N)), flagged iff > 0.5",
                "t_d": t_d, "t_n": t_n,
                "t_d_report": args.d_threshold_report, "t_n_report": args.n_threshold_report})
    frozen = out / "and" / "frozen.yaml"
    frozen.write_text(
        "# Track W, W0 'both block' rule (scripts/track_w_w0.py): the derived score is above 0.5\n"
        f"# exactly when s_D > {t_d!r} and s_Dnoreq > {t_n!r} (each checkpoint's own max-F1\n"
        "# threshold on extended/validation, stage 5b reports). Not a test-set config.\n"
        "frozen: true\nthreshold: 0.5\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "sets": sets, "t_d": t_d, "t_n": t_n,
                      "settings": [setting_name(x) for x in GRID] + ["and"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

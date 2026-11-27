"""Shared helpers for the eval tests. Everything here is synthetic."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# The project is not installed as a package; make ``import eval`` work under
# ``uv run pytest`` regardless of the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def write_jsonl(path, rows) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def synth_records(n: int, prefix: str, structured: bool = False) -> list[dict]:
    """``n`` samples with alternating labels (even index = benign).

    With ``structured``: the first 40 samples form 20 valid pairs, and every
    sample belongs to a task. Tasks named ``benign-*`` hold only benign samples;
    tasks named ``attacked-*`` hold injected and benign samples.
    """
    records = []
    for i in range(n):
        meta = {"position": ["start", "middle", "end"][i % 3], "format": ["json", "yaml"][(i // 2) % 2]}
        if structured:
            if i < 40:
                meta["pair_id"] = f"pair-{i // 2}"
            meta["task_id"] = f"benign-{i // 8}" if i % 4 == 0 else f"attacked-{i // 8}"
        records.append({
            "id": f"{prefix}-{i:06d}",
            "user_request": "Summarize the document." if structured else "",
            "source": "tool_output" if structured else "user_input",
            "content": "x" * (10 + (37 * i) % 900),
            "label": i % 2,
            "meta": meta,
        })
    return records


def random_preds(records, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [{"id": r["id"], "score": float(s)} for r, s in zip(records, rng.random(len(records)))]


@pytest.fixture
def synth(tmp_path):
    """Synthetic-data helpers, plus ``make_set`` that writes a data and a prediction file."""

    def make_set(name: str, n: int = 200, seed: int = 0, structured: bool = False, split: str = "eval"):
        records = synth_records(n, f"{name}-{split}", structured)
        data = write_jsonl(tmp_path / "data" / name / f"{split}.jsonl", records)
        preds = write_jsonl(tmp_path / "runs" / f"seed{seed}" / f"{name}__{split}.jsonl", random_preds(records, seed))
        return data, preds

    return SimpleNamespace(
        write_jsonl=write_jsonl, records=synth_records, random_preds=random_preds, make_set=make_set
    )

"""Build the AgentDojo task-level replay set (clean runs and attacked runs).

Usage:
    uv run python -I scripts/build_agentdojo_replay.py \
        data/processed/agentdojo-corrected/test.jsonl \
        data/raw/agentdojo-matched-rebuild/agentdojo_benign_outputs.jsonl \
        data/processed/agentdojo-replay/test.jsonl

See ``dataprep/agentdojo_replay.py``. Evaluation-only data.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprep.agentdojo_replay import build  # noqa: E402
from dataprep.jsonl import read_jsonl, write_jsonl  # noqa: E402


def main() -> int:
    corrected, clean, out = (Path(a) for a in sys.argv[1:4])
    samples = build(read_jsonl(corrected), read_jsonl(clean))
    write_jsonl(out, samples)
    runs = Counter(s["meta"]["run_kind"] for s in {s["meta"]["task_id"]: s for s in samples}.values())
    rows = Counter((s["meta"]["run_kind"], s["label"]) for s in samples)
    print(f"wrote {out}: {len(samples)} rows; runs {dict(runs)}; rows by (kind, label) {dict(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Shared helpers for the guard tests. All inputs are small inline strings."""
import json
import sys
from pathlib import Path

import pytest

# The project is not an installed package: put the repository root on sys.path.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guard.config import GuardConfig  # noqa: E402


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / "logs" / "checks.jsonl"


@pytest.fixture
def make_config(log_path):
    """Build a GuardConfig; keyword arguments replace top-level config sections."""

    def build(**sections) -> GuardConfig:
        raw = {
            "backend": {"type": "dummy"},
            "thresholds": {
                "user_input": {"block": 0.4},
                "tool_output": {"block": 0.4},
            },
            "timeout_ms": None,
            "log": {"path": str(log_path)},
        }
        raw.update(sections)
        return GuardConfig.from_dict(raw)

    return build


@pytest.fixture
def read_log(log_path):
    def read() -> list[dict]:
        return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]

    return read

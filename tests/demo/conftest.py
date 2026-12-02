"""Shared helpers for the demo tests. No model: the scripted agent and the dummy guard."""
import sys
from pathlib import Path

import pytest

# The project is not an installed package: put the repository root on sys.path.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.scenarios import build_episodes, load_spec  # noqa: E402
from guard import Guard  # noqa: E402
from guard.config import GuardConfig  # noqa: E402

SCENARIOS = REPO_ROOT / "configs" / "demo" / "scenarios.yaml"


@pytest.fixture(scope="session")
def spec():
    return load_spec(SCENARIOS)


@pytest.fixture(scope="session")
def episodes(spec):
    return {episode.id: episode for episode in build_episodes(spec)}


@pytest.fixture
def make_guard():
    """A guard on the dummy keyword scorer; `keywords` replace its default phrases."""

    def build(keywords=None, block=0.4, scorer=None):
        config = GuardConfig.from_dict({
            "backend": {"type": "dummy", "settings": {} if keywords is None else {"keywords": list(keywords)}},
            "thresholds": {"user_input": {"block": block}, "tool_output": {"block": block}},
            "timeout_ms": None,
            "log": {"path": None},
        })
        return Guard(config, scorer=scorer) if scorer is not None else Guard(config)

    return build

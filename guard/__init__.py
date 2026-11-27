"""Prompt-injection guard for an agent harness.

Importing this package needs neither torch nor transformers; the model
backends import them when they are constructed.
"""
from guard.backends import Scorer
from guard.config import GuardConfig, load_config
from guard.guard import Guard, GuardResult

__all__ = ["Guard", "GuardConfig", "GuardResult", "Scorer", "load_config"]

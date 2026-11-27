"""Guard configuration, loaded from a YAML file in `configs/`.

Validation is strict: unknown keys and missing safety settings raise at load
time. A misspelled threshold key must not fall back to a default.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from guard.prompt import SOURCES
from guard.windowing import resolve_stride


@dataclass(frozen=True)
class Thresholds:
    """Decision rule of one check point.

    score > block              -> "block"
    review < score <= block    -> "review" (only if `review` is set)
    otherwise                  -> "pass"

    Strictly greater, the same rule as `eval.metrics`: thresholds picked there
    (e.g. the 1% FPR threshold, where ties stay unflagged) mean the same here.
    """

    block: float
    review: float | None = None

    def decide(self, score: float) -> str:
        if score > self.block:
            return "block"
        if self.review is not None and score > self.review:
            return "review"
        return "pass"


@dataclass(frozen=True)
class GuardConfig:
    backend_type: str
    thresholds: dict[str, Thresholds]
    timeout_ms: float | None
    log_path: str | None
    backend_settings: dict = field(default_factory=dict)
    window_tokens: int | None = None
    window_stride: int | None = None
    log_include_content: bool = False

    @classmethod
    def from_dict(cls, raw: dict) -> "GuardConfig":
        _check_keys(
            raw,
            "config",
            required={"backend", "thresholds", "timeout_ms", "log"},
            optional={"window"},
        )

        backend = raw["backend"]
        _check_keys(backend, "backend", required={"type"}, optional={"settings"})
        settings = backend.get("settings") or {}
        if not isinstance(settings, dict):
            raise ValueError("backend.settings must be a mapping")

        thresholds_raw = raw["thresholds"]
        _check_keys(thresholds_raw, "thresholds", required=set(SOURCES), optional=set())
        thresholds = {}
        for source in SOURCES:
            entry = thresholds_raw[source]
            _check_keys(entry, f"thresholds.{source}", required={"block"}, optional={"review"})
            block = _probability(entry["block"], f"thresholds.{source}.block")
            review = entry.get("review")
            if review is not None:
                review = _probability(review, f"thresholds.{source}.review")
                if review > block:
                    raise ValueError(f"thresholds.{source}: review must not exceed block")
            thresholds[source] = Thresholds(block, review)

        timeout_ms = raw["timeout_ms"]
        if timeout_ms is not None:
            if not _is_number(timeout_ms) or timeout_ms <= 0:
                raise ValueError("timeout_ms must be a positive number or null")
            timeout_ms = float(timeout_ms)

        window = raw.get("window") or {}
        _check_keys(window, "window", required=set(), optional={"max_tokens", "stride"})
        window_tokens = window.get("max_tokens")
        window_stride = window.get("stride")
        if window_tokens is None:
            if window_stride is not None:
                raise ValueError("window.stride needs window.max_tokens")
        else:
            resolve_stride(window_tokens, window_stride)

        log = raw["log"]
        _check_keys(log, "log", required={"path"}, optional={"include_content"})
        log_path = log["path"]
        if log_path is not None and not isinstance(log_path, str):
            raise ValueError("log.path must be a string or null")
        include_content = log.get("include_content", False)
        if not isinstance(include_content, bool):
            raise ValueError("log.include_content must be true or false")

        return cls(
            backend_type=str(backend["type"]),
            backend_settings=dict(settings),
            thresholds=thresholds,
            timeout_ms=timeout_ms,
            window_tokens=window_tokens,
            window_stride=window_stride,
            log_path=log_path,
            log_include_content=include_content,
        )

    def to_dict(self) -> dict:
        """The config in the YAML layout, for run records."""
        return {
            "backend": {"type": self.backend_type, "settings": dict(self.backend_settings)},
            "thresholds": {
                source: {"block": t.block, "review": t.review}
                for source, t in self.thresholds.items()
            },
            "window": {"max_tokens": self.window_tokens, "stride": self.window_stride},
            "timeout_ms": self.timeout_ms,
            "log": {"path": self.log_path, "include_content": self.log_include_content},
        }


def load_config(path: str | Path) -> GuardConfig:
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return GuardConfig.from_dict(raw)


def _check_keys(section, name: str, required: set, optional: set) -> None:
    if not isinstance(section, dict):
        raise ValueError(f"{name} must be a mapping")
    missing = required - section.keys()
    unknown = section.keys() - required - optional
    if missing:
        raise ValueError(f"{name}: missing keys {sorted(missing)}")
    if unknown:
        raise ValueError(f"{name}: unknown keys {sorted(map(str, unknown))}")


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _probability(value, name: str) -> float:
    if not _is_number(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a number between 0 and 1, got {value!r}")
    return float(value)

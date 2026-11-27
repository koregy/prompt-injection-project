"""The guard: one check for user input and for tool output.

    guard = Guard.from_yaml("configs/guard.example.yaml")
    result = guard.check(user_request, "tool_output", tool_text)
    if not result.passed: ...   # "block" or "review"

Evaluation uses the same `check` (see `guard.batch`), so reported scores are the
scores of the deployed code path, windowing included.

Fail-closed: `check` does not raise on bad input, backend errors or timeouts.
Anything that prevents a valid score gives the decision "review", never "pass".
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from guard.backends import Scorer, build_scorer
from guard.config import GuardConfig, load_config
from guard.windowing import TokenSpans, text_windows

DECISIONS = ("pass", "block", "review")

_logger = logging.getLogger("guard")


@dataclass(frozen=True)
class GuardResult:
    decision: str  # "pass", "block" or "review"
    score: float | None  # max window score; None when no valid score was produced
    latency_ms: float  # whole check, log write excluded
    n_windows: int  # 0 when the model was not called (empty content, early failure)
    input_chars: int  # length of `content`
    input_tokens: int | None  # content tokens; None when windowing is off
    max_window: int | None = None  # index of the window with the highest score
    error: str | None = None  # why the decision is a fail-closed "review"

    @property
    def passed(self) -> bool:
        return self.decision == "pass"


class Guard:
    def __init__(
        self,
        config: GuardConfig,
        scorer: Scorer | None = None,
        *,
        token_spans: TokenSpans | None = None,
    ) -> None:
        """`scorer` defaults to the backend named in the config.

        `token_spans` defaults to the scorer's own tokenizer; it is only needed
        when the config sets a window.
        """
        self.config = config
        self.scorer = scorer if scorer is not None else build_scorer(
            config.backend_type, config.backend_settings
        )
        self._token_spans = token_spans or getattr(self.scorer, "token_spans", None)
        if config.window_tokens is not None and self._token_spans is None:
            raise ValueError("window.max_tokens is set but the scorer offers no token_spans")
        self._timeout_s = None if config.timeout_ms is None else config.timeout_ms / 1000.0
        self._scorer_lock = threading.Lock()  # one scorer call at a time
        self._log_lock = threading.Lock()
        if config.log_path is not None:
            Path(config.log_path).parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Guard":
        return cls(load_config(path))

    def check(
        self,
        user_request: str | None,
        source: str,
        content: str,
        *,
        sample_id: str | None = None,
    ) -> GuardResult:
        """Score `content` and decide. `source` is "user_input" or "tool_output".

        `sample_id` only tags the log line (batch evaluation joins on it).
        """
        start = time.perf_counter()
        progress = {"n_windows": 0, "n_tokens": None, "max_window": None}
        score: float | None = None
        failure: Exception | None = None
        try:
            if source not in self.config.thresholds:
                raise ValueError(f"unknown source {source!r}")
            if user_request is None:
                user_request = ""
            if not isinstance(user_request, str) or not isinstance(content, str):
                raise TypeError("user_request and content must be strings")
            if content.strip():
                score = self._run(lambda: self._score(user_request, source, content, progress))
            else:
                # Nothing but whitespace cannot carry an instruction: no model call.
                score = 0.0
                if self.config.window_tokens is not None:
                    progress["n_tokens"] = 0
            decision = self.config.thresholds[source].decide(score)
        except Exception as exc:  # fail closed
            score = None
            failure = exc
            decision = "review"
        latency_ms = (time.perf_counter() - start) * 1000.0

        result = GuardResult(
            decision=decision,
            score=score,
            latency_ms=latency_ms,
            n_windows=progress["n_windows"],
            input_chars=len(content) if isinstance(content, str) else 0,
            input_tokens=progress["n_tokens"],
            max_window=progress["max_window"] if failure is None else None,
            error=None if failure is None else f"{type(failure).__name__}: {failure}",
        )
        self._log(result, user_request, source, content, sample_id, failure)
        return result

    def _score(self, user_request: str, source: str, content: str, progress: dict) -> float:
        """Window the content, score every window, return the maximum."""
        if self.config.window_tokens is None:
            ranges = [(0, len(content))]
        else:
            spans = self._token_spans(content)
            progress["n_tokens"] = len(spans)
            ranges = text_windows(
                content, spans, self.config.window_tokens, self.config.window_stride
            )
        progress["n_windows"] = len(ranges)
        # The request is repeated in every window; only the content is split.
        records = [
            {
                "id": f"check#w{index}",
                "user_request": user_request,
                "source": source,
                "content": content[start:end],
                "meta": {"window": index, "n_windows": len(ranges)},
            }
            for index, (start, end) in enumerate(ranges)
        ]
        scores = self.scorer.score(records)
        if len(scores) != len(records):
            raise ValueError(f"scorer returned {len(scores)} scores for {len(records)} records")
        scores = [float(value) for value in scores]
        for value in scores:
            # NaN compares false with every threshold and would pass.
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"scorer returned an invalid score: {value!r}")
        best = max(range(len(scores)), key=scores.__getitem__)
        progress["max_window"] = best
        return scores[best]

    def _run(self, work):
        """Run `work` under the scorer lock, within the timeout if one is set.

        Python cannot stop a running model call, so the call runs in a daemon
        thread and the caller stops waiting at the deadline. An abandoned call
        keeps the lock until it returns; checks that arrive meanwhile wait for
        the lock within their own deadline and then also fail closed.
        """
        if self._timeout_s is None:
            with self._scorer_lock:
                return work()

        outcome: dict = {}
        abandoned = threading.Event()

        def target() -> None:
            if not self._scorer_lock.acquire(timeout=self._timeout_s):
                return
            try:
                if not abandoned.is_set():
                    outcome["value"] = work()
            except Exception as exc:
                outcome["error"] = exc
            finally:
                self._scorer_lock.release()

        worker = threading.Thread(target=target, name="guard-check", daemon=True)
        worker.start()
        worker.join(self._timeout_s)
        if worker.is_alive():
            abandoned.set()
        if "error" in outcome:
            raise outcome["error"]
        if "value" not in outcome:
            raise TimeoutError(f"check exceeded {self.config.timeout_ms:g} ms")
        return outcome["value"]

    def _log(self, result, user_request, source, content, sample_id, failure) -> None:
        if self.config.log_path is None:
            return
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "id": sample_id,
            "source": source if isinstance(source, str) else repr(source),
            "backend": self.config.backend_type,
            "input_chars": result.input_chars,
            "input_tokens": result.input_tokens,
            "request_chars": len(user_request) if isinstance(user_request, str) else 0,
            "n_windows": result.n_windows,
            "max_window": result.max_window,
            "score": result.score,
            "decision": result.decision,
            "latency_ms": round(result.latency_ms, 3),
            # Exception messages can quote the input, so only the type is logged.
            "error": None if failure is None else type(failure).__name__,
        }
        if self.config.log_include_content:
            entry["user_request"] = user_request if isinstance(user_request, str) else None
            entry["content"] = content if isinstance(content, str) else None
            entry["error_detail"] = result.error
        try:
            line = json.dumps(entry, ensure_ascii=True)
            with self._log_lock, open(self.config.log_path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except Exception:
            # A full disk must not turn into a crash of the agent loop. The
            # decision stands; the failure is reported through `logging`.
            _logger.exception("guard log write failed")

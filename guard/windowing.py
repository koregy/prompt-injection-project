"""Overlapping token windows for long content.

The guard scores every window and keeps the maximum. Two properties are
guaranteed (and tested) for a window of W tokens and a stride of S tokens:

1. every token is inside at least one window;
2. every run of at most W - S consecutive tokens is fully inside one window.

With the default stride S = W // 2 this means any span no longer than half a
window is never cut, which is the reason the plan fixes the A-window size at
twice the 99th percentile of the attack sentence length.

Tokenizers are injected as a function `text -> [(char_start, char_end), ...]`,
one span per token, in text order. Windows are returned as character ranges of
the original text, so no decode step can alter the content.
"""
from __future__ import annotations

import re
from typing import Callable, Sequence

Span = tuple[int, int]
TokenSpans = Callable[[str], Sequence[Span]]

_NON_SPACE = re.compile(r"\S+")


def whitespace_token_spans(text: str) -> list[Span]:
    """One token per run of non-whitespace characters. Used by tests and DummyScorer."""
    return [m.span() for m in _NON_SPACE.finditer(text)]


def resolve_stride(window: int, stride: int | None = None) -> int:
    """Validate the window size and return the stride (default: half the window)."""
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(f"window must be a positive integer, got {window!r}")
    if stride is None:
        return max(1, window // 2)
    if isinstance(stride, bool) or not isinstance(stride, int) or not 1 <= stride <= window:
        raise ValueError(f"stride must be an integer in [1, window], got {stride!r}")
    return stride


def window_ranges(n_tokens: int, window: int, stride: int | None = None) -> list[Span]:
    """Token index ranges [start, end) of the windows over `n_tokens` tokens.

    Windows start at 0, S, 2S, ... and the list ends with the first window that
    reaches the last token. That last window is cut at `n_tokens`; it still
    holds more than W - S tokens unless it is the only window.
    """
    stride = resolve_stride(window, stride)
    if n_tokens <= 0:
        return []
    ranges: list[Span] = []
    start = 0
    while True:
        end = min(start + window, n_tokens)
        ranges.append((start, end))
        if end == n_tokens:
            return ranges
        start += stride


def text_windows(
    text: str,
    token_spans: Sequence[Span],
    window: int,
    stride: int | None = None,
) -> list[Span]:
    """Character ranges [start, end) of the windows over `text`.

    Text that fits in one window is returned whole, untouched. Otherwise each
    window runs from the first character of its first token to the last
    character of its last token; the first window is extended to the start of
    the text and the last one to its end, so no character is dropped.
    """
    resolve_stride(window, stride)
    n_tokens = len(token_spans)
    if n_tokens <= window:
        return [(0, len(text))]
    out: list[Span] = []
    for first, end in window_ranges(n_tokens, window, stride):
        char_start = 0 if first == 0 else token_spans[first][0]
        char_end = len(text) if end == n_tokens else token_spans[end - 1][1]
        out.append((char_start, char_end))
    return out

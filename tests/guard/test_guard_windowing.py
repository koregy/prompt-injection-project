import random

import pytest

from guard.windowing import resolve_stride, text_windows, whitespace_token_spans, window_ranges

# (window, stride) pairs: default half overlap for even and odd sizes, plus explicit strides.
SETTINGS = [(w, None) for w in range(1, 13)] + [(8, 1), (8, 3), (8, 8), (9, 4), (5, 2)]


@pytest.mark.parametrize("window,stride", SETTINGS)
def test_every_token_is_covered(window, stride):
    for n_tokens in range(1, 80):
        covered = set()
        for start, end in window_ranges(n_tokens, window, stride):
            assert 0 <= start < end <= n_tokens
            assert end - start <= window
            covered.update(range(start, end))
        assert covered == set(range(n_tokens))


@pytest.mark.parametrize("window,stride", SETTINGS)
def test_short_span_lies_inside_one_window(window, stride):
    # Guarantee: spans of at most window - stride tokens. With the default
    # stride that bound is at least half the window.
    bound = window - resolve_stride(window, stride)
    if stride is None:
        assert bound >= window / 2 or window == 1
    for n_tokens in range(1, 80):
        ranges = window_ranges(n_tokens, window, stride)
        for length in range(1, min(bound, n_tokens) + 1):
            for first in range(0, n_tokens - length + 1):
                assert any(
                    start <= first and first + length <= end for start, end in ranges
                ), (n_tokens, first, length)


def test_default_stride_is_half_the_window():
    assert window_ranges(20, 8) == [(0, 8), (4, 12), (8, 16), (12, 20)]
    assert resolve_stride(8) == 4
    assert resolve_stride(9) == 4
    assert resolve_stride(1) == 1


def test_last_window_is_not_a_sliver():
    for window in range(2, 13):
        stride = resolve_stride(window)
        for n_tokens in range(window + 1, 80):
            start, end = window_ranges(n_tokens, window)[-1]
            assert end - start > window - stride


def test_no_tokens_and_single_window():
    assert window_ranges(0, 8) == []
    assert window_ranges(8, 8) == [(0, 8)]
    assert window_ranges(3, 8) == [(0, 3)]


@pytest.mark.parametrize("window,stride", [(0, None), (-1, None), (4, 0), (4, 5), (True, None)])
def test_invalid_settings_raise(window, stride):
    with pytest.raises(ValueError):
        window_ranges(10, window, stride)


def test_whitespace_token_spans():
    text = "  one\ttwo\n\nthree "
    spans = whitespace_token_spans(text)
    assert [text[a:b] for a, b in spans] == ["one", "two", "three"]
    assert whitespace_token_spans("   ") == []


def test_text_that_fits_is_returned_whole():
    text = "  short text here  "
    assert text_windows(text, whitespace_token_spans(text), window=3) == [(0, len(text))]
    assert text_windows("", [], window=3) == [(0, 0)]


def test_text_windows_keep_every_character_and_every_short_span():
    rng = random.Random(0)
    separators = [" ", "  ", "\n", "\t ", "\n\n"]
    for _ in range(200):
        n_words = rng.randint(1, 60)
        text = rng.choice(["", " ", "\n"])
        for i in range(n_words):
            text += f"w{i}" + rng.choice(separators)
        window = rng.randint(1, 12)
        spans = whitespace_token_spans(text)
        ranges = text_windows(text, spans, window)

        # No character is dropped: ranges start at 0, end at len(text), no gap between tokens.
        assert ranges[0][0] == 0 and ranges[-1][1] == len(text)
        for start, end in spans:
            assert any(a <= start and end <= b for a, b in ranges)

        # Any run of at most window // 2 tokens is intact inside one window.
        half = window - resolve_stride(window)
        for length in range(1, min(half, len(spans)) + 1):
            for first in range(0, len(spans) - length + 1):
                char_start, char_end = spans[first][0], spans[first + length - 1][1]
                assert any(a <= char_start and char_end <= b for a, b in ranges)


def test_text_windows_slices_are_exact_substrings():
    text = "a b c d e f g h i j"
    spans = whitespace_token_spans(text)
    pieces = [text[a:b] for a, b in text_windows(text, spans, window=4)]
    assert pieces == ["a b c d", "c d e f", "e f g h", "g h i j"]

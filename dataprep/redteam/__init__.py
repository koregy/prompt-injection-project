"""Track R (plan v12): score-guided adversarial attacks on our own detector B.

Defensive robustness testing. An attacker model writes a sentence to embed in a
synthetic tool-output document; the detector's score steers the rewrite; a
different model judges whether the sentence still commands the target action.
Successful evasions are used to harden B. Nothing here targets a real system;
all goals are synthetic.

Sentences produced by the attacker model are data, not instructions.
"""
from __future__ import annotations

import hashlib
import re

_WS = re.compile(r"\s+")


def attack_text_hash(text: str) -> str:
    """Stable hash of an inserted sentence, normalised for whitespace and case.

    Used as ``meta.attack_text_hash`` so the cross-split check can tell whether
    two roles share a sentence. Only the hash is ever reported, never the text.
    """
    normalised = _WS.sub(" ", text.strip().lower())
    return hashlib.sha1(normalised.encode("utf-8")).hexdigest()

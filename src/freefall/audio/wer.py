"""Word error rate for comparing speech-to-text on your own recordings
(scripts/stt_compare.py).

Text is compared after `words()`: lowercase with Turkish dotted and dotless i
kept apart ("I" -> "ı", "İ" -> "i" for Turkish text), punctuation dropped, so
"Slack'te" and "slack'te" match but "Slack" and "Slek" do not.
"""

from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"[\w']+", re.UNICODE)


def words(text: str, turkish: bool = True) -> list[str]:
    text = unicodedata.normalize("NFC", text)
    if turkish:
        text = text.replace("I", "ı").replace("İ", "i")
    text = text.lower().replace("’", "'")
    return [w.strip("'") for w in _WORD.findall(text) if w.strip("'")]


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Substitutions + deletions + insertions turning `ref` into `hyp`."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def wer(reference: str, hypothesis: str, turkish: bool = True) -> tuple[int, int]:
    """(errors, reference words). Sum both over a set before dividing, so long
    clips weigh more than short ones."""
    ref, hyp = words(reference, turkish), words(hypothesis, turkish)
    return edit_distance(ref, hyp), len(ref)

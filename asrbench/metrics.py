"""Error-rate metrics, written out in full rather than imported, so every number in a report
can be traced to a few lines of code.

WER = (S + D + I) / N, where S, D, I are the substitutions, deletions and insertions in the
minimum edit alignment between reference and hypothesis words, and N is the number of
reference words. CER is the same over characters (spaces removed). Both can exceed 1.0 when
a model hallucinates extra words.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .normalize import DEFAULT, NormalizeOptions, normalize, tokens


@dataclass(frozen=True)
class EditCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    ref_len: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        if self.ref_len == 0:
            return 0.0 if self.errors == 0 else float("inf")
        return self.errors / self.ref_len

    def __add__(self, other: "EditCounts") -> "EditCounts":
        return EditCounts(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.ref_len + other.ref_len,
        )


def align(ref: Sequence[str], hyp: Sequence[str]) -> EditCounts:
    """Levenshtein alignment with backtrace, O(len(ref) * len(hyp)) time and memory."""
    n, m = len(ref), len(hyp)
    # dist[i][j] = edits to turn ref[:i] into hyp[:j]
    dist = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dist[i][0] = i
    for j in range(1, m + 1):
        dist[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dist[i][j] = min(
                dist[i - 1][j - 1] + cost,  # match / substitution
                dist[i - 1][j] + 1,  # deletion (word missing from hyp)
                dist[i][j - 1] + 1,  # insertion (extra word in hyp)
            )

    # Walk back to count each kind of edit. Ties prefer the diagonal, which is the
    # convention most toolkits use, so S/D/I splits match theirs.
    s = d = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dist[i][j] == dist[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and dist[i][j] == dist[i - 1][j] + 1:
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return EditCounts(s, d, ins, n)


def word_errors(ref: str, hyp: str, opts: NormalizeOptions = DEFAULT) -> EditCounts:
    return align(tokens(ref, opts), tokens(hyp, opts))


def char_errors(ref: str, hyp: str, opts: NormalizeOptions = DEFAULT) -> EditCounts:
    return align(list(normalize(ref, opts).replace(" ", "")), list(normalize(hyp, opts).replace(" ", "")))


def wer(ref: str, hyp: str, opts: NormalizeOptions = DEFAULT) -> float:
    return word_errors(ref, hyp, opts).rate


def cer(ref: str, hyp: str, opts: NormalizeOptions = DEFAULT) -> float:
    return char_errors(ref, hyp, opts).rate


def corpus(counts: Sequence[EditCounts]) -> EditCounts:
    """Corpus-level totals. Sum the edits, then divide once: averaging per-utterance rates
    instead would let a two-word clip count as much as a forty-word one."""
    total = EditCounts()
    for c in counts:
        total = total + c
    return total


def real_time_factor(processing_seconds: float, audio_seconds: float) -> float:
    """Below 1.0 means faster than real time. 0.05 = one hour of audio in three minutes."""
    return processing_seconds / audio_seconds if audio_seconds > 0 else float("nan")


def cost_per_audio_hour(total_cost: float, audio_seconds: float) -> float:
    return total_cost * 3600 / audio_seconds if audio_seconds > 0 else float("nan")

"""Text normalisation for Hindi / Hinglish ASR scoring.

Word error rate is only meaningful if the reference and the hypothesis are compared on the
same footing. Two transcripts that a human would call identical often differ in ways that
have nothing to do with recognition quality:

* Unicode: the same Devanagari letter can be one code point or a base plus a nukta.
* Spelling variants: chandrabindu vs anusvara, with or without nukta (ज़ / ज).
* Punctuation: the danda (।), commas, quotes.
* Digits: Devanagari digits (२०२४) vs ASCII digits (2024).
* Case, for the Latin (English) words of code-mixed speech.

Each step is a separate, named option so a report can say exactly what was normalised.
What this module deliberately does NOT do is transliterate between scripts: if a model writes
"meeting" and the reference says "मीटिंग", that is counted as an error and surfaced separately
as a script mismatch (see `script_profile`), because it is a real behaviour difference.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

NUKTA = "़"
CHANDRABINDU = "ँ"
ANUSVARA = "ं"
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Everything that is punctuation in Unicode, plus the Devanagari danda / double danda.
_PUNCT = re.compile(r"[\u0964\u0965]|[^\w\s\u0900-\u097f]", re.UNICODE)
_SPACE = re.compile(r"\s+")
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
_LATIN = re.compile(r"[A-Za-z]")
_ARABIC = re.compile(r"[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufefc]")  # Urdu / Perso-Arabic


@dataclass(frozen=True)
class NormalizeOptions:
    lowercase: bool = True
    strip_punctuation: bool = True
    fold_nukta: bool = True  # ज़ -> ज, फ़ -> फ
    fold_chandrabindu: bool = True  # ँ -> ं
    ascii_digits: bool = True  # २०२४ -> 2024


DEFAULT = NormalizeOptions()


def normalize(text: str, opts: NormalizeOptions = DEFAULT) -> str:
    # NFD splits precomposed nukta letters (U+0958..U+095F) into base + nukta, so folding works
    # whichever way the text was typed; NFC afterwards gives a canonical form.
    t = unicodedata.normalize("NFD", text)
    if opts.fold_nukta:
        t = t.replace(NUKTA, "")
    t = unicodedata.normalize("NFC", t)
    if opts.fold_chandrabindu:
        t = t.replace(CHANDRABINDU, ANUSVARA)
    if opts.ascii_digits:
        t = t.translate(DEVANAGARI_DIGITS)
    if opts.lowercase:
        t = t.lower()
    if opts.strip_punctuation:
        t = _PUNCT.sub(" ", t)
    return _SPACE.sub(" ", t).strip()


def tokens(text: str, opts: NormalizeOptions = DEFAULT) -> list[str]:
    n = normalize(text, opts)
    return n.split(" ") if n else []


@dataclass(frozen=True)
class ScriptProfile:
    devanagari: int
    latin: int
    arabic: int
    other: int

    @property
    def total(self) -> int:
        return self.devanagari + self.latin + self.arabic + self.other

    def share(self, script: str) -> float:
        return getattr(self, script) / self.total if self.total else 0.0

    @property
    def latin_share(self) -> float:
        return self.share("latin")


def script_profile(text: str) -> ScriptProfile:
    """Count words by script: Devanagari, Latin (romanised Hindi or English), Perso-Arabic (Urdu).
    Whisper writes spoken Hindi in all three, so this is reported next to WER."""
    dev = lat = ara = other = 0
    for word in tokens(text):
        if _DEVANAGARI.search(word):
            dev += 1
        elif _ARABIC.search(word):
            ara += 1
        elif _LATIN.search(word):
            lat += 1
        else:
            other += 1
    return ScriptProfile(dev, lat, ara, other)

"""Run every provider over every utterance, score, and write the results.

Outputs, in the results folder:
  utterances.csv   one row per (provider, utterance): reference, hypothesis, errors, timing
  summary.json     one record per provider: corpus WER/CER, RTF, cost, failures
  summary.md       the same as a markdown table, ready to paste into a README
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

from .dataset import Utterance
from .metrics import EditCounts, char_errors, corpus, real_time_factor, word_errors
from .normalize import DEFAULT, NormalizeOptions, script_profile
from .providers import Provider, ProviderError


@dataclass
class UtteranceResult:
    provider: str
    id: str
    duration: float
    reference: str
    hypothesis: str
    word_errors: int
    ref_words: int
    char_errors: int
    ref_chars: int
    wer: float
    processing_seconds: float
    hyp_script: str  # devanagari | latin | arabic | mixed | none (majority over 80% of words)
    error: str = ""


@dataclass
class ProviderSummary:
    provider: str
    utterances: int
    failed: int
    audio_seconds: float
    wer: float
    cer: float
    substitutions: int
    deletions: int
    insertions: int
    rtf: float
    cost_per_hour: float | None
    currency: str
    ref_latin_share: float
    hyp_devanagari_share: float
    hyp_latin_share: float
    hyp_arabic_share: float


SCRIPTS = ("devanagari", "latin", "arabic")


def dominant_script(text: str) -> str:
    p = script_profile(text)
    if p.total == 0:
        return "none"
    best = max(SCRIPTS, key=p.share)
    return best if p.share(best) >= 0.8 else "mixed"


def run(
    providers: Sequence[Provider],
    utterances: Sequence[Utterance],
    opts: NormalizeOptions = DEFAULT,
    progress: Callable[[str], None] = lambda _: None,
) -> tuple[list[UtteranceResult], list[ProviderSummary]]:
    rows: list[UtteranceResult] = []
    summaries: list[ProviderSummary] = []
    for p in providers:
        words: list[EditCounts] = []
        chars: list[EditCounts] = []
        seconds = audio = 0.0
        failed = 0
        ref_latin = ref_total = hyp_total = 0
        hyp_by_script = dict.fromkeys(SCRIPTS, 0)
        for u in utterances:
            try:
                t = p.transcribe(u.audio)
            except (ProviderError, OSError) as e:
                # A failure counts as an empty transcript (every word deleted), so a provider
                # cannot look better by failing on its hardest clips.
                failed += 1
                t_text, t_secs, err = "", 0.0, str(e)
            else:
                t_text, t_secs, err = t.text, t.processing_seconds, ""
            w = word_errors(u.text, t_text, opts)
            c = char_errors(u.text, t_text, opts)
            words.append(w)
            chars.append(c)
            if not err:
                seconds += t_secs
                audio += u.duration
            rp, hp = script_profile(u.text), script_profile(t_text)
            ref_latin, ref_total = ref_latin + rp.latin, ref_total + rp.total
            hyp_total += hp.total
            for script in SCRIPTS:
                hyp_by_script[script] += getattr(hp, script)
            rows.append(UtteranceResult(
                p.name, u.id, u.duration, u.text, t_text, w.errors, w.ref_len, c.errors, c.ref_len,
                round(w.rate, 4), round(t_secs, 3), dominant_script(t_text), err,
            ))
            progress(f"{p.name} {u.id}: WER {w.rate:.2f}{' (FAILED: ' + err + ')' if err else ''}")

        W, C = corpus(words), corpus(chars)
        price = p.price_per_hour
        summaries.append(ProviderSummary(
            provider=p.name,
            utterances=len(utterances),
            failed=failed,
            audio_seconds=round(sum(u.duration for u in utterances), 2),
            wer=round(W.rate, 4),
            cer=round(C.rate, 4),
            substitutions=W.substitutions,
            deletions=W.deletions,
            insertions=W.insertions,
            rtf=round(real_time_factor(seconds, audio), 4) if audio else math.nan,
            # listed price per hour of audio, from the provider config (None = not filled in)
            cost_per_hour=price,
            currency=p.currency,
            ref_latin_share=round(ref_latin / ref_total, 3) if ref_total else 0.0,
            hyp_devanagari_share=round(hyp_by_script["devanagari"] / hyp_total, 3) if hyp_total else 0.0,
            hyp_latin_share=round(hyp_by_script["latin"] / hyp_total, 3) if hyp_total else 0.0,
            hyp_arabic_share=round(hyp_by_script["arabic"] / hyp_total, 3) if hyp_total else 0.0,
        ))
    return rows, summaries


def write_results(out_dir: str | Path, rows: list[UtteranceResult], summaries: list[ProviderSummary]) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "utterances.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()) if rows else ["provider"])
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))
    (out / "summary.json").write_text(
        json.dumps([asdict(s) for s in summaries], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "summary.md").write_text(markdown_table(summaries), encoding="utf-8")
    return out


def _fmt(x: float | None, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x * 100:.1f}%" if pct else f"{x:.3f}"


def _pct0(x: float) -> str:
    return f"{x * 100:.0f}%"


def markdown_table(summaries: Sequence[ProviderSummary]) -> str:
    lines = [
        "| Provider | WER | CER | S / D / I | RTF | Price per audio hour | Output script: Devanagari / Latin / Urdu | Failed |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in sorted(summaries, key=lambda s: s.wer):
        price = "n/a" if s.cost_per_hour is None else f"{s.cost_per_hour:g} {s.currency}"
        lines.append(
            f"| {s.provider} | {_fmt(s.wer, True)} | {_fmt(s.cer, True)} | "
            f"{s.substitutions} / {s.deletions} / {s.insertions} | {_fmt(s.rtf)} | {price} | "
            f"{_pct0(s.hyp_devanagari_share)} / {_pct0(s.hyp_latin_share)} / {_pct0(s.hyp_arabic_share)} | "
            f"{s.failed}/{s.utterances} |"
        )
    total = sum(s.audio_seconds for s in summaries[:1])
    lines.append("")
    lines.append(f"{summaries[0].utterances if summaries else 0} utterances, {total / 60:.1f} minutes of audio per provider. "
                 f"Output script = share of each provider's words written in that script; "
                 f"{_pct0(summaries[0].ref_latin_share) if summaries else '0%'} of reference words are in Latin script.")
    return "\n".join(lines) + "\n"


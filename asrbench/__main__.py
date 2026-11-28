"""Command line.

    python -m asrbench run   --manifest data/fleurs-hi/manifest.jsonl --providers providers.json --out results/fleurs-hi
    python -m asrbench score "मैं कल meeting में था" "मैं कल मीटिंग में था"
    python -m asrbench rescore --manifest data/fleurs-hi/manifest.jsonl --results results/a results/b --out results/merged
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .chart import wer_chart
from .dataset import ManifestError, Utterance, load_manifest
from .metrics import char_errors, word_errors
from .normalize import NormalizeOptions, normalize
from .providers import ProviderError, Replay, load_providers
from .runner import run, write_results


def _opts(args: argparse.Namespace) -> NormalizeOptions:
    return NormalizeOptions(
        lowercase=not args.keep_case,
        strip_punctuation=not args.keep_punctuation,
        fold_nukta=not args.keep_nukta,
        fold_chandrabindu=not args.keep_chandrabindu,
        ascii_digits=not args.keep_digits,
    )


def _utf8_console() -> None:
    # Windows consoles default to a legacy code page that cannot print Devanagari.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def replay_providers(result_dirs: list[str], utterances: list[Utterance]) -> list[Replay]:
    """Rebuild one Replay provider per provider found in the given results folders."""
    audio_by_id = {u.id: u.audio.name for u in utterances}
    saved: dict[str, dict[str, tuple[str, float, str]]] = {}
    prices: dict[str, tuple[float | None, str]] = {}
    for d in map(Path, result_dirs):
        for s in json.loads((d / "summary.json").read_text(encoding="utf-8")):
            prices[s["provider"]] = (s.get("cost_per_hour"), s.get("currency", "USD"))
        with (d / "utterances.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["id"] not in audio_by_id:
                    raise ProviderError(f"{d}: utterance {row['id']} is not in the manifest")
                saved.setdefault(row["provider"], {})[audio_by_id[row["id"]]] = (
                    row["hypothesis"], float(row["processing_seconds"]), row.get("error", ""))
    if not saved:
        raise ProviderError("no saved transcripts found")
    return [Replay(name, t, *prices.get(name, (None, "USD"))) for name, t in saved.items()]


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    ap = argparse.ArgumentParser(prog="asrbench", description="Benchmark speech-to-text on Hindi / Hinglish audio.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="transcribe a manifest with each provider and score it")
    r.add_argument("--manifest", required=True)
    r.add_argument("--providers", required=True, help="JSON provider config, see providers.example.json")
    r.add_argument("--only", nargs="*", help="provider names to run (default: all in the config)")
    r.add_argument("--limit", type=int, help="first N utterances only, for a cheap trial run")
    r.add_argument("--out", required=True)

    s = sub.add_parser("score", help="score one reference against one hypothesis")
    s.add_argument("reference")
    s.add_argument("hypothesis")

    rs = sub.add_parser("rescore", help="rescore saved transcripts from earlier runs (no API calls), merging folders")
    rs.add_argument("--manifest", required=True)
    rs.add_argument("--results", nargs="+", required=True, help="one or more results folders from `run`")
    rs.add_argument("--out", required=True)

    for p in (r, s, rs):
        p.add_argument("--keep-case", action="store_true")
        p.add_argument("--keep-punctuation", action="store_true")
        p.add_argument("--keep-nukta", action="store_true")
        p.add_argument("--keep-chandrabindu", action="store_true")
        p.add_argument("--keep-digits", action="store_true")

    args = ap.parse_args(argv)
    opts = _opts(args)

    if args.cmd == "score":
        w, c = word_errors(args.reference, args.hypothesis, opts), char_errors(args.reference, args.hypothesis, opts)
        print(f"reference:  {normalize(args.reference, opts)}")
        print(f"hypothesis: {normalize(args.hypothesis, opts)}")
        print(f"WER {w.rate:.3f}  (S={w.substitutions} D={w.deletions} I={w.insertions} N={w.ref_len})")
        print(f"CER {c.rate:.3f}")
        return 0

    try:
        if args.cmd == "rescore":
            utterances = load_manifest(args.manifest)
            providers = replay_providers(args.results, utterances)
        else:
            utterances = load_manifest(args.manifest, args.limit)
            providers = load_providers(args.providers, args.only)
    except (ManifestError, ProviderError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(f"{len(utterances)} utterances x {len(providers)} providers")
    rows, summaries = run(providers, utterances, opts, progress=print if args.cmd == "run" else lambda _: None)
    out = write_results(args.out, rows, summaries)
    (Path(out) / "wer.svg").write_text(wer_chart(summaries), encoding="utf-8")
    print()
    print((Path(out) / "summary.md").read_text(encoding="utf-8"))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

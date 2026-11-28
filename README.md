# hinglish-asr-bench

A small, honest benchmark for **speech-to-text on Hindi and Hinglish** (Hindi speech with English words mixed in,
the way most Indian classrooms and offices actually talk). Point it at a set of clips with reference transcripts and
a list of providers, and it reports, per provider:

- **WER and CER** at corpus level, with the substitution / deletion / insertion split;
- **speed** as real-time factor (RTF), measured end to end from your machine;
- **price per audio hour**, from prices you record with a date;
- **script behaviour**: how many words came back in Latin script versus the reference. A model that writes
  "main kal meeting mein tha" for "मैं कल meeting में था" is making a real, measurable choice.

Providers included: any OpenAI-compatible `/audio/transcriptions` endpoint (OpenAI, Groq's Whisper large-v3 and
turbo), **Sarvam** Saaras (including its `codemix` mode), **Cloudflare Workers AI** Whisper, and **local Whisper**
via faster-whisper. Adding one is a small class with a `transcribe(path)` method.

```bash
python -m asrbench score "मैं कल meeting में था।" "main kal meeting mein tha"
# reference:  मैं कल meeting में था
# hypothesis: main kal meeting mein tha
# WER 0.800  (S=4 D=0 I=0 N=5)
# CER 0.824
```

## Why normalisation matters

Two transcripts a human would call identical can differ in ways that are not recognition errors: `ज़` typed as one
code point or as `ज` plus a nukta, `हाँ` vs `हां`, a danda `।`, `२०२४` vs `2024`, `Meeting` vs `meeting`. Without
normalisation these inflate WER and reward whichever model happens to match the annotator's typing habits. Every
normalisation step is a named option (`--keep-nukta` and so on), so a published number says what it means.

What it deliberately does **not** do is transliterate between scripts. See [DESIGN.md](DESIGN.md).

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate   # or source .venv/bin/activate
pip install -e ".[dev]"                           # the core has no dependencies
pytest                                            # 40 tests, no network, no keys

cp providers.example.json providers.json          # choose providers, fill in prices with today's date
export GROQ_API_KEY=...                           # keys come only from environment variables

# a dataset: your own clips + transcripts.tsv ...
python scripts/make_manifest.py data/my-hinglish-set
# ... or public Hindi read speech (Google FLEURS, CC BY 4.0)
python scripts/prepare_fleurs.py --limit 40 --out data/fleurs-hi   # streams ~30 MB, not the 250 MB archive

python -m asrbench run --manifest data/fleurs-hi/manifest.jsonl --providers providers.json \
                       --limit 20 --out results/fleurs-hi-trial
```

Start with `--limit 20`: a trial run costs cents and shows whether the setup works before you spend on a full set.
Changed your mind about normalisation, or fixed a scoring bug? `python -m asrbench rescore --manifest ... --results
results/<run> --out results/<new>` recomputes everything from the saved transcripts, with no API calls.

## Results: local Whisper on FLEURS Hindi (28 Nov 2026)

40 clips (8 minutes) of the FLEURS Hindi test set, four Whisper sizes run locally with faster-whisper on a laptop CPU
(int8, no GPU). Setup and how to reproduce: [results/2026-11-28_fleurs-hi-test-40_cpu/RUN.md](results/2026-11-28_fleurs-hi-test-40_cpu/RUN.md).
Every transcript is in `utterances.csv` next to it.

| Provider | WER | CER | S / D / I | RTF | Price per audio hour | Output script: Devanagari / Latin / Urdu | Failed |
|---|---|---|---|---|---|---|---|
| whisper-large-v3-turbo (cpu int8) | 29.5% | 11.6% | 266 / 11 / 33 | 1.394 | n/a | 99% / 0% / 0% | 0/40 |
| whisper-small (cpu int8) | 53.8% | 25.6% | 459 / 67 / 40 | 0.962 | n/a | 99% / 1% / 0% | 0/40 |
| whisper-base (cpu int8) | 107.0% | 106.2% | 981 / 70 / 75 | 0.212 | n/a | 0% / 50% / 49% | 0/40 |
| whisper-tiny (cpu int8) | 109.3% | 115.0% | 981 / 70 / 99 | 0.326 | n/a | 0% / 98% / 0% | 0/40 |

![WER per model](results/2026-11-28_fleurs-hi-test-40_cpu/wer.svg)

What the numbers say:

- **Size matters a lot for Hindi.** large-v3-turbo makes about half the word errors of small (29.5% vs 53.8% WER).
- **The two smallest models mostly fail on script, not on hearing.** Asked for Hindi, tiny writes romanised Hindi
  ("Kochi Arangu mein arster kendra...", 98% Latin script) and base writes Urdu script for half the clips. A WER
  above 100% here measures the wrong alphabet, which is exactly why the script column exists.
- **CER is far lower than WER (11.6% vs 29.5% for turbo).** Many "word errors" are one wrong matra
  (अणुओं → अणों) or a split compound (उनमें → उन में). WER punishes both as whole-word errors; CER, scored
  without spaces, shows the transcript was close.
- **On a CPU only the small models run faster than real time.** turbo's RTF of 1.39 means 1.4 minutes per minute of
  audio, so production use needs a GPU or a hosted API.

These are 40 clean, read sentences: they say nothing yet about classroom Hinglish, and nothing about the hosted APIs
(Groq, Sarvam, Cloudflare), whose adapters are ready but need your own keys.

## What is tested

40 tests cover normalisation (nukta in both encodings, chandrabindu, danda, digits, case), script profiling (Devanagari, Latin and Urdu script), the
edit-distance alignment and its S/D/I counts, corpus-level aggregation, RTF, manifest validation, the exact HTTP
requests each provider sends (via a fake opener, no network), config loading from environment variables,
end-to-end runs with scripted providers (including failures, which count as full deletions), the output files and
chart, the CLI, `rescore`, the streaming FLEURS fetcher (against a fake archive) and the WAV decoder. The local
Whisper adapter was exercised by the real run above. **Not tested:** live calls to the hosted APIs.

## How this was built

Built with an AI coding agent (Claude Code), working from a written spec. The tests are the contract, and DESIGN.md explains each decision and the alternatives that were rejected. The question comes
from choosing a speech-to-text provider for an EdTech product I work on. This repository contains none of that
product's code or audio.

MIT licensed.

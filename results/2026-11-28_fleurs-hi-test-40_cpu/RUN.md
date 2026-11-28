# Run: FLEURS Hindi, 40 clips, local Whisper on CPU (28 Nov 2026)

| | |
|---|---|
| Dataset | Google FLEURS `hi_in`, test split, the first 40 clips in archive order (8.0 minutes). CC BY 4.0. Fetched with `scripts/prepare_fleurs.py --limit 40`. |
| Models | faster-whisper `tiny`, `base`, `small`, `large-v3-turbo`; `language="hi"`, beam size 5, VAD filter on, int8 on CPU |
| Hardware | Intel Core Ultra 5 125H (18 logical cores), 16 GB RAM, Windows 11, no GPU |
| Software | Python 3.14.3, faster-whisper 1.2.1, CTranslate2 4.9.1, numpy 2.5.5 |
| Normalisation | defaults: lowercase, strip punctuation and danda, fold nukta and chandrabindu, ASCII digits |
| RTF | decoding time only, model already loaded, on the CPU above. It says nothing about a GPU or a hosted API. |
| Price | none: local runs. Compare on RTF and your own hardware cost. |

Reproduce:

```bash
python scripts/prepare_fleurs.py --limit 40 --out data/fleurs-hi
python -m asrbench run --manifest data/fleurs-hi/manifest.jsonl --providers providers.json --out results/my-run
```

with `providers.json` listing the four models as `faster_whisper` providers (`device: cpu`, `compute_type: int8`).
The tiny, base and small runs and the turbo run were made separately and merged with `asrbench rescore`, which
recomputes every number from the saved transcripts; it does not transcribe again.

The reference transcripts in `utterances.csv` come from FLEURS (Conneau et al., 2022, Google), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via https://huggingface.co/datasets/google/fleurs.
No audio is committed.

40 clips is a small sample: treat differences of a few points as noise. The large gaps here (30% vs 54% vs 100%+)
are not.

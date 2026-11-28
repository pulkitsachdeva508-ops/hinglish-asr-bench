| Provider | WER | CER | S / D / I | RTF | Price per audio hour | Output script: Devanagari / Latin / Urdu | Failed |
|---|---|---|---|---|---|---|---|
| whisper-large-v3-turbo (cpu int8) | 29.5% | 11.6% | 266 / 11 / 33 | 1.394 | n/a | 99% / 0% / 0% | 0/40 |
| whisper-small (cpu int8) | 53.8% | 25.6% | 459 / 67 / 40 | 0.962 | n/a | 99% / 1% / 0% | 0/40 |
| whisper-base (cpu int8) | 107.0% | 106.2% | 981 / 70 / 75 | 0.212 | n/a | 0% / 50% / 49% | 0/40 |
| whisper-tiny (cpu int8) | 109.3% | 115.0% | 981 / 70 / 99 | 0.326 | n/a | 0% / 98% / 0% | 0/40 |

40 utterances, 8.0 minutes of audio per provider. Output script = share of each provider's words written in that script; 0% of reference words are in Latin script.

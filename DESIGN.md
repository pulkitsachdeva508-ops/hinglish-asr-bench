# Design notes

## 1. The question

"Which speech-to-text should we use for Hindi and Hinglish?" has three answers that pull against each other:
accuracy, speed and cost. Vendor benchmarks pick the axis they win on and the dataset that suits them. This tool
puts all three in one table, on your audio, with every normalisation choice stated.

## 2. Decisions

**WER and CER written by hand, not imported (jiwer, torchmetrics).**
The metric is about 40 lines: a Levenshtein table and a backtrace. Owning it means every number can be explained,
the S/D/I split is visible, and normalisation is under our control rather than hidden inside a library default.
CER is reported too because Hindi words are long and inflected: one wrong matra makes a whole word wrong under WER,
while CER shows the transcript was nearly right.

**Corpus-level rates, not an average of per-clip rates.**
Sum the edits over all clips, divide once by the total reference words. Averaging per-clip rates lets a two-word
clip weigh as much as a forty-word one. A test pins this.

**Ties in the alignment.** "the cat sat on mat" to "the bat sat mat today" is three edits either way: S+D+I, or
three substitutions. Both are minimal. The total WER is the same; only the split differs, and we prefer
substitutions on ties, like most toolkits. Comparing S/D/I splits across tools therefore needs care. A test
documents this.

**Normalisation as explicit, named steps.**
NFD then NFC (so nukta letters compare equal whichever way they were typed), fold nukta, fold chandrabindu to
anusvara, Devanagari digits to ASCII, lowercase, strip punctuation including the danda. Each step can be switched
off from the command line, because "is ज़ vs ज an error?" is a product question, not a technical one.

**No transliteration between scripts. Script behaviour is measured instead, in three scripts.**
The first real run showed why it has to be three, not two: asked for Hindi, Whisper tiny answered in romanised
Hindi and Whisper base answered in Urdu (Perso-Arabic) script for half the clips. Each hypothesis word is counted as
Devanagari, Latin or Perso-Arabic, and each clip gets a dominant script in `utterances.csv`.
If the reference says "मीटिंग" and the model says "meeting", we count an error and also report the share of Latin
words in hypotheses versus references. Transliterating both sides to one script would hide a real behaviour
difference: for a product that shows the transcript to Hindi readers, a model that answers in romanised Hindi is
worse, whatever its "transliterated WER" says. A tool that only measures can still add transliteration later as
one more named option.

**Rescoring is separate from transcribing.** `asrbench rescore` rebuilds every number from the transcripts saved in
`utterances.csv`, and can merge folders from separate runs. Changing normalisation, or fixing a scoring bug, never
costs another round of API calls, and every published number can be recomputed by anyone from the committed CSV.

**Failures count as empty transcripts.**
A provider that errors on its hardest clips would otherwise look more accurate by skipping them. Failed clips count
as all deletions, are listed with their error, and are left out of the timing.

**Latency measured end to end from the client.**
RTF = wall-clock time per request / audio duration, including upload and queueing. That is what an application
waits for. It is not the provider's GPU time, and it depends on your network, so the README says so. For local
Whisper, model loading is excluded and decoding is included.

**Prices are inputs, not constants.** Prices change, so the example config ships with `null` and whoever runs the
benchmark fills in today's price with the date. No stale number can sneak into a report.

**Standard library only in the core.** HTTP via `urllib`, multipart built by hand (about 15 lines), SVG chart
written as text, WAV durations read from the RIFF header (FLEURS ships 32-bit float WAVs, which the `wave` module
rejects). The FLEURS fetcher streams the 250 MB test archive through `tarfile` in stream mode and stops after N
clips, so a 40-clip set costs about 30 MB. Anyone can `pip install` it and run the tests in seconds, with no network.
The only optional extra is faster-whisper, for local models.

**Every provider is testable without the network.** Each adapter has a `build_request()` and takes an injectable
`opener`. The tests assert the exact URL, headers and form fields each provider receives, which catches the most
common integration bug (a wrong field name) without spending money.

**Secrets only from environment variables.** The config names variables (`"api_key_env": "GROQ_API_KEY"`) and a test
fails if the example config ever contains something that is not an uppercase variable name.

## 3. Known limits and next steps

- **Word segmentation inflates Hindi WER.** References write उनमें, models often write उन में: one reference word
  becomes a substitution plus an insertion. CER (scored without spaces) is immune, which is part of why turbo's CER
  is 11.6% against a 29.5% WER. A normalisation option that joins common postpositions would be a fair next step,
  as long as it is named and optional like the others.

- Sarvam's synchronous endpoint takes clips up to about 30 seconds, and other APIs have size limits too. Long
  recordings need chunking (ideally at silences, using voice activity detection) or the provider's batch API.
- No confidence intervals yet. With fewer than a few hundred clips, differences of one or two WER points are
  noise. Next step: bootstrap resampling over clips to put an interval on each WER.
- No per-speaker or per-noise-level breakdown. Classroom audio varies enormously between a lapel mic and a phone
  on the desk.
- Diarisation, punctuation and timestamp quality are not scored.

## 4. Interview questions, with answers

1. **How do you compute WER, and why can it be more than 100%?**
   Align reference and hypothesis words with minimum edit distance, count substitutions, deletions and insertions,
   divide by the number of reference words. Insertions are unbounded, so a model that hallucinates extra words can
   exceed 100%.

2. **Why normalise before scoring? Isn't that cheating?**
   Without it you measure typing conventions, not recognition: nukta encodings, danda, digit scripts, case. It is
   only cheating if it is hidden. Here every step is named and can be switched off, and script differences are
   deliberately not normalised away.

3. **Why corpus-level WER instead of the mean of per-utterance WER?**
   The mean overweights short clips. One error in a two-word clip is 50% WER and would count as much as a
   forty-word clip. Corpus-level divides total errors by total words.

4. **Provider A has 1% lower WER but costs three times as much. Which do you pick?**
   First check whether the 1% is real: on a small test set it may be noise, so you would want a bootstrap
   interval. Then look at what the errors are (S/D/I, script, which words), whether they matter for the product
   (a summariser downstream may tolerate them), and the volume: at thousands of hours a month, cost dominates.

5. **How would you benchmark long classroom recordings?**
   Cut them at silences (voice activity detection) into pieces under each provider's limit, transcribe the pieces,
   stitch them back together, and score the whole recording against a full reference. Fixed-length cuts mid-word
   would create errors that belong to the cutting, not to the model.

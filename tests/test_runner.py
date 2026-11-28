import csv
import json
from pathlib import Path

import pytest

from asrbench.__main__ import main
from asrbench.chart import wer_chart
from asrbench.dataset import ManifestError, load_manifest
from asrbench.providers import Scripted
from asrbench.runner import run, write_results


def test_manifest_loads_and_reads_wav_duration(tiny_set):
    utts = load_manifest(tiny_set / "manifest.jsonl")
    assert [u.id for u in utts] == ["u1", "u2", "u3"]
    assert [u.duration for u in utts] == pytest.approx([2.0, 3.0, 1.0])
    assert len(load_manifest(tiny_set / "manifest.jsonl", limit=2)) == 2


@pytest.mark.parametrize("line, message", [
    ("not json", "not valid JSON"),
    ('{"id": "a", "audio": "missing.wav", "text": "x"}', "audio file not found"),
    ('{"id": "a", "audio": "u1.wav"}', "missing or empty 'text'"),
])
def test_manifest_errors_are_specific(tiny_set, line, message):
    bad = tiny_set / "bad.jsonl"
    bad.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ManifestError, match=message):
        load_manifest(bad)


def test_duplicate_ids_are_rejected(tiny_set):
    bad = tiny_set / "dup.jsonl"
    row = json.dumps({"id": "a", "audio": "u1.wav", "text": "x"})
    bad.write_text(row + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="duplicate id"):
        load_manifest(bad)


def scripted_providers():
    perfect = Scripted("perfect", {
        "u1.wav": "मैं कल meeting में था",
        "u2.wav": "प्रोसेस और थ्रेड में क्या फर्क है",  # nukta and punctuation differ, still 0%
        "u3.wav": "deadlock के चार conditions हैं",
    }, seconds=0.3, price_per_hour=30, currency="INR")
    romanised = Scripted("romanised", {
        "u1.wav": "main kal meeting mein tha",
        "u2.wav": "process aur thread mein kya farak hai",
        "u3.wav": "deadlock ke chaar conditions hain",
    }, seconds=0.6)
    flaky = Scripted("flaky", {"u1.wav": "मैं कल meeting में था"}, seconds=0.2)  # fails on u2, u3
    return [perfect, romanised, flaky]


def test_run_scores_each_provider_at_corpus_level(tiny_set):
    rows, summaries = run(scripted_providers(), load_manifest(tiny_set / "manifest.jsonl"))
    by = {s.provider: s for s in summaries}

    assert by["perfect"].wer == 0.0
    assert by["perfect"].rtf == pytest.approx(0.9 / 6.0)  # 3 x 0.3 s for 6 s of audio
    assert by["perfect"].cost_per_hour == 30 and by["perfect"].currency == "INR"

    # romanised output: of 17 reference words only the 3 English ones (meeting, deadlock,
    # conditions) match; the 14 Hindi words written in Latin script are all substitutions
    assert by["romanised"].wer == pytest.approx(14 / 17, abs=1e-4)
    assert by["romanised"].substitutions == 14
    assert by["romanised"].hyp_latin_share == 1.0
    assert by["romanised"].hyp_devanagari_share == 0.0
    assert {r.hyp_script for r in rows if r.provider == "romanised"} == {"latin"}
    assert {r.hyp_script for r in rows if r.provider == "perfect"} == {"devanagari", "mixed"}
    assert by["romanised"].ref_latin_share == pytest.approx(3 / 17, abs=1e-3)

    # failures count as full deletions, and are excluded from timing
    assert by["flaky"].failed == 2
    assert by["flaky"].deletions == 7 + 5  # every word of u2 and u3
    assert by["flaky"].rtf == pytest.approx(0.2 / 2.0)
    assert len(rows) == 9
    assert [r.error != "" for r in rows if r.provider == "flaky"] == [False, True, True]


def test_results_files_and_chart(tiny_set, tmp_path):
    rows, summaries = run(scripted_providers(), load_manifest(tiny_set / "manifest.jsonl"))
    out = write_results(tmp_path / "results", rows, summaries)
    with (out / "utterances.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 9
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))[0]["provider"] == "perfect"
    table = (out / "summary.md").read_text(encoding="utf-8")
    assert table.splitlines()[2].startswith("| perfect | 0.0% |")  # sorted best first
    assert "30 INR" in table and "| n/a |" in table
    assert "| 0% / 100% / 0% |" in table  # romanised: all Latin-script output
    svg = wer_chart(summaries)
    assert svg.startswith("<svg") and "romanised" in svg


def test_cli_score(capsys):
    assert main(["score", "मैं कल meeting में था", "मैं कल मीटिंग में था"]) == 0
    out = capsys.readouterr().out
    assert "WER 0.200" in out and "S=1 D=0 I=0 N=5" in out


def test_cli_reports_config_errors(tiny_set, capsys):
    assert main(["run", "--manifest", str(tiny_set / "manifest.jsonl"), "--providers", "nope.json", "--out", "x"]) == 2
    assert "error:" in capsys.readouterr().err


def test_make_manifest_script(tmp_path):
    import importlib.util
    from conftest import write_silence

    spec = importlib.util.spec_from_file_location("mm", Path(__file__).resolve().parent.parent / "scripts" / "make_manifest.py")
    mm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mm)
    write_silence(tmp_path / "a.wav", 1.5)
    (tmp_path / "transcripts.tsv").write_text("a.wav\tये एक test है\n", encoding="utf-8")
    out = mm.build(tmp_path)
    [row] = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert row == {"id": "a", "audio": "a.wav", "text": "ये एक test है", "duration": 1.5}
    assert load_manifest(out)[0].duration == 1.5


def test_wav_duration_reads_float_wavs(tmp_path):
    """FLEURS ships 32-bit float WAVs (format 3), which the stdlib wave module rejects."""
    import struct
    from asrbench.dataset import wav_duration

    rate, seconds = 16000, 1.5
    data = struct.pack("<f", 0.0) * int(rate * seconds)
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
    riff = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"LIST" + struct.pack("<I", 4) + b"INFO"         + b"data" + struct.pack("<I", len(data)) + data
    p = tmp_path / "f.wav"
    p.write_bytes(b"RIFF" + struct.pack("<I", len(riff)) + riff)
    assert wav_duration(p) == 1.5


def test_read_wav_16k_decodes_and_resamples(tmp_path):
    np = pytest.importorskip("numpy")  # numpy arrives with faster-whisper; the core does not need it
    import struct
    import wave

    from asrbench.providers.local import read_wav_16k

    # 8 kHz stereo PCM-16: left channel full-scale positive, right channel silent
    p = tmp_path / "s.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(struct.pack("<hh", 16384, 0) * 8000)
    x = read_wav_16k(p)
    assert x.dtype == np.float32 and len(x) == 16000  # 1 s at 16 kHz
    assert abs(float(x.mean()) - 0.25) < 1e-3  # (0.5 + 0) / 2 channels


def test_rescore_replays_saved_transcripts_without_calling_providers(tiny_set, tmp_path, capsys):
    rows, summaries = run(scripted_providers()[:2], load_manifest(tiny_set / "manifest.jsonl"))
    write_results(tmp_path / "a", rows[:3], summaries[:1])  # "perfect"
    write_results(tmp_path / "b", rows[3:], summaries[1:])  # "romanised"
    code = main(["rescore", "--manifest", str(tiny_set / "manifest.jsonl"),
                 "--results", str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(tmp_path / "merged")])
    assert code == 0
    merged = {s["provider"]: s for s in json.loads((tmp_path / "merged" / "summary.json").read_text(encoding="utf-8"))}
    original = {s.provider: s for s in summaries}
    for name in ("perfect", "romanised"):
        assert merged[name]["wer"] == original[name].wer
        assert merged[name]["rtf"] == pytest.approx(original[name].rtf)
    assert merged["perfect"]["cost_per_hour"] == 30 and merged["perfect"]["currency"] == "INR"

    # stricter normalisation changes the score, with no transcription at all
    main(["rescore", "--manifest", str(tiny_set / "manifest.jsonl"), "--results", str(tmp_path / "a"),
          "--out", str(tmp_path / "strict"), "--keep-nukta", "--keep-punctuation"])
    strict = json.loads((tmp_path / "strict" / "summary.json").read_text(encoding="utf-8"))[0]
    assert strict["wer"] > 0  # "फ़र्क़ है?" vs "फर्क है" now counts

"""Build a manifest from a folder of audio files and a transcripts file.

    python scripts/make_manifest.py data/my-set           # expects data/my-set/transcripts.tsv

transcripts.tsv: one line per clip, "<file name><TAB><reference text>". Use this for your own
recordings, for example a Hinglish lecture cut into 20 to 30 second clips that you transcribed by hand.
Only record people who agreed to it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from asrbench.dataset import wav_duration  # noqa: E402


def build(folder: Path) -> Path:
    tsv = folder / "transcripts.tsv"
    lines = [l for l in tsv.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = folder / "manifest.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for n, line in enumerate(lines, 1):
            name, sep, text = line.partition("\t")
            if not sep or not text.strip():
                raise SystemExit(f"{tsv}:{n}: expected '<file>\\t<text>'")
            audio = folder / name
            if not audio.exists():
                raise SystemExit(f"{tsv}:{n}: {audio} does not exist")
            row = {"id": audio.stem, "audio": name, "text": text.strip()}
            if audio.suffix.lower() == ".wav":
                row["duration"] = round(wav_duration(audio), 3)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(build(Path(sys.argv[1])))

"""Fetch the first N clips of Google FLEURS Hindi (CC BY 4.0) and write a manifest.

    python scripts/prepare_fleurs.py --split test --limit 40 --out data/fleurs-hi

Standard library only. The Hindi test audio is one 250 MB .tar.gz, so this streams it and stops as soon as it
has N clips: a 40-clip set downloads roughly the first few MB, not the whole archive.

FLEURS is read speech of Wikipedia sentences: clean, mostly pure Hindi. It measures general Hindi accuracy,
not classroom Hinglish. For that, record and transcribe your own clips and use make_manifest.py.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from asrbench.dataset import wav_duration  # noqa: E402

BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/hi_in"


def _open(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "hinglish-asr-bench"})
    return urllib.request.urlopen(req, timeout=120)


def read_transcripts(base: str, split: str) -> dict[str, str]:
    """file name -> raw transcription, from the split's TSV (id, file, raw text, normalised text, ...)."""
    with _open(f"{base}/{split}.tsv") as res:
        text = res.read().decode("utf-8")
    out: dict[str, str] = {}
    for row in csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE):
        if len(row) >= 3 and row[1].endswith(".wav"):
            out[row[1]] = row[2].strip()
    return out


def fetch(base: str, split: str, limit: int, out: Path) -> int:
    transcripts = read_transcripts(base, split)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    written = 0
    with _open(f"{base}/audio/{split}.tar.gz") as res, \
            tarfile.open(fileobj=res, mode="r|gz") as tar, \
            (out / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for member in tar:  # streaming: members arrive in archive order, nothing is seeked
            name = Path(member.name).name
            if not member.isfile() or name not in transcripts:
                continue
            data = tar.extractfile(member).read()  # type: ignore[union-attr]
            target = out / "audio" / name
            target.write_bytes(data)
            duration = wav_duration(target)
            manifest.write(json.dumps({
                "id": f"fleurs-hi-{Path(name).stem}",
                "audio": f"audio/{name}",
                "text": transcripts[name],
                "duration": round(duration, 3),
            }, ensure_ascii=False) + "\n")
            written += 1
            if written >= limit:
                break  # closing the response here stops the download
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--out", default="data/fleurs-hi")
    ap.add_argument("--base-url", default=BASE, help=argparse.SUPPRESS)  # tests point this at local files
    args = ap.parse_args(argv)
    n = fetch(args.base_url, args.split, args.limit, Path(args.out))
    print(f"wrote {n} utterances to {Path(args.out) / 'manifest.jsonl'}")


if __name__ == "__main__":
    sys.exit(main())

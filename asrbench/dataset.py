"""A benchmark set is a JSONL manifest: one utterance per line.

    {"id": "fleurs-hi-0001", "audio": "audio/0001.wav", "text": "reference transcript", "duration": 7.4}

`audio` is relative to the manifest's folder. `duration` (seconds) is optional; if missing it is
read from the WAV header, which works for WAV only.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Utterance:
    id: str
    audio: Path
    text: str
    duration: float


class ManifestError(ValueError):
    pass


def wav_duration(path: Path) -> float:
    """Duration from the RIFF header. Unlike the `wave` module this works for any encoding,
    including 32-bit float (format 3), which is what FLEURS ships."""
    with open(path, "rb") as f:
        if f.read(4) != b"RIFF" or f.read(4) and f.read(4) != b"WAVE":
            raise ManifestError(f"{path}: not a RIFF/WAVE file")
        byte_rate = None
        while True:
            header = f.read(8)
            if len(header) < 8:
                break
            chunk_id, size = header[:4], struct.unpack("<I", header[4:])[0]
            if chunk_id == b"fmt ":
                fmt = f.read(size)
                byte_rate = struct.unpack("<I", fmt[8:12])[0]  # sample_rate * channels * bytes per sample
                f.seek(size % 2, 1)
            elif chunk_id == b"data":
                if not byte_rate:
                    raise ManifestError(f"{path}: data chunk before fmt chunk")
                return size / byte_rate
            else:
                f.seek(size + size % 2, 1)  # chunks are word-aligned
    raise ManifestError(f"{path}: no data chunk")


def load_manifest(path: str | Path, limit: int | None = None) -> list[Utterance]:
    path = Path(path)
    base = path.parent
    out: list[Utterance] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ManifestError(f"{path}:{lineno}: not valid JSON ({e.msg})") from e
            for key in ("id", "audio", "text"):
                if not isinstance(row.get(key), str) or not row[key]:
                    raise ManifestError(f"{path}:{lineno}: missing or empty '{key}'")
            if row["id"] in seen:
                raise ManifestError(f"{path}:{lineno}: duplicate id '{row['id']}'")
            seen.add(row["id"])
            audio = (base / row["audio"]).resolve()
            if not audio.exists():
                raise ManifestError(f"{path}:{lineno}: audio file not found: {audio}")
            duration = row.get("duration")
            if duration is None:
                if audio.suffix.lower() != ".wav":
                    raise ManifestError(f"{path}:{lineno}: 'duration' is required for non-WAV audio")
                duration = wav_duration(audio)
            out.append(Utterance(row["id"], audio, row["text"], float(duration)))
            if limit and len(out) >= limit:
                break
    if not out:
        raise ManifestError(f"{path}: no utterances")
    return out

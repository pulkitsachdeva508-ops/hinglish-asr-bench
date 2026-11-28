import json
import struct
import sys
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def write_silence(path: Path, seconds: float, rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack("<h", 0) * int(seconds * rate))


@pytest.fixture
def tiny_set(tmp_path: Path) -> Path:
    """Three WAV clips and a manifest. The audio is silence; the scripted provider supplies the text."""
    rows = [
        ("u1", 2.0, "मैं कल meeting में था"),
        ("u2", 3.0, "प्रोसेस और थ्रेड में क्या फ़र्क़ है?"),
        ("u3", 1.0, "deadlock के चार conditions हैं"),
    ]
    with (tmp_path / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for uid, secs, text in rows:
            write_silence(tmp_path / f"{uid}.wav", secs)
            f.write(json.dumps({"id": uid, "audio": f"{uid}.wav", "text": text}, ensure_ascii=False) + "\n")
    return tmp_path

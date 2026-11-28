from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol


@dataclass
class Transcript:
    text: str
    processing_seconds: float
    raw: dict = field(default_factory=dict)


class Provider(Protocol):
    name: str
    price_per_hour: float | None
    currency: str

    def transcribe(self, audio: Path) -> Transcript: ...


class ProviderError(RuntimeError):
    pass


# --- HTTP plumbing (stdlib only) ----------------------------------------------------------------

# An opener takes a prepared Request and returns (status, body). Tests pass a fake one.
Opener = Callable[[urllib.request.Request, float], tuple[int, bytes]]


def urllib_opener(req: urllib.request.Request, timeout: float) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return res.status, res.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    """Build a multipart/form-data body. files: name -> (filename, content, content_type)."""
    boundary = f"----asrbench{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    for name, (filename, content, ctype) in files.items():
        head = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode()
        parts.append(head + content + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


AUDIO_TYPES = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".ogg": "audio/ogg", ".m4a": "audio/mp4"}


def audio_type(path: Path) -> str:
    return AUDIO_TYPES.get(path.suffix.lower(), "application/octet-stream")


def timed_json(opener: Opener, req: urllib.request.Request, timeout: float) -> tuple[dict, float]:
    """Send a request, time it end to end, parse JSON, raise a readable error on failure."""
    start = time.perf_counter()
    status, body = opener(req, timeout)
    elapsed = time.perf_counter() - start
    if status >= 400:
        raise ProviderError(f"HTTP {status}: {body[:300].decode('utf-8', 'replace')}")
    try:
        return json.loads(body), elapsed
    except json.JSONDecodeError as e:
        raise ProviderError(f"response was not JSON: {body[:200]!r}") from e

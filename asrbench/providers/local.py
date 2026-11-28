"""Local models. Imported lazily so the rest of the bench works without them installed."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .base import ProviderError, Transcript

WHISPER_RATE = 16000


def read_wav_16k(path: Path):
    """Read a PCM-16, PCM-32 or float-32 WAV into a mono float32 numpy array at 16 kHz,
    which is what Whisper expects. Resampling is linear interpolation: fine for speech
    benchmarking, not for audio production."""
    import struct

    import numpy as np

    raw = path.read_bytes()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ProviderError(f"{path}: not a RIFF/WAVE file")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(raw):
        cid, size = raw[pos:pos + 4], struct.unpack("<I", raw[pos + 4:pos + 8])[0]
        body = raw[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            data = body
        pos += 8 + size + (size % 2)
    if fmt is None or data is None:
        raise ProviderError(f"{path}: missing fmt or data chunk")
    tag, channels, rate, _, _, bits = fmt
    if tag == 3 and bits == 32:
        samples = np.frombuffer(data, dtype="<f4").astype(np.float32)
    elif tag == 1 and bits == 16:
        samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif tag == 1 and bits == 32:
        samples = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ProviderError(f"{path}: unsupported WAV encoding (format {tag}, {bits}-bit)")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != WHISPER_RATE:
        n = int(round(len(samples) * WHISPER_RATE / rate))
        samples = np.interp(np.linspace(0, len(samples) - 1, n), np.arange(len(samples)), samples).astype(np.float32)
    return samples


@dataclass
class FasterWhisper:
    """Whisper via faster-whisper (CTranslate2): `pip install faster-whisper`.
    model: tiny | base | small | medium | large-v3 | large-v3-turbo, or a local path.
    device: 'cuda' with compute_type 'float16' on a GPU; 'cpu' with 'int8' otherwise.
    There is no per-hour price for local runs; compare on RTF and on your hardware cost instead."""

    name: str
    model: str = "large-v3"
    device: str = "auto"
    compute_type: str = "default"
    language: str | None = "hi"
    beam_size: int = 5
    price_per_hour: float | None = None
    currency: str = "USD"
    _model: object = field(default=None, init=False, repr=False)

    def _load(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel  # type: ignore[import-not-found]
            except ImportError as e:
                raise ProviderError("faster-whisper is not installed: pip install faster-whisper") from e
            self._model = WhisperModel(self.model, device=self.device, compute_type=self.compute_type)
        return self._model

    def transcribe(self, audio: Path) -> Transcript:
        model = self._load()  # loading time is excluded from the measurement on purpose
        start = time.perf_counter()
        # WAV is decoded here (numpy only), other formats go through faster-whisper's PyAV decoder.
        # Decoding ourselves also sidesteps a faster-whisper 1.2 / PyAV 16 incompatibility.
        source = read_wav_16k(audio) if audio.suffix.lower() == ".wav" else str(audio)
        segments, info = model.transcribe(  # type: ignore[attr-defined]
            source, language=self.language, beam_size=self.beam_size, vad_filter=True
        )
        text = " ".join(s.text.strip() for s in segments)  # segments is lazy: decoding happens here
        elapsed = time.perf_counter() - start
        return Transcript(text, elapsed, {"language": info.language, "language_probability": info.language_probability})

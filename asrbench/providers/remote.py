"""Hosted speech-to-text APIs. Each reads its key from an environment variable you name in the
provider config; no key ever lives in this repository.

Latency here is measured end to end from this machine (upload + queue + inference + download),
because that is what an application actually waits for. It is not the provider's GPU time.
"""

from __future__ import annotations

import base64
import json
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .base import Opener, ProviderError, Transcript, audio_type, multipart, timed_json, urllib_opener


@dataclass
class OpenAICompatible:
    """Any endpoint that implements OpenAI's POST /audio/transcriptions
    (OpenAI's whisper-1, Groq's whisper-large-v3 and -turbo, many self-hosted servers)."""

    name: str
    base_url: str
    model: str
    api_key: str
    language: str | None = "hi"
    prompt: str | None = None
    price_per_hour: float | None = None
    currency: str = "USD"
    timeout: float = 120.0
    opener: Opener = field(default=urllib_opener, repr=False)

    def build_request(self, audio: Path) -> urllib.request.Request:
        fields = {"model": self.model, "response_format": "json", "temperature": "0"}
        if self.language:
            fields["language"] = self.language
        if self.prompt:
            fields["prompt"] = self.prompt
        body, ctype = multipart(fields, {"file": (audio.name, audio.read_bytes(), audio_type(audio))})
        return urllib.request.Request(
            f"{self.base_url.rstrip('/')}/audio/transcriptions",
            data=body,
            method="POST",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": ctype},
        )

    def transcribe(self, audio: Path) -> Transcript:
        data, elapsed = timed_json(self.opener, self.build_request(audio), self.timeout)
        if "text" not in data:
            raise ProviderError(f"no 'text' in response: {json.dumps(data)[:200]}")
        return Transcript(data["text"], elapsed, data)


@dataclass
class Sarvam:
    """Sarvam AI POST /speech-to-text (synchronous; clips up to about 30 seconds).
    mode: transcribe | translit | codemix | verbatim. 'codemix' writes English words in Latin
    script inside Hindi speech, which is the interesting setting for Hinglish."""

    name: str
    api_key: str
    model: str = "saaras:v4"
    mode: str = "transcribe"
    language_code: str = "hi-IN"
    base_url: str = "https://api.sarvam.ai"
    price_per_hour: float | None = None
    currency: str = "INR"
    timeout: float = 120.0
    opener: Opener = field(default=urllib_opener, repr=False)

    def build_request(self, audio: Path) -> urllib.request.Request:
        fields = {"model": self.model, "mode": self.mode, "language_code": self.language_code}
        body, ctype = multipart(fields, {"file": (audio.name, audio.read_bytes(), audio_type(audio))})
        return urllib.request.Request(
            f"{self.base_url.rstrip('/')}/speech-to-text",
            data=body,
            method="POST",
            headers={"api-subscription-key": self.api_key, "Content-Type": ctype},
        )

    def transcribe(self, audio: Path) -> Transcript:
        data, elapsed = timed_json(self.opener, self.build_request(audio), self.timeout)
        if "transcript" not in data:
            raise ProviderError(f"no 'transcript' in response: {json.dumps(data)[:200]}")
        return Transcript(data["transcript"], elapsed, data)


@dataclass
class CloudflareWorkersAI:
    """Cloudflare Workers AI, e.g. model '@cf/openai/whisper-large-v3-turbo'.
    The audio goes base64-encoded in a JSON body. Long files should be cut into pieces first."""

    name: str
    account_id: str
    api_token: str
    model: str = "@cf/openai/whisper-large-v3-turbo"
    language: str | None = "hi"
    price_per_hour: float | None = None
    currency: str = "USD"
    timeout: float = 120.0
    opener: Opener = field(default=urllib_opener, repr=False)

    def build_request(self, audio: Path) -> urllib.request.Request:
        payload: dict = {"audio": base64.b64encode(audio.read_bytes()).decode("ascii")}
        if self.language:
            payload["language"] = self.language
        return urllib.request.Request(
            f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/ai/run/{self.model}",
            data=json.dumps(payload).encode(),
            method="POST",
            headers={"Authorization": f"Bearer {self.api_token}", "Content-Type": "application/json"},
        )

    def transcribe(self, audio: Path) -> Transcript:
        data, elapsed = timed_json(self.opener, self.build_request(audio), self.timeout)
        text = (data.get("result") or {}).get("text")
        if not data.get("success", True) or text is None:
            raise ProviderError(f"Workers AI error: {json.dumps(data.get('errors', data))[:200]}")
        return Transcript(text, elapsed, data)

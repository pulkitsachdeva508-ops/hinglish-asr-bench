"""Build providers from a JSON config file (see providers.example.json)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .base import Provider, ProviderError, Transcript
from .local import FasterWhisper
from .remote import CloudflareWorkersAI, OpenAICompatible, Sarvam

__all__ = ["Provider", "ProviderError", "Replay", "Transcript", "load_providers", "Scripted"]


@dataclass
class Scripted:
    """A provider that returns canned transcripts. For tests and dry runs; costs nothing."""

    name: str
    transcripts: dict[str, str]  # audio file name -> text
    seconds: float = 0.5
    price_per_hour: float | None = None
    currency: str = "USD"

    def transcribe(self, audio: Path) -> Transcript:
        if audio.name not in self.transcripts:
            raise ProviderError(f"no scripted transcript for {audio.name}")
        return Transcript(self.transcripts[audio.name], self.seconds)


@dataclass
class Replay:
    """Replays transcripts saved by an earlier run, so a results folder can be rescored
    (with different normalisation, or after a scoring fix) without paying for the API calls again."""

    name: str
    saved: dict[str, tuple[str, float, str]]  # audio file name -> (hypothesis, seconds, error)
    price_per_hour: float | None = None
    currency: str = "USD"

    def transcribe(self, audio: Path) -> Transcript:
        if audio.name not in self.saved:
            raise ProviderError(f"no saved transcript for {audio.name}")
        text, seconds, error = self.saved[audio.name]
        if error:
            raise ProviderError(error)
        return Transcript(text, seconds)


def _secret(cfg: dict, key: str) -> str:
    env_name = cfg.get(key)
    if not env_name:
        raise ProviderError(f"provider '{cfg.get('name')}': '{key}' must name an environment variable")
    value = os.environ.get(env_name)
    if not value:
        raise ProviderError(f"provider '{cfg.get('name')}': environment variable {env_name} is not set")
    return value


def build(cfg: dict) -> Provider:
    kind = cfg.get("type")
    common = {"name": cfg["name"], "price_per_hour": cfg.get("price_per_hour")}
    if "currency" in cfg:
        common["currency"] = cfg["currency"]
    if kind == "openai_compatible":
        return OpenAICompatible(
            base_url=cfg["base_url"], model=cfg["model"], api_key=_secret(cfg, "api_key_env"),
            language=cfg.get("language", "hi"), prompt=cfg.get("prompt"), **common,
        )
    if kind == "sarvam":
        return Sarvam(
            api_key=_secret(cfg, "api_key_env"), model=cfg.get("model", "saaras:v4"),
            mode=cfg.get("mode", "transcribe"), language_code=cfg.get("language_code", "hi-IN"), **common,
        )
    if kind == "cloudflare":
        return CloudflareWorkersAI(
            account_id=_secret(cfg, "account_id_env"), api_token=_secret(cfg, "api_token_env"),
            model=cfg.get("model", "@cf/openai/whisper-large-v3-turbo"), language=cfg.get("language", "hi"), **common,
        )
    if kind == "faster_whisper":
        return FasterWhisper(
            model=cfg.get("model", "large-v3"), device=cfg.get("device", "auto"),
            compute_type=cfg.get("compute_type", "default"), language=cfg.get("language", "hi"), **common,
        )
    raise ProviderError(f"unknown provider type: {kind!r}")


def load_providers(config_path: str | Path, only: list[str] | None = None) -> list[Provider]:
    configs = json.loads(Path(config_path).read_text(encoding="utf-8"))
    selected = [c for c in configs if not only or c["name"] in only]
    if only:
        missing = set(only) - {c["name"] for c in selected}
        if missing:
            raise ProviderError(f"not in {config_path}: {', '.join(sorted(missing))}")
    return [build(c) for c in selected]

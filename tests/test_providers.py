import base64
import json
from pathlib import Path

import pytest

from asrbench.providers import ProviderError, load_providers
from asrbench.providers.remote import CloudflareWorkersAI, OpenAICompatible, Sarvam


class FakeOpener:
    """Records the request and returns a canned response, so no network is touched."""

    def __init__(self, status=200, body: dict | bytes = b"{}"):
        self.status = status
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.requests = []

    def __call__(self, req, timeout):
        self.requests.append(req)
        return self.status, self.body


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    p = tmp_path / "clip.wav"
    p.write_bytes(b"RIFF....WAVEfake")
    return p


def test_openai_compatible_sends_multipart_with_model_and_language(clip):
    opener = FakeOpener(body={"text": "नमस्ते"})
    p = OpenAICompatible(name="groq", base_url="https://api.groq.com/openai/v1/", model="whisper-large-v3",
                         api_key="k-test", language="hi", opener=opener)
    t = p.transcribe(clip)
    req = opener.requests[0]
    assert t.text == "नमस्ते"
    assert req.full_url == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert req.get_header("Authorization") == "Bearer k-test"
    assert req.get_header("Content-type").startswith("multipart/form-data; boundary=")
    body = req.data.decode("latin-1")
    assert 'name="model"\r\n\r\nwhisper-large-v3' in body
    assert 'name="language"\r\n\r\nhi' in body
    assert 'filename="clip.wav"' in body and "RIFF....WAVEfake" in body


def test_sarvam_uses_its_own_auth_header_and_fields(clip):
    opener = FakeOpener(body={"transcript": "मैं कल meeting में था", "language_code": "hi-IN"})
    p = Sarvam(name="sarvam", api_key="s-test", mode="codemix", opener=opener)
    assert p.transcribe(clip).text == "मैं कल meeting में था"
    req = opener.requests[0]
    assert req.full_url == "https://api.sarvam.ai/speech-to-text"
    assert req.get_header("Api-subscription-key") == "s-test"
    body = req.data.decode("latin-1")
    assert 'name="mode"\r\n\r\ncodemix' in body and 'name="model"\r\n\r\nsaaras:v4' in body


def test_cloudflare_sends_base64_json(clip):
    opener = FakeOpener(body={"success": True, "result": {"text": "हाँ"}})
    p = CloudflareWorkersAI(name="cf", account_id="acc", api_token="t", opener=opener)
    assert p.transcribe(clip).text == "हाँ"
    req = opener.requests[0]
    assert req.full_url.endswith("/accounts/acc/ai/run/@cf/openai/whisper-large-v3-turbo")
    sent = json.loads(req.data)
    assert base64.b64decode(sent["audio"]) == clip.read_bytes()


def test_http_errors_become_readable_provider_errors(clip):
    p = OpenAICompatible(name="x", base_url="https://x", model="m", api_key="k",
                         opener=FakeOpener(status=429, body=b'{"error":"rate limited"}'))
    with pytest.raises(ProviderError, match="HTTP 429: .*rate limited"):
        p.transcribe(clip)


def test_config_reads_keys_from_named_env_vars(tmp_path, monkeypatch):
    cfg = tmp_path / "providers.json"
    cfg.write_text(json.dumps([
        {"name": "g", "type": "openai_compatible", "base_url": "https://x", "model": "m",
         "api_key_env": "MY_TEST_KEY", "price_per_hour": 0.5},
        {"name": "s", "type": "sarvam", "api_key_env": "OTHER_KEY"},
    ]))
    monkeypatch.setenv("MY_TEST_KEY", "abc")
    [g] = load_providers(cfg, only=["g"])
    assert g.api_key == "abc" and g.price_per_hour == 0.5
    with pytest.raises(ProviderError, match="OTHER_KEY is not set"):
        load_providers(cfg, only=["s"])
    with pytest.raises(ProviderError, match="not in .*: nope"):
        load_providers(cfg, only=["nope"])


def test_example_config_is_valid_and_contains_no_keys():
    cfg = json.loads((Path(__file__).resolve().parent.parent / "providers.example.json").read_text(encoding="utf-8"))
    assert len({c["name"] for c in cfg}) == len(cfg)
    for c in cfg:
        for k, v in c.items():
            if k.endswith("_env"):
                assert v.isupper(), "config must name env vars, never hold secrets"
        assert c.get("price_per_hour") is None, "prices are filled in by whoever runs the bench, with a date"

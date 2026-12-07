import json

import pytest
import requests

from core.inference_router import InferenceRouter
from core.model_metadata import GenerationParams, Usage
from core.ollama_client import OllamaClient
from tests.fakes import FakeProvider
from utils.error_handler import InferenceError, ModelNotFoundError, ValidationError

PARAMS = GenerationParams()
MESSAGES = [{"role": "user", "content": "hi"}]


# ---- Router ---------------------------------------------------------------

def test_router_streams_deltas_then_result():
    router = InferenceRouter({"fake": FakeProvider()})
    events = list(router.stream("fake:model-a", MESSAGES, PARAMS))

    assert [event.delta for event in events if event.delta] == ["Hello", " world"]
    result = events[-1].result
    assert result is not None
    assert result.text == "Hello world"
    assert result.provider == "fake"
    assert result.model_id == "model-a"
    assert (result.prompt_tokens, result.completion_tokens) == (3, 2)
    assert result.latency_s >= 0


def test_router_generate_returns_final_result():
    router = InferenceRouter({"fake": FakeProvider()})
    assert router.generate("fake:m", MESSAGES, PARAMS).text == "Hello world"


def test_router_keeps_colons_in_model_id():
    provider = FakeProvider()
    InferenceRouter({"fake": provider}).generate("fake:qwen3:4b", MESSAGES, PARAMS)
    assert provider.calls[0][0] == "qwen3:4b"


def test_router_hides_think_blocks():
    provider = FakeProvider(chunks=("<think>secret reasoning</think>", "Answer"))
    result = InferenceRouter({"fake": provider}).generate("fake:m", MESSAGES, PARAMS)
    assert result.text == "Answer"


def test_router_reports_missing_usage_as_none():
    provider = FakeProvider(usage=None)
    result = InferenceRouter({"fake": provider}).generate("fake:m", MESSAGES, PARAMS)
    assert result.completion_tokens is None


def test_router_rejects_empty_output():
    provider = FakeProvider(chunks=("<think>only thinking",))
    with pytest.raises(InferenceError):
        InferenceRouter({"fake": provider}).generate("fake:m", MESSAGES, PARAMS)


def test_router_rejects_unknown_provider():
    with pytest.raises(ValidationError):
        InferenceRouter({}).generate("missing:m", MESSAGES, PARAMS)


def test_router_rejects_malformed_key():
    with pytest.raises(ValidationError):
        InferenceRouter({}).generate("no-separator", MESSAGES, PARAMS)


# ---- Ollama client (HTTP mocked) -------------------------------------------

class FakeResponse:
    def __init__(self, payload=None, status_code=200, lines=()):
        self._payload = payload if payload is not None else {}
        self.status_code = status_code
        self._lines = [json.dumps(line).encode() for line in lines]
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def iter_lines(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def test_ollama_status_lists_installed_models(monkeypatch):
    payload = {"models": [{"name": "qwen3:4b"}, {"name": "phi4-mini:latest"}]}
    monkeypatch.setattr("core.ollama_client.requests.get", lambda url, timeout: FakeResponse(payload))

    status = OllamaClient("http://localhost:11434", 30).status()

    assert status.available
    assert status.installed == frozenset({"qwen3:4b", "phi4-mini:latest"})


def test_ollama_status_when_server_is_down(monkeypatch):
    def refuse(url, timeout):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr("core.ollama_client.requests.get", refuse)
    status = OllamaClient("http://localhost:11434", 30).status()
    assert not status.available
    assert "ollama serve" in status.message


def test_ollama_stream_yields_text_and_usage(monkeypatch):
    lines = [
        {"message": {"content": "Hi"}, "done": False},
        {"message": {"content": " there"}, "done": False},
        {"message": {"content": ""}, "done": True, "prompt_eval_count": 5, "eval_count": 2},
    ]
    monkeypatch.setattr("core.ollama_client.requests.post", lambda *a, **k: FakeResponse(lines=lines))

    events = list(OllamaClient("http://localhost:11434", 30).stream_chat("qwen3:4b", MESSAGES, PARAMS))

    assert "".join(event.delta for event in events) == "Hi there"
    assert events[-1].usage == Usage(5, 2)


def test_ollama_model_not_installed(monkeypatch):
    response = FakeResponse({"error": "model not found"}, status_code=404)
    monkeypatch.setattr("core.ollama_client.requests.post", lambda *a, **k: response)

    with pytest.raises(ModelNotFoundError, match="ollama pull"):
        list(OllamaClient("http://localhost:11434", 30).stream_chat("nope:1b", MESSAGES, PARAMS))

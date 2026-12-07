"""Ollama provider: talks to a local Ollama server over its REST API."""

import json
from collections.abc import Iterator

import requests

from core.model_metadata import (
    GenerationParams,
    Message,
    ProviderStatus,
    StreamEvent,
    Usage,
    normalize_ollama_tag,
)
from utils.error_handler import InferenceError, ModelNotFoundError, ProviderUnavailableError

STATUS_TIMEOUT_S = 3
CONNECT_TIMEOUT_S = 5


class OllamaClient:
    name = "ollama"

    def __init__(self, base_url: str, timeout: int) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def status(self) -> ProviderStatus:
        """Probe the server and list installed models."""
        try:
            response = requests.get(f"{self._base_url}/api/tags", timeout=STATUS_TIMEOUT_S)
            response.raise_for_status()
            entries = response.json().get("models", [])
            installed = frozenset(
                normalize_ollama_tag(entry.get("name") or entry["model"]) for entry in entries
            )
        except requests.RequestException:
            return ProviderStatus(
                False,
                f"Ollama is not reachable at {self._base_url}. Start the Ollama app or run `ollama serve`.",
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            return ProviderStatus(False, "Ollama returned an unexpected response.")
        return ProviderStatus(True, f"Running with {len(installed)} model(s) installed.", installed)

    def stream_chat(
        self, model_id: str, messages: list[Message], params: GenerationParams
    ) -> Iterator[StreamEvent]:
        payload = {
            "model": model_id,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": params.temperature,
                "top_p": params.top_p,
                "num_predict": params.max_tokens,
            },
        }
        try:
            with requests.post(
                f"{self._base_url}/api/chat",
                json=payload,
                stream=True,
                timeout=(CONNECT_TIMEOUT_S, self._timeout),
            ) as response:
                if response.status_code != 200:
                    self._raise_http_error(response, model_id)
                for line in response.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise InferenceError(f"Ollama error: {chunk['error']}")
                    content = (chunk.get("message") or {}).get("content", "")
                    if content:
                        yield StreamEvent(delta=content)
                    if chunk.get("done"):
                        yield StreamEvent(
                            usage=Usage(chunk.get("prompt_eval_count"), chunk.get("eval_count"))
                        )
                        return
        except requests.ConnectionError as exc:
            raise ProviderUnavailableError(
                f"Cannot reach Ollama at {self._base_url}. Start the Ollama app or run `ollama serve`."
            ) from exc
        except requests.Timeout as exc:
            raise InferenceError(
                f"Ollama did not respond within {self._timeout} s. The model may still be loading; "
                "retry, or raise OPENLAB_REQUEST_TIMEOUT."
            ) from exc
        except requests.RequestException as exc:
            raise InferenceError(f"Request to Ollama failed: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise InferenceError("Ollama sent a malformed response.") from exc

    @staticmethod
    def _raise_http_error(response: requests.Response, model_id: str) -> None:
        try:
            payload = response.json()
            detail = payload.get("error", "") if isinstance(payload, dict) else ""
        except ValueError:
            detail = response.text[:200]
        if response.status_code == 404:
            raise ModelNotFoundError(
                f"Model '{model_id}' is not installed in Ollama. Run: ollama pull {model_id}"
            )
        raise InferenceError(f"Ollama rejected the request (HTTP {response.status_code}): {detail}")

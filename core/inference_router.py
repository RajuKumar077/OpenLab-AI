"""Routes a model key such as 'ollama:qwen3:4b' to the right provider and measures latency."""

import time
from collections.abc import Iterator, Mapping

from core.model_metadata import (
    GenerationParams,
    GenerationResult,
    InferenceProvider,
    Message,
    StreamEvent,
    Usage,
    parse_model_key,
)
from utils.error_handler import InferenceError, ValidationError
from utils.helpers import strip_thinking


class InferenceRouter:
    def __init__(self, providers: Mapping[str, InferenceProvider]) -> None:
        self._providers = dict(providers)

    def stream(
        self, model_key: str, messages: list[Message], params: GenerationParams
    ) -> Iterator[StreamEvent]:
        """Yield text deltas, then one final event carrying the GenerationResult.

        Latency is wall-clock time for the whole call, so a model's first run
        includes the time Ollama needs to load it into memory.
        """
        provider_name, model_id = parse_model_key(model_key)
        provider = self._providers.get(provider_name)
        if provider is None:
            raise ValidationError(f"Unknown provider '{provider_name}'.")

        started = time.perf_counter()
        parts: list[str] = []
        usage = Usage()
        for event in provider.stream_chat(model_id, messages, params):
            if event.delta:
                parts.append(event.delta)
                yield StreamEvent(delta=event.delta)
            if event.usage is not None:
                usage = event.usage
        latency = time.perf_counter() - started

        text = strip_thinking("".join(parts)).strip()
        if not text:
            raise InferenceError(
                "The model returned no visible text. Reasoning models can spend the whole token "
                "budget on hidden thinking; try a higher Max tokens value."
            )
        yield StreamEvent(
            result=GenerationResult(
                text=text,
                provider=provider_name,
                model_id=model_id,
                latency_s=latency,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
            )
        )

    def generate(self, model_key: str, messages: list[Message], params: GenerationParams) -> GenerationResult:
        """Non-streaming convenience wrapper around stream()."""
        result = None
        for event in self.stream(model_key, messages, params):
            if event.result is not None:
                result = event.result
        if result is None:  # stream() always ends with a result or raises
            raise InferenceError("No result was produced.")
        return result

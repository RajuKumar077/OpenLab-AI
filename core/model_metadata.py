"""Shared data types and the provider interface (no I/O, no behaviour)."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

from utils.error_handler import ValidationError

# A chat message in the common {"role": ..., "content": ...} format.
Message = dict[str, str]


def normalize_ollama_tag(tag: str) -> str:
    """Ollama treats 'phi4-mini' and 'phi4-mini:latest' as the same model."""
    return tag if ":" in tag else f"{tag}:latest"


@dataclass(frozen=True)
class GenerationParams:
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 512


@dataclass(frozen=True)
class Usage:
    """Token counts reported by a provider (None when it does not report them)."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class GenerationResult:
    text: str
    provider: str
    model_id: str
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class StreamEvent:
    """A text fragment (delta), provider usage, or the final result (router only)."""

    delta: str = ""
    usage: Usage | None = None
    result: GenerationResult | None = None


@dataclass(frozen=True)
class ProviderStatus:
    """Result of probing a provider: usable or not, a message, and ready models."""

    available: bool
    message: str
    installed: frozenset[str] = frozenset()


class InferenceProvider(Protocol):
    """Interface every inference backend implements."""

    name: str

    def status(self) -> ProviderStatus: ...

    def stream_chat(
        self, model_id: str, messages: list[Message], params: GenerationParams
    ) -> Iterator[StreamEvent]: ...


@dataclass(frozen=True)
class ModelSpec:
    """A curated model and the identifiers used by each provider."""

    display_name: str
    family: str
    license: str
    ollama_tag: str | None = None
    hf_repo: str | None = None
    notes: str = ""


@dataclass(frozen=True)
class ModelOption:
    """One selectable entry in a model dropdown."""

    provider: str
    model_id: str
    label: str
    available: bool

    @property
    def key(self) -> str:
        return make_model_key(self.provider, self.model_id)


def make_model_key(provider: str, model_id: str) -> str:
    return f"{provider}:{model_id}"


def parse_model_key(key: str | None) -> tuple[str, str]:
    """Split 'ollama:qwen3:4b' into ('ollama', 'qwen3:4b')."""
    if not key or ":" not in key:
        raise ValidationError("Select a model first.")
    provider, model_id = key.split(":", 1)
    if not provider or not model_id:
        raise ValidationError(f"Invalid model selection: '{key}'.")
    return provider, model_id


@dataclass(frozen=True)
class HubModelSummary:
    repo_id: str
    task: str
    downloads: int
    likes: int
    license: str
    library: str
    is_gguf: bool
    gated: bool


@dataclass(frozen=True)
class HubModelDetails:
    repo_id: str
    task: str
    library: str
    license: str
    downloads: int
    likes: int
    gated: bool
    is_gguf: bool
    parameters: int | None
    last_modified: str
    tags: tuple[str, ...]
    inference_providers: tuple[str, ...]
    card_excerpt: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo_id}"

"""Hugging Face integration: hosted inference (provider) and Hub discovery (catalog)."""

import re
from collections.abc import Iterator

import httpx  # installed with Gradio; newer huggingface_hub versions raise httpx errors
import requests
from huggingface_hub import HfApi, InferenceClient, ModelCard
from huggingface_hub.errors import HfHubHTTPError

from core.model_metadata import (
    GenerationParams,
    HubModelDetails,
    HubModelSummary,
    Message,
    ProviderStatus,
    StreamEvent,
    Usage,
)
from utils.error_handler import (
    DiscoveryError,
    InferenceError,
    ModelNotFoundError,
    ProviderUnavailableError,
    ValidationError,
    logger,
)

REPO_ID_PATTERN = re.compile(r"^[\w.\-]+(/[\w.\-]+)?$")
CARD_EXCERPT_CHARS = 3000
SEARCH_FIELDS = ["downloads", "likes", "pipeline_tag", "tags", "library_name", "gated"]
DETAIL_FIELDS = [
    "pipeline_tag", "tags", "library_name", "downloads", "likes", "gated",
    "safetensors", "lastModified", "inferenceProviderMapping",
]
TIMEOUT_ERRORS = (requests.Timeout, httpx.TimeoutException)
NETWORK_ERRORS = (requests.RequestException, httpx.HTTPError)


class HuggingFaceInferenceClient:
    """Hosted chat completion through Hugging Face Inference Providers.

    Free accounts get a limited monthly quota, and a model only works if some
    inference provider serves it. Errors are mapped to plain-language messages.
    """

    name = "huggingface"

    def __init__(self, token: str | None, timeout: int) -> None:
        self._token = token
        self._timeout = timeout

    def status(self) -> ProviderStatus:
        if not self._token:
            return ProviderStatus(
                False,
                "Hosted inference needs a free Hugging Face token (set HF_TOKEN). "
                "Free accounts have a limited monthly quota.",
            )
        return ProviderStatus(
            True,
            "Token configured. Calls use your free quota, and only models served by an "
            "inference provider will respond.",
        )

    def stream_chat(
        self, model_id: str, messages: list[Message], params: GenerationParams
    ) -> Iterator[StreamEvent]:
        if not self._token:
            raise ProviderUnavailableError("Hosted inference needs HF_TOKEN. See .env.example.")
        client = InferenceClient(provider="auto", token=self._token, timeout=self._timeout)
        usage = None
        try:
            stream = client.chat_completion(
                messages=messages,
                model=model_id,
                max_tokens=params.max_tokens,
                temperature=params.temperature,
                top_p=params.top_p,
                stream=True,
            )
            for chunk in stream:
                if chunk.choices:
                    content = chunk.choices[0].delta.content
                    if content:
                        yield StreamEvent(delta=content)
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = Usage(chunk_usage.prompt_tokens, chunk_usage.completion_tokens)
        except HfHubHTTPError as exc:
            response = getattr(exc, "response", None)
            raise self._map_http_error(getattr(response, "status_code", None), model_id) from exc
        except TIMEOUT_ERRORS as exc:
            raise InferenceError(f"Hosted inference timed out after {self._timeout} s.") from exc
        except NETWORK_ERRORS as exc:
            raise ProviderUnavailableError("Could not reach Hugging Face. Check your connection.") from exc
        except Exception as exc:  # the library raises varied types for unsupported models
            logger.exception("Unexpected hosted inference failure for %s", model_id)
            raise InferenceError(
                f"Hosted inference failed for '{model_id}' ({type(exc).__name__}). "
                "The model may not be served by any inference provider."
            ) from exc
        yield StreamEvent(usage=usage)

    @staticmethod
    def _map_http_error(status_code: int | None, model_id: str) -> Exception:
        if status_code in (401, 403):
            return ProviderUnavailableError(
                f"Hugging Face rejected the token for '{model_id}'. Check HF_TOKEN, and for gated "
                "models accept the license on the model page."
            )
        if status_code == 402:
            return ProviderUnavailableError("Your free Hugging Face inference quota is used up for now.")
        if status_code == 404:
            return ModelNotFoundError(f"'{model_id}' is not available on any Hugging Face inference provider.")
        if status_code == 429:
            return InferenceError("Hugging Face is rate limiting requests. Wait a moment and retry.")
        return InferenceError(f"Hosted inference failed (HTTP {status_code or 'unknown'}).")


def _tag_value(tags: tuple[str, ...], prefix: str) -> str:
    """Return the value of a 'prefix:value' tag, e.g. license:apache-2.0."""
    marker = f"{prefix}:"
    return next((tag[len(marker):] for tag in tags if tag.startswith(marker)), "")


def _is_gguf(tags: tuple[str, ...], library: str) -> bool:
    return library == "gguf" or "gguf" in tags


def _provider_names(mapping) -> tuple[str, ...]:
    """Names of inference providers serving a model (the Hub returns a list or a dict)."""
    if not mapping:
        return ()
    if isinstance(mapping, dict):
        return tuple(sorted(mapping))
    names = {getattr(item, "provider", "") for item in mapping}
    return tuple(sorted(names - {""}))


class HubCatalog:
    """Read-only discovery of models on the Hugging Face Hub."""

    def __init__(self, token: str | None) -> None:
        self._token = token
        self._api = HfApi(token=token)

    def search(
        self, query: str, task: str, sort: str, limit: int, gguf_only: bool = False
    ) -> list[HubModelSummary]:
        try:
            models = self._api.list_models(
                search=query.strip() or None,
                pipeline_tag=task or None,
                filter="gguf" if gguf_only else None,
                sort=sort,
                limit=limit,
                expand=SEARCH_FIELDS,
            )
            # list_models is lazy: the network calls happen while iterating.
            return [self._summarize(model) for model in models]
        except (HfHubHTTPError, ValueError, *NETWORK_ERRORS) as exc:
            raise DiscoveryError(f"Could not search the Hugging Face Hub: {exc}") from exc

    def details(self, repo_id: str) -> HubModelDetails:
        repo_id = (repo_id or "").strip()
        if not REPO_ID_PATTERN.match(repo_id):
            raise ValidationError("Enter a model id like 'owner/name'.")
        try:
            info = self._api.model_info(repo_id, expand=DETAIL_FIELDS)
        except (HfHubHTTPError, ValueError, *NETWORK_ERRORS) as exc:
            raise DiscoveryError(f"Could not load '{repo_id}' from the Hub: {exc}") from exc

        tags = tuple(info.tags or ())
        library = info.library_name or ""
        safetensors = getattr(info, "safetensors", None)
        return HubModelDetails(
            repo_id=repo_id,
            task=info.pipeline_tag or "",
            library=library,
            license=_tag_value(tags, "license"),
            downloads=info.downloads or 0,
            likes=info.likes or 0,
            gated=bool(info.gated),
            is_gguf=_is_gguf(tags, library),
            parameters=getattr(safetensors, "total", None),
            last_modified=info.last_modified.strftime("%Y-%m-%d") if info.last_modified else "unknown",
            tags=tags,
            inference_providers=_provider_names(getattr(info, "inference_provider_mapping", None)),
            card_excerpt=self._card_excerpt(repo_id),
        )

    def _card_excerpt(self, repo_id: str) -> str:
        try:
            text = ModelCard.load(repo_id, token=self._token, ignore_metadata_errors=True).text or ""
        except (HfHubHTTPError, ValueError, OSError, *NETWORK_ERRORS):
            return "Model card unavailable."
        text = text.strip()
        if len(text) > CARD_EXCERPT_CHARS:
            text = text[:CARD_EXCERPT_CHARS].rstrip() + "\n\n[... truncated, see the full model card on Hugging Face]"
        return text or "This model has no model card text."

    @staticmethod
    def _summarize(model) -> HubModelSummary:
        tags = tuple(model.tags or ())
        library = model.library_name or ""
        return HubModelSummary(
            repo_id=model.id,
            task=model.pipeline_tag or "",
            downloads=model.downloads or 0,
            likes=model.likes or 0,
            license=_tag_value(tags, "license"),
            library=library,
            is_gguf=_is_gguf(tags, library),
            gated=bool(model.gated),
        )

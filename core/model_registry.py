"""Curated model list and live availability of each model on each provider."""

import time
from collections.abc import Mapping

import pandas as pd

from core.model_metadata import (
    InferenceProvider,
    ModelOption,
    ModelSpec,
    ProviderStatus,
    normalize_ollama_tag,
)

# Always re-verify license, memory needs and provider support before relying on an entry.
CURATED_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("Qwen3 4B", "Qwen", "Apache-2.0", "qwen3:4b", "Qwen/Qwen3-4B",
              "Reasoning model; may spend tokens on hidden thinking."),
    ModelSpec("Qwen2.5 7B Instruct", "Qwen", "Apache-2.0", "qwen2.5:7b", "Qwen/Qwen2.5-7B-Instruct",
              "Strong general and coding model."),
    ModelSpec("Phi-4 Mini", "Phi", "MIT", "phi4-mini", "microsoft/Phi-4-mini-instruct",
              "Small model focused on reasoning."),
    ModelSpec("Mistral 7B Instruct", "Mistral", "Apache-2.0", "mistral:7b",
              "mistralai/Mistral-7B-Instruct-v0.3", "General-purpose text generation."),
    ModelSpec("Gemma 3 4B", "Gemma", "Gemma Terms of Use", "gemma3:4b", "google/gemma-3-4b-it",
              "Gated on Hugging Face: accept the license on the model page first."),
    ModelSpec("Gemma 3 1B", "Gemma", "Gemma Terms of Use", "gemma3:1b", "google/gemma-3-1b-it",
              "Very small and fast. Gated on Hugging Face."),
    ModelSpec("SmolLM2 1.7B Instruct", "SmolLM", "Apache-2.0", "smollm2:1.7b",
              "HuggingFaceTB/SmolLM2-1.7B-Instruct", "Tiny model, good for quick experiments."),
)

SNAPSHOT_TTL_S = 10.0


class ModelRegistry:
    def __init__(
        self,
        providers: Mapping[str, InferenceProvider],
        specs: tuple[ModelSpec, ...] = CURATED_MODELS,
    ) -> None:
        self._providers = dict(providers)
        self._specs = specs
        self._snapshot: dict[str, ProviderStatus] = {}
        self._snapshot_at = float("-inf")

    def snapshot(self, force: bool = False) -> dict[str, ProviderStatus]:
        """Provider statuses, cached briefly so several dropdowns share one probe."""
        if force or time.monotonic() - self._snapshot_at > SNAPSHOT_TTL_S:
            self._snapshot = {name: provider.status() for name, provider in self._providers.items()}
            self._snapshot_at = time.monotonic()
        return self._snapshot

    def options(self, force: bool = False) -> list[ModelOption]:
        statuses = self.snapshot(force)
        ollama = statuses.get("ollama")
        hosted = statuses.get("huggingface")
        options: list[ModelOption] = []
        curated_tags: set[str] = set()

        for spec in self._specs:
            if spec.ollama_tag and ollama is not None:
                tag = normalize_ollama_tag(spec.ollama_tag)
                curated_tags.add(tag)
                installed = tag in ollama.installed
                suffix = "" if installed else (" (not installed)" if ollama.available else " (Ollama offline)")
                options.append(ModelOption("ollama", spec.ollama_tag, f"{spec.display_name} · Ollama{suffix}", installed))
            if spec.hf_repo and hosted is not None:
                suffix = "" if hosted.available else " (token needed)"
                options.append(ModelOption("huggingface", spec.hf_repo, f"{spec.display_name} · Hosted{suffix}", hosted.available))

        if ollama is not None:
            for tag in sorted(ollama.installed - curated_tags):
                options.append(ModelOption("ollama", tag, f"{tag} · Ollama (custom)", True))

        options.sort(key=lambda option: not option.available)  # usable models first (stable sort)
        return options

    def choices(self, force: bool = False) -> list[tuple[str, str]]:
        """(label, key) pairs for a Gradio dropdown."""
        return [(option.label, option.key) for option in self.options(force)]

    def default_key(self, index: int = 0) -> str | None:
        """The index-th usable model, falling back to the first one; None if nothing is usable."""
        available = [option.key for option in self.options() if option.available]
        if not available:
            return None
        return available[index] if index < len(available) else available[0]

    def label_for(self, key: str) -> str:
        return next((option.label for option in self.options() if option.key == key), key)

    def curated_table(self) -> pd.DataFrame:
        """Curated models with local and hosted availability shown separately."""
        statuses = self.snapshot()
        ollama = statuses.get("ollama")
        hosted = statuses.get("huggingface")
        rows = []
        for spec in self._specs:
            if not spec.ollama_tag or ollama is None:
                local = "—"
            elif not ollama.available:
                local = "Ollama offline"
            else:
                local = "Installed" if normalize_ollama_tag(spec.ollama_tag) in ollama.installed else "Not installed"
            if not spec.hf_repo or hosted is None:
                remote = "—"
            else:
                remote = "Token configured" if hosted.available else "Needs HF_TOKEN"
            rows.append({
                "Model": spec.display_name,
                "Family": spec.family,
                "License": spec.license,
                "Ollama tag": spec.ollama_tag or "—",
                "Local (Ollama)": local,
                "Hosted (HF)": remote,
                "Notes": spec.notes,
            })
        return pd.DataFrame(rows)

    def status_markdown(self, force: bool = False) -> str:
        lines = [
            f"- {'✅' if status.available else '⚠️'} **{name}**: {status.message}"
            for name, status in self.snapshot(force).items()
        ]
        return "\n".join(lines) or "No providers configured."

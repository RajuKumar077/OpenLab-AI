"""Builds the object graph shared by every UI module (single composition point)."""

from dataclasses import dataclass

from config import Settings
from core.huggingface_client import HubCatalog, HuggingFaceInferenceClient
from core.inference_router import InferenceRouter
from core.model_registry import ModelRegistry
from core.ollama_client import OllamaClient
from database.experiment_repository import ExperimentRepository
from database.models import NewExperiment
from utils.error_handler import StorageError, logger


@dataclass(frozen=True)
class AppContext:
    settings: Settings
    registry: ModelRegistry
    router: InferenceRouter
    catalog: HubCatalog
    repository: ExperimentRepository

    def record(self, experiment: NewExperiment) -> int | None:
        """Save an experiment. A storage failure must never lose the user's answer, so return None."""
        try:
            return self.repository.save(experiment)
        except StorageError as exc:
            logger.warning("Could not save experiment: %s", exc)
            return None


def build_context(settings: Settings) -> AppContext:
    providers = {
        "ollama": OllamaClient(settings.ollama_base_url, settings.request_timeout),
        "huggingface": HuggingFaceInferenceClient(settings.hf_token, settings.request_timeout),
    }
    return AppContext(
        settings=settings,
        registry=ModelRegistry(providers),
        router=InferenceRouter(providers),
        catalog=HubCatalog(settings.hf_token),
        repository=ExperimentRepository(settings.db_path),
    )

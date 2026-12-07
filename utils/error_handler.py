"""Exception hierarchy and logging setup shared by every layer.

All user-facing errors derive from OpenLabError, so the UI can catch one type
and show the message directly.
"""

import logging

logger = logging.getLogger("openlab")


class OpenLabError(Exception):
    """Base class for expected, user-presentable errors."""


class ValidationError(OpenLabError):
    """User input is missing or out of range."""


class InferenceError(OpenLabError):
    """A model could not produce a response."""


class ProviderUnavailableError(InferenceError):
    """The provider is unreachable or not configured."""


class ModelNotFoundError(InferenceError):
    """The provider does not have the requested model."""


class DiscoveryError(OpenLabError):
    """Hugging Face Hub metadata could not be retrieved."""


class StorageError(OpenLabError):
    """The experiment database failed."""


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

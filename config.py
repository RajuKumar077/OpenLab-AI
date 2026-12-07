"""Application settings, loaded once from environment variables (.env supported)."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent


def _int_env(name: str, default: int) -> int:
    """Read an integer environment variable, falling back to a default."""
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str
    hf_token: str | None = field(repr=False)  # repr=False keeps the token out of logs
    request_timeout: int
    data_dir: Path
    host: str
    port: int
    is_hosted: bool  # True when running inside a Hugging Face Space

    @property
    def db_path(self) -> Path:
        return self.data_dir / "openlab.db"

    @property
    def export_dir(self) -> Path:
        return self.data_dir / "exports"


def load_settings() -> Settings:
    load_dotenv(BASE_DIR / ".env")
    is_hosted = "SPACE_ID" in os.environ
    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        hf_token=(os.getenv("HF_TOKEN") or "").strip() or None,
        request_timeout=_int_env("OPENLAB_REQUEST_TIMEOUT", 120),
        data_dir=Path(os.getenv("OPENLAB_DATA_DIR") or BASE_DIR / "data"),
        host="0.0.0.0" if is_hosted else "127.0.0.1",
        port=_int_env("GRADIO_SERVER_PORT", 7860),
        is_hosted=is_hosted,
    )

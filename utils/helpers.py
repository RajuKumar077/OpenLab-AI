"""Small, dependency-light helpers: timestamps, formatting and file exports."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from core.model_metadata import GenerationResult
from utils.error_handler import ValidationError


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _timestamp_slug() -> str:
    # No colons, so the name is valid on Windows.
    return datetime.now().strftime("%Y%m%d_%H%M%S")


_THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> reasoning blocks (also an unfinished one cut off by the token limit)."""
    return _THINK_BLOCK.sub("", text)


def truncate(text: str | None, limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def format_run_metrics(latency_s: float, completion_tokens: int | None) -> str:
    parts = [f"Latency {latency_s:.2f} s"]
    if completion_tokens is None:
        parts.append("tokens n/a")
    else:
        parts.append(f"{completion_tokens} tokens")
        if latency_s > 0:
            parts.append(f"{completion_tokens / latency_s:.1f} tok/s")
    return " · ".join(parts)


def format_metrics(result: GenerationResult) -> str:
    return format_run_metrics(result.latency_s, result.completion_tokens)


def export_conversation(history: list[dict], system_prompt: str, model_key: str, export_dir: Path) -> Path:
    """Write a chat conversation to a JSON file and return its path."""
    messages = [
        {"role": turn["role"], "content": turn["content"]}
        for turn in history
        if turn.get("role") in ("user", "assistant") and isinstance(turn.get("content"), str)
    ]
    payload = {
        "exported_at": utc_now_iso(),
        "model": model_key,
        "system_prompt": (system_prompt or "").strip(),
        "messages": messages,
    }
    export_dir.mkdir(parents=True, exist_ok=True)
    path = export_dir / f"conversation_{_timestamp_slug()}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def export_dataframe(frame: pd.DataFrame, file_format: str, export_dir: Path) -> Path:
    """Write a DataFrame to CSV or JSON and return its path."""
    if frame.empty:
        raise ValidationError("There are no experiments to export yet.")
    if file_format not in ("csv", "json"):
        raise ValidationError(f"Unsupported export format: {file_format}.")
    export_dir.mkdir(parents=True, exist_ok=True)
    path = export_dir / f"openlab_results_{_timestamp_slug()}.{file_format}"
    if file_format == "csv":
        frame.to_csv(path, index=False, encoding="utf-8")
    else:
        frame.to_json(path, orient="records", indent=2, force_ascii=False)
    return path

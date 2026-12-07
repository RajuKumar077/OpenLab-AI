"""Input validation. Every function either returns clean data or raises ValidationError."""

from core.model_metadata import GenerationParams
from utils.error_handler import ValidationError

MAX_PROMPT_CHARS = 20_000
TEMPERATURE_RANGE = (0.0, 2.0)
TOP_P_RANGE = (0.01, 1.0)
MAX_TOKENS_RANGE = (16, 4096)
MAX_SWEEP_VALUES = 6


def validate_prompt(text: str | None, field_name: str = "Prompt") -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValidationError(f"{field_name} cannot be empty.")
    if len(cleaned) > MAX_PROMPT_CHARS:
        raise ValidationError(f"{field_name} is too long (limit {MAX_PROMPT_CHARS:,} characters).")
    return cleaned


def validate_system_prompt(text: str | None) -> str:
    """The system prompt is optional, so empty is allowed."""
    cleaned = (text or "").strip()
    if len(cleaned) > MAX_PROMPT_CHARS:
        raise ValidationError(f"System prompt is too long (limit {MAX_PROMPT_CHARS:,} characters).")
    return cleaned


def _check_range(name: str, value: float, bounds: tuple[float, float]) -> None:
    low, high = bounds
    if not low <= value <= high:
        raise ValidationError(f"{name} must be between {low:g} and {high:g}.")


def build_params(temperature, top_p, max_tokens) -> GenerationParams:
    try:
        temperature_value = float(temperature)
        top_p_value = float(top_p)
        max_tokens_value = int(max_tokens)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Generation settings must be numbers.") from exc
    _check_range("Temperature", temperature_value, TEMPERATURE_RANGE)
    _check_range("Top-p", top_p_value, TOP_P_RANGE)
    _check_range("Max tokens", max_tokens_value, MAX_TOKENS_RANGE)
    return GenerationParams(temperature_value, top_p_value, max_tokens_value)


def parse_temperature_list(text: str | None) -> list[float]:
    """Parse '0.2, 0.7, 1.2' into unique, validated temperatures (order preserved)."""
    values: list[float] = []
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = float(part)
        except ValueError as exc:
            raise ValidationError(f"'{part}' is not a valid temperature.") from exc
        _check_range("Temperature", value, TEMPERATURE_RANGE)
        if value not in values:
            values.append(value)
    if not values:
        raise ValidationError("Enter at least one temperature, e.g. 0.2, 0.7, 1.2.")
    if len(values) > MAX_SWEEP_VALUES:
        raise ValidationError(f"Use at most {MAX_SWEEP_VALUES} temperatures per sweep.")
    return values

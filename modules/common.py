"""Helpers shared by the UI modules."""

import gradio as gr

from core.context import AppContext
from utils.validators import MAX_TOKENS_RANGE, TEMPERATURE_RANGE


def warn(message: object) -> None:
    """Show a non-blocking toast. Must be called from inside an event handler."""
    gr.Warning(str(message), duration=10)


def model_dropdown(ctx: AppContext, label: str, index: int = 0) -> gr.Dropdown:
    """A dropdown of (label, 'provider:model_id') pairs, defaulting to the index-th usable model."""
    return gr.Dropdown(
        choices=ctx.registry.choices(),
        value=ctx.registry.default_key(index),
        label=label,
        interactive=True,
    )


def dropdown_update(ctx: AppContext, current: str | None, index: int = 0, force: bool = True):
    """Re-read provider status; keep the current selection if it is still offered."""
    choices = ctx.registry.choices(force=force)
    keys = [key for _, key in choices]
    value = current if current in keys else ctx.registry.default_key(index)
    return gr.update(choices=choices, value=value)


def dropdown_with(ctx: AppContext, key: str):
    """Select a specific model, adding it to the choices if it is not listed (e.g. a replayed custom model)."""
    choices = ctx.registry.choices()
    if key not in [value for _, value in choices]:
        choices.append((key, key))
    return gr.update(choices=choices, value=key)


def generation_controls() -> tuple[gr.Slider, gr.Slider, gr.Slider]:
    """Temperature, top-p and max-token sliders, created in the current layout context."""
    temperature = gr.Slider(
        TEMPERATURE_RANGE[0], TEMPERATURE_RANGE[1], value=0.7, step=0.05, label="Temperature",
        info="Randomness. Low = focused and repeatable, high = varied and creative.",
    )
    top_p = gr.Slider(
        0.05, 1.0, value=0.9, step=0.05, label="Top-p",
        info="Nucleus sampling. Only the most likely tokens that add up to this probability are considered.",
    )
    max_tokens = gr.Slider(
        MAX_TOKENS_RANGE[0], MAX_TOKENS_RANGE[1], value=512, step=16, label="Max tokens",
        info="Upper limit on the length of the reply.",
    )
    return temperature, top_p, max_tokens

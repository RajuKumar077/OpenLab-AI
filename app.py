"""OpenLab AI entry point: composes the tabs and starts the Gradio server."""

import os

# Must be set before gradio is imported: disables Gradio's usage telemetry.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

from config import load_settings  # noqa: E402
from core.context import AppContext, build_context  # noqa: E402
from modules import analytics, chat, model_arena, model_explorer, prompt_lab  # noqa: E402
from modules.common import dropdown_update  # noqa: E402
from modules.theme import APPLE_CSS, HERO_HTML, apple_theme  # noqa: E402
from utils.error_handler import configure_logging  # noqa: E402

HOSTED_NOTICE = (
    "**Hosted demo.** Ollama is not available here, so only Hugging Face hosted models can generate "
    "text, and only if `HF_TOKEN` is configured. Model Explorer works without one. "
    "Saved experiments are shared by all visitors and may be erased when the server restarts. "
    "For the full local experience, run OpenLab AI on your own machine with Ollama."
)


def create_app(ctx: AppContext) -> gr.Blocks:
    with gr.Blocks(title="OpenLab AI", theme=apple_theme(), css=APPLE_CSS) as demo:
        gr.HTML(HERO_HTML)
        if ctx.settings.is_hosted:
            gr.Markdown(HOSTED_NOTICE, elem_classes=["openlab-notice"])
        with gr.Accordion("Providers & availability", open=False, elem_classes=["openlab-card"]):
            status = gr.Markdown()

        # Each module returns the model dropdowns it created, with the default
        # index each should select, so all of them can be refreshed on page load.
        dropdowns: list[tuple[gr.Dropdown, int]] = []
        with gr.Tabs():
            with gr.Tab("Chat"):
                dropdowns += chat.build(ctx)
            with gr.Tab("Model Explorer"):
                model_explorer.build(ctx)
            with gr.Tab("Prompt Lab"):
                dropdowns += prompt_lab.build(ctx)
            with gr.Tab("Model Arena"):
                dropdowns += model_arena.build(ctx)
            with gr.Tab("Analytics") as analytics_tab:
                analytics.build(ctx, analytics_tab)

        components = [dropdown for dropdown, _ in dropdowns]
        indexes = [index for _, index in dropdowns]

        def on_page_load(*current):
            """Re-probe the providers once (e.g. Ollama started after the app) and refresh every dropdown."""
            updates = [
                dropdown_update(ctx, value, index, force=position == 0)
                for position, (value, index) in enumerate(zip(current, indexes))
            ]
            return (ctx.registry.status_markdown(), *updates)

        demo.load(on_page_load, components, [status, *components])
    return demo


def main() -> None:
    configure_logging()
    settings = load_settings()
    settings.export_dir.mkdir(parents=True, exist_ok=True)
    demo = create_app(build_context(settings))
    demo.queue(default_concurrency_limit=2)
    demo.launch(
        server_name=settings.host,
        server_port=settings.port,
        allowed_paths=[str(settings.export_dir)],
    )


if __name__ == "__main__":
    main()

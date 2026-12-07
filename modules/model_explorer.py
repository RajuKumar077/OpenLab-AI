"""Model Explorer tab: search the Hugging Face Hub and explain what each model can be used for."""

import gradio as gr
import pandas as pd

from core.context import AppContext
from core.model_metadata import HubModelDetails
from modules.common import warn
from utils.error_handler import OpenLabError

TASKS = [
    ("Any task", ""),
    ("Text generation", "text-generation"),
    ("Text-to-text generation", "text2text-generation"),
    ("Image-text-to-text", "image-text-to-text"),
    ("Summarization", "summarization"),
    ("Question answering", "question-answering"),
    ("Translation", "translation"),
    ("Text classification", "text-classification"),
    ("Feature extraction (embeddings)", "feature-extraction"),
]
SORTS = [
    ("Most downloads", "downloads"),
    ("Most likes", "likes"),
    ("Recently updated", "last_modified"),
]
RESULT_COLUMNS = ["Model", "Task", "Downloads", "Likes", "License", "Library", "GGUF", "Gated"]


def _parameter_text(parameters: int | None) -> str:
    if not parameters:
        return "not reported"
    return f"{parameters / 1e9:.2f} B" if parameters >= 1e9 else f"{parameters / 1e6:.0f} M"


def describe_model(details: HubModelDetails) -> str:
    """Markdown that keeps 'the model exists' separate from 'the model can be run'."""
    if details.inference_providers:
        hosted = (
            f"✅ Served by Hugging Face Inference Providers: {', '.join(details.inference_providers)}. "
            "Usable in OpenLab's hosted mode with `HF_TOKEN`, within your free quota."
        )
    else:
        hosted = "❌ No Hugging Face inference provider currently serves this model, so hosted mode cannot run it."

    if details.is_gguf:
        local = (
            "✅ GGUF format. Run it locally with Ollama:\n\n"
            f"  `ollama pull hf.co/{details.repo_id}`\n\n"
            "  Then press **Refresh models** in the Chat tab; it appears as a custom model."
        )
    else:
        local = (
            "⚠️ Not published as GGUF, so Ollama cannot pull it directly. Look for a GGUF conversion "
            "(tick *GGUF only* when searching) or the same model in the Ollama library."
        )

    license_text = details.license or "not declared (check the model card)"
    gated = "Yes, accept the license on the model page before using it." if details.gated else "No"
    return "\n".join([
        f"## [{details.repo_id}]({details.url})",
        "",
        "### Availability on the Hub",
        f"- **Task:** {details.task or 'not specified'}",
        f"- **License:** {license_text}",
        f"- **Gated:** {gated}",
        f"- **Library:** {details.library or 'not specified'}",
        f"- **Parameters:** {_parameter_text(details.parameters)}",
        f"- **Downloads:** {details.downloads:,} · **Likes:** {details.likes:,}",
        f"- **Last updated:** {details.last_modified}",
        "",
        "### Can I run it?",
        f"- **Hosted inference:** {hosted}",
        f"- **Local (Ollama):** {local}",
    ])


def build(ctx: AppContext) -> None:
    gr.Markdown(
        "Search the Hugging Face Hub. A model being **listed** does not mean it can be **run**: "
        "the details panel shows which inference options exist.",
        elem_classes=["openlab-tab-intro"],
    )
    with gr.Accordion("OpenLab curated models", open=False, elem_classes=["openlab-card"]):
        curated = gr.Dataframe(value=ctx.registry.curated_table(), interactive=False, wrap=True)
        refresh_curated = gr.Button("Refresh availability", size="sm")
    with gr.Column(elem_classes=["openlab-card"]):
        with gr.Row():
            query = gr.Textbox(label="Search", placeholder="e.g. qwen, mistral, gemma", scale=3)
            task = gr.Dropdown(TASKS, value="text-generation", label="Task", scale=2)
            sort = gr.Dropdown(SORTS, value="downloads", label="Sort by", scale=2)
        with gr.Row():
            limit = gr.Slider(5, 50, value=20, step=5, label="Results")
            gguf_only = gr.Checkbox(label="GGUF only (runnable in Ollama)")
            search_button = gr.Button("Search", variant="primary")
    results = gr.Dataframe(
        headers=RESULT_COLUMNS, interactive=False, wrap=True, label="Results (click a row to select it)"
    )
    with gr.Column(elem_classes=["openlab-card"]):
        with gr.Row():
            repo_id = gr.Textbox(label="Model id", placeholder="owner/name", scale=4)
            details_button = gr.Button("Show details", scale=1, variant="primary")
        details = gr.Markdown()
        with gr.Accordion("Model card excerpt", open=False):
            card = gr.Markdown()

    def search(query_text, task_value, sort_value, limit_value, gguf_value):
        try:
            models = ctx.catalog.search(query_text or "", task_value, sort_value, int(limit_value), bool(gguf_value))
        except OpenLabError as exc:
            warn(exc)
            return gr.update()
        if not models:
            warn("No models matched. Try a broader search or a different task.")
        rows = [
            {
                "Model": model.repo_id,
                "Task": model.task or "—",
                "Downloads": model.downloads,
                "Likes": model.likes,
                "License": model.license or "—",
                "Library": model.library or "—",
                "GGUF": "Yes" if model.is_gguf else "No",
                "Gated": "Yes" if model.gated else "No",
            }
            for model in models
        ]
        return pd.DataFrame(rows, columns=RESULT_COLUMNS)

    def pick(table, event: gr.SelectData):
        row = event.index[0]
        if table is None or row >= len(table):
            return gr.update()
        return str(table.iloc[row, 0])

    def show(repo_value):
        try:
            model_details = ctx.catalog.details(repo_value)
        except OpenLabError as exc:
            warn(exc)
            return "", ""
        return describe_model(model_details), model_details.card_excerpt

    def refresh_table():
        ctx.registry.snapshot(force=True)
        return ctx.registry.curated_table()

    refresh_curated.click(refresh_table, None, curated)
    search_inputs = [query, task, sort, limit, gguf_only]
    search_button.click(search, search_inputs, results)
    query.submit(search, search_inputs, results)
    results.select(pick, results, repo_id)
    details_button.click(show, repo_id, [details, card])
    repo_id.submit(show, repo_id, [details, card])

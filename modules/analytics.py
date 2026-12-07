"""Analytics tab: model summaries, experiment history and CSV/JSON export."""

import gradio as gr
import pandas as pd

from core.context import AppContext
from evaluation.metrics import model_summary
from modules.common import warn
from utils.error_handler import OpenLabError
from utils.helpers import export_dataframe, truncate

KINDS = [("All experiments", ""), ("Chat", "chat"), ("Prompt Lab", "lab"), ("Arena", "arena")]
HISTORY_COLUMNS = [
    "id", "created_at", "kind", "provider", "model_id", "temperature", "top_p",
    "latency_s", "completion_tokens", "rating", "verdict", "user_prompt",
]


def _history_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Newest first, with the long prompt text shortened for display."""
    view = frame.sort_values("id", ascending=False)[HISTORY_COLUMNS].head(200).copy()
    if view.empty:
        return view
    view["user_prompt"] = view["user_prompt"].map(lambda text: truncate(text.replace("\n", " "), 80))
    return view.round({"latency_s": 2})


def build(ctx: AppContext, tab: gr.Tab) -> None:
    """Create the tab contents; the tables reload each time the tab is opened."""
    gr.Markdown(
        "Everything you run is stored locally in SQLite. Use this tab to compare models and export data.",
        elem_classes=["openlab-tab-intro"],
    )
    with gr.Row(elem_classes=["openlab-card"]):
        kind = gr.Dropdown(KINDS, value="", label="Show", scale=2)
        refresh = gr.Button("Refresh", scale=1)
    stats = gr.Markdown()
    with gr.Column(elem_classes=["openlab-card"]):
        gr.Markdown("### Model performance")
        summary_table = gr.Dataframe(interactive=False, wrap=True)
        latency_plot = gr.BarPlot(x="Model", y="Avg latency (s)", title="Average latency by model (lower is faster)")
    with gr.Column(elem_classes=["openlab-card"]):
        gr.Markdown("### History (latest 200)")
        history_table = gr.Dataframe(interactive=False, wrap=True)
        with gr.Row():
            export_csv = gr.Button("Export CSV")
            export_json = gr.Button("Export JSON")
        export_file = gr.File(label="Download", visible=False)

    def load(kind_value):
        try:
            frame = ctx.repository.to_dataframe(kind_value or None)
        except OpenLabError as exc:
            warn(exc)
            return "", gr.update(), gr.update(), gr.update()
        if frame.empty:
            empty = pd.DataFrame(columns=["Model", "Avg latency (s)"])
            return "No experiments yet. Run something in Chat, Prompt Lab or Arena.", model_summary(frame), empty, _history_view(frame)
        summary = model_summary(frame)
        rated = int(frame["rating"].notna().sum())
        judged = int(frame["verdict"].notna().sum() // 2)
        text = (
            f"**{len(frame)}** runs · **{frame['model_id'].nunique()}** models · "
            f"**{rated}** rated · **{judged}** arena verdicts"
        )
        return text, summary, summary, _history_view(frame)

    def export(kind_value, file_format):
        try:
            frame = ctx.repository.to_dataframe(kind_value or None)
            path = export_dataframe(frame, file_format, ctx.settings.export_dir)
        except (OpenLabError, OSError) as exc:
            warn(exc)
            return gr.update(value=None, visible=False)
        return gr.update(value=str(path), visible=True)

    outputs = [stats, summary_table, latency_plot, history_table]
    tab.select(load, kind, outputs)
    refresh.click(load, kind, outputs)
    kind.change(load, kind, outputs)
    export_csv.click(lambda value: export(value, "csv"), kind, export_file)
    export_json.click(lambda value: export(value, "json"), kind, export_file)

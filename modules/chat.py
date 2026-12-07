"""Chat Playground tab: multi-turn chat with streaming, reset and export."""

import gradio as gr

from core.context import AppContext
from core.prompt_manager import build_messages
from database.models import NewExperiment
from modules.common import dropdown_update, generation_controls, model_dropdown, warn
from utils.error_handler import OpenLabError, ValidationError
from utils.helpers import export_conversation, format_metrics, strip_thinking
from utils.validators import build_params, validate_prompt, validate_system_prompt

DEFAULT_SYSTEM_PROMPT = "You are a helpful, accurate assistant."


def build(ctx: AppContext) -> list[tuple[gr.Dropdown, int]]:
    """Create the tab contents. Returns (dropdown, default index) pairs for the load-time refresh."""
    gr.Markdown("Chat with a model. History is kept for this session; export it any time.", elem_classes=["openlab-tab-intro"])
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=300, elem_classes=["openlab-card"]):
            model = model_dropdown(ctx, "Model")
            refresh = gr.Button("Refresh models", size="sm")
            system_prompt = gr.Textbox(label="System prompt", value=DEFAULT_SYSTEM_PROMPT, lines=4)
            with gr.Accordion("Generation settings", open=False):
                temperature, top_p, max_tokens = generation_controls()
        with gr.Column(scale=3, elem_classes=["openlab-card"]):
            chatbot = gr.Chatbot(type="messages", label="Conversation", height=480, show_copy_button=True)
            metrics = gr.Markdown()
            message = gr.Textbox(
                show_label=False,
                placeholder="Type a message. Enter sends, Shift+Enter adds a new line.",
                lines=1,
                max_lines=8,
            )
            with gr.Row():
                send_button = gr.Button("Send", variant="primary")
                clear_button = gr.Button("Clear")
                export_button = gr.Button("Export JSON")
            exported = gr.File(label="Exported conversation", visible=False)

    def send(user_message, history, system, model_key, temperature_value, top_p_value, max_tokens_value):
        history = list(history or [])
        try:
            user_text = validate_prompt(user_message, "Message")
            system_text = validate_system_prompt(system)
            params = build_params(temperature_value, top_p_value, max_tokens_value)
            messages = build_messages(system_text, history, user_text)

            pending = history + [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": "…"},
            ]
            yield pending, "", ""

            shown = ""
            result = None
            for event in ctx.router.stream(model_key, messages, params):
                if event.delta:
                    shown += event.delta
                    visible = strip_thinking(shown).strip() or "…"
                    pending[-1] = {"role": "assistant", "content": visible}
                    yield pending, "", ""
                elif event.result is not None:
                    result = event.result
        except OpenLabError as exc:
            warn(exc)
            # Drop the unanswered turn and give the user's text back so nothing is lost.
            yield history, user_message, ""
            return

        if result is None:
            return
        pending[-1] = {"role": "assistant", "content": result.text}
        ctx.record(NewExperiment.from_result("chat", result, system_text, user_text, params))
        yield pending, "", format_metrics(result)

    def clear():
        return [], "", "", gr.update(value=None, visible=False)

    def export(history, system, model_key):
        try:
            if not history:
                raise ValidationError("There is no conversation to export yet.")
            path = export_conversation(history, system, model_key, ctx.settings.export_dir)
        except (OpenLabError, OSError) as exc:
            warn(exc)
            return gr.update(value=None, visible=False)
        return gr.update(value=str(path), visible=True)

    chat_inputs = [message, chatbot, system_prompt, model, temperature, top_p, max_tokens]
    chat_outputs = [chatbot, message, metrics]
    message.submit(send, chat_inputs, chat_outputs)
    send_button.click(send, chat_inputs, chat_outputs)
    clear_button.click(clear, None, [chatbot, message, metrics, exported])
    export_button.click(export, [chatbot, system_prompt, model], exported)
    refresh.click(lambda current: dropdown_update(ctx, current), model, model)

    return [(model, 0)]

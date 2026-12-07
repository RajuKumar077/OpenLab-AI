"""Prompt Laboratory tab: edit prompts, tune sampling, sweep temperature, save and replay runs."""

import uuid

import gradio as gr

from core.context import AppContext
from core.model_metadata import GenerationResult, GenerationParams
from core.prompt_manager import build_messages, get_template, template_names
from database.models import NewExperiment
from modules.common import dropdown_with, generation_controls, model_dropdown, warn
from utils.error_handler import OpenLabError, StorageError
from utils.helpers import format_metrics, strip_thinking, truncate
from utils.validators import build_params, parse_temperature_list, validate_prompt, validate_system_prompt


def _saved_choices(ctx: AppContext) -> list[tuple[str, str]]:
    try:
        rows = ctx.repository.list_recent("lab", limit=50)
    except StorageError:
        return []
    return [
        (
            f"#{row['id']} · {row['model_id']} · temp {row['temperature']:g} · "
            f"{truncate(row['user_prompt'].replace(chr(10), ' '), 40)}",
            str(row["id"]),
        )
        for row in rows
    ]


def _format_run(result: GenerationResult, params: GenerationParams) -> str:
    return (
        f"{result.text}\n\n---\n*{format_metrics(result)} · "
        f"temperature {params.temperature:g} · top-p {params.top_p:g}*"
    )


def build(ctx: AppContext) -> list[tuple[gr.Dropdown, int]]:
    gr.Markdown(
        "Write prompts, change sampling settings and see how the output changes. "
        "Every run is saved automatically so you can replay it later.",
        elem_classes=["openlab-tab-intro"],
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=320, elem_classes=["openlab-card"]):
            model = model_dropdown(ctx, "Model")
            template = gr.Dropdown(template_names(), value=None, label="Prompt template")
            temperature, top_p, max_tokens = generation_controls()
            with gr.Accordion("Temperature sweep", open=False):
                sweep_values = gr.Textbox(
                    label="Temperatures", value="0.2, 0.7, 1.2",
                    info="Comma-separated, up to 6. Uses the prompt, top-p and max tokens set here.",
                )
                sweep_button = gr.Button("Run sweep")
            with gr.Accordion("Saved experiments", open=False):
                saved = gr.Dropdown(_saved_choices(ctx), value=None, label="Replay a saved experiment")
                with gr.Row():
                    replay_button = gr.Button("Load into editor")
                    refresh_saved = gr.Button("Refresh list")
        with gr.Column(scale=2, elem_classes=["openlab-card"]):
            system_prompt = gr.Textbox(label="System prompt", lines=4)
            user_prompt = gr.Textbox(label="User prompt", lines=6)
            run_button = gr.Button("Run", variant="primary")
            output = gr.Markdown()

    def saved_update():
        return gr.update(choices=_saved_choices(ctx))

    def load_template(name):
        chosen = get_template(name)
        if chosen is None:
            return gr.update(), gr.update()
        return chosen.system, chosen.user

    def run(model_key, system, user, temperature_value, top_p_value, max_tokens_value):
        try:
            user_text = validate_prompt(user, "User prompt")
            system_text = validate_system_prompt(system)
            params = build_params(temperature_value, top_p_value, max_tokens_value)
            messages = build_messages(system_text, None, user_text)
            shown = ""
            result = None
            for event in ctx.router.stream(model_key, messages, params):
                if event.delta:
                    shown += event.delta
                    yield strip_thinking(shown).strip() or "…", gr.update()
                elif event.result is not None:
                    result = event.result
        except OpenLabError as exc:
            warn(exc)
            yield f"⚠️ {exc}", gr.update()
            return
        if result is None:
            return
        ctx.record(NewExperiment.from_result("lab", result, system_text, user_text, params))
        yield _format_run(result, params), saved_update()

    def sweep(model_key, system, user, temperatures_text, top_p_value, max_tokens_value):
        sections: list[str] = []
        heading = ""
        try:
            user_text = validate_prompt(user, "User prompt")
            system_text = validate_system_prompt(system)
            temperatures = parse_temperature_list(temperatures_text)
            all_params = [build_params(value, top_p_value, max_tokens_value) for value in temperatures]
            messages = build_messages(system_text, None, user_text)
            group_id = uuid.uuid4().hex
            for params in all_params:
                heading = f"### Temperature {params.temperature:g}"
                sections.append(f"{heading}\n\n*Running…*")
                yield "\n\n---\n\n".join(sections), gr.update()
                result = ctx.router.generate(model_key, messages, params)
                ctx.record(NewExperiment.from_result(
                    "lab", result, system_text, user_text, params,
                    group_id=group_id, label=f"temp={params.temperature:g}",
                ))
                sections[-1] = f"{heading}\n\n{result.text}\n\n*{format_metrics(result)}*"
                yield "\n\n---\n\n".join(sections), gr.update()
        except OpenLabError as exc:
            warn(exc)
            failure = f"⚠️ {exc}"
            if sections and sections[-1].endswith("*Running…*"):
                sections[-1] = f"{heading}\n\n{failure}"
            else:
                sections.append(failure)
            yield "\n\n---\n\n".join(sections), saved_update()
            return
        yield "\n\n---\n\n".join(sections), saved_update()

    def replay(selected):
        try:
            row = ctx.repository.get(int(selected)) if selected else None
        except (OpenLabError, ValueError) as exc:
            warn(exc)
            return (gr.update(),) * 7
        if row is None:
            warn("Select a saved experiment first.")
            return (gr.update(),) * 7
        previous = (
            f"**Replaying experiment #{row['id']}.** Original response:\n\n{row['response']}\n\n"
            "*Press Run to generate a new response with these settings.*"
        )
        return (
            row["system_prompt"],
            row["user_prompt"],
            row["temperature"],
            row["top_p"],
            row["max_tokens"],
            dropdown_with(ctx, f"{row['provider']}:{row['model_id']}"),
        ) + (previous,)

    single_inputs = [model, system_prompt, user_prompt, temperature, top_p, max_tokens]
    template.change(load_template, template, [system_prompt, user_prompt])
    run_button.click(run, single_inputs, [output, saved])
    sweep_button.click(
        sweep, [model, system_prompt, user_prompt, sweep_values, top_p, max_tokens], [output, saved]
    )
    replay_button.click(
        replay, saved, [system_prompt, user_prompt, temperature, top_p, max_tokens, model, output]
    )
    refresh_saved.click(saved_update, None, saved)

    return [(model, 0)]

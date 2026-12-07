"""Model Arena tab: same prompt to two models, side by side, with manual judging."""

import uuid

import gradio as gr

from core.context import AppContext
from core.model_metadata import GenerationResult
from core.prompt_manager import build_messages
from database.models import NewExperiment
from evaluation.comparison import describe_comparison
from modules.common import dropdown_update, generation_controls, model_dropdown, warn
from utils.error_handler import OpenLabError, ValidationError
from utils.helpers import format_metrics, strip_thinking
from utils.validators import build_params, validate_prompt, validate_system_prompt

VERDICT_CHOICES = [("A is better", "a"), ("B is better", "b"), ("Tie", "tie")]
RATINGS = [1, 2, 3, 4, 5]


def _verdicts(choice: str) -> tuple[str, str]:
    """Map the radio choice to (verdict for A, verdict for B)."""
    return {"a": ("win", "loss"), "b": ("loss", "win")}.get(choice, ("tie", "tie"))


def _shown(text: str) -> str:
    return strip_thinking(text).strip() or "…"


def _with_metrics(result: GenerationResult) -> str:
    return f"{result.text}\n\n---\n*{format_metrics(result)}*"


def build(ctx: AppContext) -> list[tuple[gr.Dropdown, int]]:
    gr.Markdown(
        "Send one prompt to two models and compare. Models run **one after the other** so each "
        "latency is measured without the other competing for your GPU.",
        elem_classes=["openlab-tab-intro"],
    )
    with gr.Row(elem_classes=["openlab-card"]):
        model_a = model_dropdown(ctx, "Model A", 0)
        model_b = model_dropdown(ctx, "Model B", 1)
        refresh = gr.Button("Refresh models", size="sm")
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=300, elem_classes=["openlab-card"]):
            system_prompt = gr.Textbox(label="System prompt (optional)", lines=3)
            with gr.Accordion("Generation settings", open=False):
                temperature, top_p, max_tokens = generation_controls()
        with gr.Column(scale=2, elem_classes=["openlab-card"]):
            user_prompt = gr.Textbox(label="Prompt", lines=5)
            run_button = gr.Button("Run comparison", variant="primary")
    with gr.Row():
        with gr.Column(elem_classes=["openlab-card"]):
            gr.Markdown("### Model A")
            output_a = gr.Markdown()
        with gr.Column(elem_classes=["openlab-card"]):
            gr.Markdown("### Model B")
            output_b = gr.Markdown()
    summary = gr.Markdown()

    with gr.Group(visible=False, elem_classes=["openlab-card"]) as judging:
        gr.Markdown("### Your verdict")
        verdict = gr.Radio(VERDICT_CHOICES, value="tie", label="Which response is better?")
        with gr.Row():
            rating_a = gr.Dropdown(RATINGS, value=None, label="Rate A (1-5, optional)")
            rating_b = gr.Dropdown(RATINGS, value=None, label="Rate B (1-5, optional)")
        save_button = gr.Button("Save verdict")
        saved_note = gr.Markdown()

    pair_ids = gr.State(None)  # (experiment id of A, experiment id of B) once a comparison is stored

    def run(model_key_a, model_key_b, system, user, temperature_value, top_p_value, max_tokens_value):
        waiting = "*Waiting…*"
        no_judging = gr.update(visible=False)
        try:
            if not model_key_a or not model_key_b:
                raise ValidationError("Select two models.")
            if model_key_a == model_key_b:
                raise ValidationError("Pick two different models to compare.")
            user_text = validate_prompt(user, "Prompt")
            system_text = validate_system_prompt(system)
            params = build_params(temperature_value, top_p_value, max_tokens_value)
            messages = build_messages(system_text, None, user_text)

            yield "*Running…*", waiting, "", no_judging, None, ""
            results: list[GenerationResult] = []
            for index, key in enumerate((model_key_a, model_key_b)):
                shown = ""
                for event in ctx.router.stream(key, messages, params):
                    if event.delta:
                        shown += event.delta
                        text = _shown(shown)
                        yield (text, waiting, "", no_judging, None, "") if index == 0 else (
                            _with_metrics(results[0]), text, "", no_judging, None, "")
                    elif event.result is not None:
                        results.append(event.result)
                if index == 0:
                    yield _with_metrics(results[0]), "*Running…*", "", no_judging, None, ""
        except OpenLabError as exc:
            warn(exc)
            yield f"⚠️ {exc}", "", "", no_judging, None, ""
            return

        result_a, result_b = results
        group_id = uuid.uuid4().hex
        ids = None
        try:
            ids = ctx.repository.save_many([
                NewExperiment.from_result("arena", result_a, system_text, user_text, params, group_id, "A"),
                NewExperiment.from_result("arena", result_b, system_text, user_text, params, group_id, "B"),
            ])
        except OpenLabError as exc:
            warn(f"Results are shown but could not be saved: {exc}")

        comparison = describe_comparison(
            result_a, result_b, ctx.registry.label_for(model_key_a), ctx.registry.label_for(model_key_b)
        )
        yield (
            _with_metrics(result_a), _with_metrics(result_b), comparison,
            gr.update(visible=ids is not None), tuple(ids) if ids else None, "",
        )

    def save_feedback(ids, choice, rating_value_a, rating_value_b):
        if not ids:
            warn("Run a comparison first.")
            return gr.update()
        verdict_a, verdict_b = _verdicts(choice)
        try:
            ctx.repository.save_arena_feedback(
                ids[0], ids[1], verdict_a, verdict_b,
                int(rating_value_a) if rating_value_a else None,
                int(rating_value_b) if rating_value_b else None,
            )
        except OpenLabError as exc:
            warn(exc)
            return gr.update()
        return "✅ Verdict saved. See the Analytics tab for win rates."

    run_button.click(
        run,
        [model_a, model_b, system_prompt, user_prompt, temperature, top_p, max_tokens],
        [output_a, output_b, summary, judging, pair_ids, saved_note],
    )
    save_button.click(save_feedback, [pair_ids, verdict, rating_a, rating_b], saved_note)
    refresh.click(
        lambda a, b: (dropdown_update(ctx, a, 0), dropdown_update(ctx, b, 1, force=False)),
        [model_a, model_b],
        [model_a, model_b],
    )

    return [(model_a, 0), (model_b, 1)]

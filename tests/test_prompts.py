import pytest

from core.prompt_manager import MAX_HISTORY_MESSAGES, TEMPLATES, build_messages, get_template, template_names
from utils.error_handler import ValidationError
from utils.helpers import strip_thinking, truncate
from utils.validators import (
    build_params,
    parse_temperature_list,
    validate_prompt,
    validate_system_prompt,
)


# ---- Prompt assembly --------------------------------------------------------

def test_build_messages_orders_system_history_and_user():
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
    ]
    messages = build_messages("Be brief.", history, "second")
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[-1]["content"] == "second"


def test_build_messages_skips_empty_system_prompt():
    assert build_messages("   ", None, "hi") == [{"role": "user", "content": "hi"}]


def test_build_messages_drops_ui_metadata_and_blank_turns():
    history = [
        {"role": "user", "content": "hello", "metadata": {"title": "x"}},
        {"role": "assistant", "content": "   "},
        {"role": "tool", "content": "ignored"},
    ]
    messages = build_messages("", history, "next")
    assert messages == [
        {"role": "user", "content": "hello"},
        {"role": "user", "content": "next"},
    ]


def test_build_messages_limits_history():
    history = [{"role": "user", "content": f"m{i}"} for i in range(MAX_HISTORY_MESSAGES + 10)]
    messages = build_messages("", history, "now")
    assert len(messages) == MAX_HISTORY_MESSAGES + 1
    assert messages[0]["content"] == "m10"


def test_templates_are_unique_and_complete():
    names = template_names()
    assert len(names) == len(set(names)) == len(TEMPLATES)
    for template in TEMPLATES:
        assert template.system and template.user


def test_get_template():
    assert get_template("Code reviewer").name == "Code reviewer"
    assert get_template("does not exist") is None
    assert get_template(None) is None


# ---- Validation -------------------------------------------------------------

def test_validate_prompt_trims_and_rejects_empty():
    assert validate_prompt("  hello  ") == "hello"
    with pytest.raises(ValidationError):
        validate_prompt("   ")
    with pytest.raises(ValidationError):
        validate_prompt(None)


def test_validate_prompt_rejects_oversized_input():
    with pytest.raises(ValidationError):
        validate_prompt("x" * 20_001)


def test_system_prompt_may_be_empty():
    assert validate_system_prompt(None) == ""
    assert validate_system_prompt("  rules ") == "rules"


def test_build_params_accepts_valid_values():
    params = build_params(0.5, 0.9, 256)
    assert (params.temperature, params.top_p, params.max_tokens) == (0.5, 0.9, 256)


@pytest.mark.parametrize(
    "temperature, top_p, max_tokens",
    [(-0.1, 0.9, 256), (2.5, 0.9, 256), (0.7, 0.0, 256), (0.7, 1.5, 256), (0.7, 0.9, 8), (0.7, 0.9, 99999)],
)
def test_build_params_rejects_out_of_range(temperature, top_p, max_tokens):
    with pytest.raises(ValidationError):
        build_params(temperature, top_p, max_tokens)


def test_build_params_rejects_non_numbers():
    with pytest.raises(ValidationError):
        build_params("hot", 0.9, 256)


def test_parse_temperature_list():
    assert parse_temperature_list("0.2, 0.7 , 1.2") == [0.2, 0.7, 1.2]
    assert parse_temperature_list("0.5,0.5,0.9") == [0.5, 0.9]  # duplicates removed


@pytest.mark.parametrize("bad", ["", "  ,  ", "abc", "0.5, x", "3.0", "0.1,0.2,0.3,0.4,0.5,0.6,0.7"])
def test_parse_temperature_list_rejects_bad_input(bad):
    with pytest.raises(ValidationError):
        parse_temperature_list(bad)


# ---- Text helpers -----------------------------------------------------------

def test_strip_thinking_removes_complete_and_unfinished_blocks():
    assert strip_thinking("<think>plan</think>Answer") == "Answer"
    assert strip_thinking("Start <think>never closed") == "Start "
    assert strip_thinking("no tags") == "no tags"


def test_truncate():
    assert truncate("short", 10) == "short"
    assert truncate("a" * 20, 10).endswith("…")
    assert len(truncate("a" * 20, 10)) == 10
    assert truncate(None, 5) == ""

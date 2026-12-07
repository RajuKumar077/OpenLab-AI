import pytest

from core.model_metadata import make_model_key, normalize_ollama_tag, parse_model_key
from core.model_registry import ModelRegistry
from tests.fakes import FakeProvider
from utils.error_handler import ValidationError


def make_registry(installed=frozenset(), available=True, with_hosted=False):
    providers = {"ollama": FakeProvider(installed=installed, available=available)}
    if with_hosted:
        providers["huggingface"] = FakeProvider(available=False)
    return ModelRegistry(providers)


def test_normalize_ollama_tag():
    assert normalize_ollama_tag("phi4-mini") == "phi4-mini:latest"
    assert normalize_ollama_tag("qwen3:4b") == "qwen3:4b"


def test_model_key_round_trip():
    key = make_model_key("ollama", "qwen3:4b")
    assert key == "ollama:qwen3:4b"
    assert parse_model_key(key) == ("ollama", "qwen3:4b")


@pytest.mark.parametrize("bad", [None, "", "nocolon", ":model", "provider:"])
def test_parse_model_key_rejects_bad_input(bad):
    with pytest.raises(ValidationError):
        parse_model_key(bad)


def test_installed_models_are_available_and_listed_first():
    registry = make_registry(installed=frozenset({"gemma3:1b", "qwen3:4b"}))
    options = registry.options()

    assert options[0].available
    available_keys = [option.key for option in options if option.available]
    assert "ollama:qwen3:4b" in available_keys
    assert "ollama:gemma3:1b" in available_keys
    # Every available model comes before every unavailable one.
    flags = [option.available for option in options]
    assert flags == sorted(flags, reverse=True)


def test_missing_models_are_labelled_not_installed():
    options = make_registry(installed=frozenset({"qwen3:4b"})).options()
    mistral = next(option for option in options if option.model_id == "mistral:7b")
    assert not mistral.available
    assert "not installed" in mistral.label


def test_offline_ollama_marks_everything_unavailable():
    registry = make_registry(available=False)
    assert all(not option.available for option in registry.options())
    assert registry.default_key() is None


def test_custom_ollama_models_are_included():
    options = make_registry(installed=frozenset({"my-model:7b"})).options()
    custom = next(option for option in options if option.model_id == "my-model:7b")
    assert custom.available
    assert "custom" in custom.label


def test_hosted_models_need_a_token():
    options = make_registry(with_hosted=True).options()
    hosted = [option for option in options if option.provider == "huggingface"]
    assert hosted
    assert all(not option.available and "token needed" in option.label for option in hosted)


def test_default_key_picks_nth_available_model():
    registry = make_registry(installed=frozenset({"qwen3:4b", "phi4-mini:latest"}))
    assert registry.default_key(0) == "ollama:qwen3:4b"
    assert registry.default_key(1) == "ollama:phi4-mini"
    assert registry.default_key(5) == "ollama:qwen3:4b"  # falls back to the first


def test_curated_table_reports_local_status():
    table = make_registry(installed=frozenset({"qwen3:4b"})).curated_table()
    row = table[table["Model"] == "Qwen3 4B"].iloc[0]
    assert row["Local (Ollama)"] == "Installed"
    other = table[table["Model"] == "Mistral 7B Instruct"].iloc[0]
    assert other["Local (Ollama)"] == "Not installed"

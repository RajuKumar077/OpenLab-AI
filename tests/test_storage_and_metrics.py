import json

import pandas as pd
import pytest

from core.model_metadata import GenerationResult
from database.experiment_repository import ExperimentRepository
from database.models import NewExperiment
from evaluation.comparison import describe_comparison
from evaluation.metrics import model_summary, response_stats, tokens_per_second
from utils.error_handler import ValidationError
from utils.helpers import export_dataframe


def make_experiment(model="qwen3:4b", latency=2.0, tokens=100, kind="arena", group="g1", label="A"):
    return NewExperiment(
        kind=kind, provider="ollama", model_id=model, system_prompt="", user_prompt="hi",
        response="hello there", temperature=0.7, top_p=0.9, max_tokens=512, latency_s=latency,
        prompt_tokens=10, completion_tokens=tokens, group_id=group, label=label,
    )


@pytest.fixture
def repo(tmp_path):
    return ExperimentRepository(tmp_path / "test.db")


# ---- Repository -------------------------------------------------------------

def test_save_and_get_round_trip(repo):
    experiment_id = repo.save(make_experiment(kind="chat"))
    row = repo.get(experiment_id)
    assert row["model_id"] == "qwen3:4b"
    assert row["kind"] == "chat"
    assert row["rating"] is None and row["verdict"] is None


def test_get_unknown_id_returns_none(repo):
    assert repo.get(999) is None


def test_list_recent_filters_and_orders_newest_first(repo):
    repo.save(make_experiment(kind="chat"))
    second = repo.save(make_experiment(kind="lab"))
    repo.save(make_experiment(kind="lab"))
    rows = repo.list_recent("lab")
    assert len(rows) == 2
    assert rows[0]["id"] > rows[1]["id"] == second


def test_unknown_kind_is_rejected(repo):
    with pytest.raises(ValidationError):
        repo.list_recent("bogus")


def test_set_rating_validates(repo):
    experiment_id = repo.save(make_experiment())
    repo.set_rating(experiment_id, 4)
    assert repo.get(experiment_id)["rating"] == 4
    with pytest.raises(ValidationError):
        repo.set_rating(experiment_id, 9)
    with pytest.raises(ValidationError):
        repo.set_rating(12345, 3)


def test_arena_feedback_stores_verdicts_and_ratings(repo):
    id_a, id_b = repo.save_many([make_experiment(model="a"), make_experiment(model="b", label="B")])
    repo.save_arena_feedback(id_a, id_b, "win", "loss", 5, None)
    assert repo.get(id_a)["verdict"] == "win" and repo.get(id_a)["rating"] == 5
    assert repo.get(id_b)["verdict"] == "loss" and repo.get(id_b)["rating"] is None


def test_arena_feedback_rejects_bad_verdict(repo):
    id_a, id_b = repo.save_many([make_experiment(), make_experiment()])
    with pytest.raises(ValidationError):
        repo.save_arena_feedback(id_a, id_b, "champion", "loss", None, None)


def test_empty_dataframe_has_expected_columns(repo):
    frame = repo.to_dataframe()
    assert frame.empty
    assert {"id", "model_id", "latency_s", "rating", "verdict"} <= set(frame.columns)


# ---- Metrics ----------------------------------------------------------------

def test_tokens_per_second():
    assert tokens_per_second(2.0, 100) == 50.0
    assert tokens_per_second(2.0, None) is None
    assert tokens_per_second(0.0, 100) is None


def test_response_stats():
    stats = response_stats("one two\nthree")
    assert stats == {"words": 3, "characters": 13, "lines": 2}


def test_model_summary_computes_averages_and_win_rate(repo):
    id_a, id_b = repo.save_many([
        make_experiment(model="a", latency=2.0, tokens=100),
        make_experiment(model="b", latency=4.0, tokens=100, label="B"),
    ])
    repo.save_arena_feedback(id_a, id_b, "win", "loss", 5, 2)

    summary = model_summary(repo.to_dataframe()).set_index("Model")

    assert summary.loc["ollama:a", "Avg latency (s)"] == 2.0
    assert summary.loc["ollama:a", "Avg tokens/s"] == 50.0
    assert summary.loc["ollama:a", "Arena win rate (%)"] == 100.0
    assert summary.loc["ollama:b", "Arena win rate (%)"] == 0.0
    assert summary.loc["ollama:b", "Avg rating"] == 2.0


def test_model_summary_of_empty_frame_is_empty(repo):
    assert model_summary(repo.to_dataframe()).empty


def test_describe_comparison_names_the_faster_model():
    fast = GenerationResult("short answer", "ollama", "a", 1.0, 5, 50)
    slow = GenerationResult("a much longer answer here", "ollama", "b", 4.0, 5, 40)
    text = describe_comparison(fast, slow, "Model A", "Model B")
    assert "Faster:** Model A" in text
    assert "4.0× faster" in text


def test_describe_comparison_handles_missing_token_counts():
    a = GenerationResult("x", "ollama", "a", 1.0)
    b = GenerationResult("y", "ollama", "b", 2.0)
    assert "unavailable" in describe_comparison(a, b, "A", "B")


# ---- Export -----------------------------------------------------------------

def test_export_csv_and_json(tmp_path):
    frame = pd.DataFrame([{"model": "a", "latency_s": 1.5}, {"model": "b", "latency_s": 2.5}])

    csv_path = export_dataframe(frame, "csv", tmp_path)
    assert csv_path.suffix == ".csv"
    assert pd.read_csv(csv_path).shape == (2, 2)

    json_path = export_dataframe(frame, "json", tmp_path)
    assert json.loads(json_path.read_text(encoding="utf-8"))[1]["model"] == "b"


def test_export_rejects_empty_frame_and_unknown_format(tmp_path):
    with pytest.raises(ValidationError):
        export_dataframe(pd.DataFrame(), "csv", tmp_path)
    with pytest.raises(ValidationError):
        export_dataframe(pd.DataFrame([{"a": 1}]), "xml", tmp_path)

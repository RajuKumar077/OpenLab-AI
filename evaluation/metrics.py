"""Pure functions that turn stored experiments into performance numbers."""

import pandas as pd

VERDICT_SCORES = {"win": 1.0, "tie": 0.5, "loss": 0.0}

SUMMARY_COLUMNS = [
    "Model",
    "Runs",
    "Avg latency (s)",
    "Avg tokens/s",
    "Avg output tokens",
    "Avg rating",
    "Arena win rate (%)",
]


def tokens_per_second(latency_s: float, completion_tokens: int | None) -> float | None:
    if completion_tokens and latency_s > 0:
        return completion_tokens / latency_s
    return None


def response_stats(text: str) -> dict[str, int]:
    """Simple size measures of a response."""
    return {
        "words": len(text.split()),
        "characters": len(text),
        "lines": text.count("\n") + 1 if text else 0,
    }


def model_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-model averages. Arena win rate counts a tie as half a win."""
    if frame.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    data = frame.assign(
        Model=frame["provider"] + ":" + frame["model_id"],
        tokens_per_s=frame["completion_tokens"] / frame["latency_s"].where(frame["latency_s"] > 0),
        arena_score=frame["verdict"].map(VERDICT_SCORES),
    )
    summary = data.groupby("Model", as_index=False).agg(
        **{
            "Runs": ("id", "count"),
            "Avg latency (s)": ("latency_s", "mean"),
            "Avg tokens/s": ("tokens_per_s", "mean"),
            "Avg output tokens": ("completion_tokens", "mean"),
            "Avg rating": ("rating", "mean"),
            "Arena win rate (%)": ("arena_score", "mean"),
        }
    )
    summary["Arena win rate (%)"] = summary["Arena win rate (%)"] * 100
    return summary.round(2).sort_values("Runs", ascending=False).reset_index(drop=True)[SUMMARY_COLUMNS]

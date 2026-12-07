"""All reads and writes of experiment records. No SQL exists outside this file and db.py."""

from dataclasses import asdict
from pathlib import Path

import pandas as pd

from database.db import connect, init_db
from database.models import EXPERIMENT_KINDS, VERDICTS, NewExperiment
from utils.error_handler import ValidationError
from utils.helpers import utc_now_iso

_INSERT_COLUMNS = (
    "created_at", "kind", "group_id", "label", "provider", "model_id", "system_prompt",
    "user_prompt", "response", "temperature", "top_p", "max_tokens", "latency_s",
    "prompt_tokens", "completion_tokens",
)
_ALL_COLUMNS = ("id", *_INSERT_COLUMNS, "rating", "verdict")
_INSERT_SQL = (
    f"INSERT INTO experiments ({', '.join(_INSERT_COLUMNS)}) "
    f"VALUES ({', '.join(':' + column for column in _INSERT_COLUMNS)})"
)
_NUMERIC_COLUMNS = (
    "temperature", "top_p", "max_tokens", "latency_s", "prompt_tokens", "completion_tokens", "rating",
)


def _check_rating(rating: int | None) -> None:
    if rating is not None and not 1 <= rating <= 5:
        raise ValidationError("Rating must be between 1 and 5.")


def _check_kind(kind: str | None) -> None:
    if kind is not None and kind not in EXPERIMENT_KINDS:
        raise ValidationError(f"Unknown experiment type '{kind}'.")


class ExperimentRepository:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        init_db(db_path)

    def save(self, experiment: NewExperiment) -> int:
        return self.save_many([experiment])[0]

    def save_many(self, experiments: list[NewExperiment]) -> list[int]:
        """Insert several experiments in one transaction and return their ids."""
        ids: list[int] = []
        with connect(self._db_path) as connection:
            for experiment in experiments:
                values = {**asdict(experiment), "created_at": utc_now_iso()}
                cursor = connection.execute(_INSERT_SQL, values)
                ids.append(int(cursor.lastrowid))
        return ids

    def get(self, experiment_id: int) -> dict | None:
        with connect(self._db_path) as connection:
            row = connection.execute(
                "SELECT * FROM experiments WHERE id = ?", (experiment_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_recent(self, kind: str | None = None, limit: int = 50) -> list[dict]:
        _check_kind(kind)
        query = "SELECT * FROM experiments"
        params: list = []
        if kind:
            query += " WHERE kind = ?"
            params.append(kind)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with connect(self._db_path) as connection:
            return [dict(row) for row in connection.execute(query, params)]

    def set_rating(self, experiment_id: int, rating: int) -> None:
        _check_rating(rating)
        with connect(self._db_path) as connection:
            cursor = connection.execute(
                "UPDATE experiments SET rating = ? WHERE id = ?", (rating, experiment_id)
            )
            if cursor.rowcount == 0:
                raise ValidationError(f"Experiment #{experiment_id} does not exist.")

    def save_arena_feedback(
        self,
        id_a: int,
        id_b: int,
        verdict_a: str,
        verdict_b: str,
        rating_a: int | None,
        rating_b: int | None,
    ) -> None:
        """Store the verdict and optional ratings for both sides of one comparison."""
        for verdict in (verdict_a, verdict_b):
            if verdict not in VERDICTS:
                raise ValidationError(f"Invalid verdict '{verdict}'.")
        _check_rating(rating_a)
        _check_rating(rating_b)
        with connect(self._db_path) as connection:
            for experiment_id, verdict, rating in (
                (id_a, verdict_a, rating_a),
                (id_b, verdict_b, rating_b),
            ):
                connection.execute(
                    "UPDATE experiments SET verdict = ?, rating = COALESCE(?, rating) WHERE id = ?",
                    (verdict, rating, experiment_id),
                )

    def to_dataframe(self, kind: str | None = None) -> pd.DataFrame:
        """All experiments (oldest first) with numeric columns converted for analysis."""
        _check_kind(kind)
        query = "SELECT * FROM experiments"
        params: list = []
        if kind:
            query += " WHERE kind = ?"
            params.append(kind)
        query += " ORDER BY id"
        with connect(self._db_path) as connection:
            rows = [dict(row) for row in connection.execute(query, params)]
        frame = pd.DataFrame(rows, columns=list(_ALL_COLUMNS))
        for column in _NUMERIC_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        return frame

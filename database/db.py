"""SQLite connection handling and schema creation."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from utils.error_handler import StorageError

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at        TEXT    NOT NULL,
    kind              TEXT    NOT NULL CHECK (kind IN ('chat', 'lab', 'arena')),
    group_id          TEXT,
    label             TEXT    NOT NULL DEFAULT '',
    provider          TEXT    NOT NULL,
    model_id          TEXT    NOT NULL,
    system_prompt     TEXT    NOT NULL DEFAULT '',
    user_prompt       TEXT    NOT NULL,
    response          TEXT    NOT NULL,
    temperature       REAL    NOT NULL,
    top_p             REAL    NOT NULL,
    max_tokens        INTEGER NOT NULL,
    latency_s         REAL    NOT NULL,
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    rating            INTEGER CHECK (rating BETWEEN 1 AND 5),
    verdict           TEXT    CHECK (verdict IN ('win', 'loss', 'tie'))
);
CREATE INDEX IF NOT EXISTS idx_experiments_kind  ON experiments (kind);
CREATE INDEX IF NOT EXISTS idx_experiments_group ON experiments (group_id);
"""


@contextmanager
def connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a short-lived connection; commit on success, roll back on failure.

    One connection per operation keeps this safe when Gradio calls handlers
    from several threads.
    """
    connection = None
    try:
        connection = sqlite3.connect(db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        yield connection
        connection.commit()
    except sqlite3.Error as exc:
        if connection is not None:
            connection.rollback()
        raise StorageError(f"Database error: {exc}") from exc
    finally:
        if connection is not None:
            connection.close()


def init_db(db_path: Path) -> None:
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StorageError(f"Cannot create the data directory '{db_path.parent}': {exc}") from exc
    with connect(db_path) as connection:
        connection.executescript(SCHEMA)

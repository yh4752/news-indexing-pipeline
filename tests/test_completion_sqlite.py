import sqlite3
from pathlib import Path

import pytest

from news_rag_reconstruction.adapters.completion_sqlite import SqliteCompletionStore


def test_completion_is_durable_and_fingerprint_mismatch_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "completed.db"
    with SqliteCompletionStore(path, "fixture") as state:
        assert not state.has("a") and state.totals() == (0, 0)
        state.complete({"a": 2, "empty": 0})
        state.complete({"a": 2})
        assert state.totals() == (2, 2)
    with SqliteCompletionStore(path, "fixture") as state:
        assert state.has("a") and state.has("empty")
    with pytest.raises(ValueError, match="fingerprint"):
        SqliteCompletionStore(path, "different-model")
    with SqliteCompletionStore(path, "fixture") as state:
        assert state.totals() == (2, 2)


def test_batch_transaction_rolls_back_and_different_completion_counts_fail(tmp_path: Path) -> None:
    with SqliteCompletionStore(tmp_path / "completed.db", "fixture") as state:
        state.connection.execute(
            "CREATE TRIGGER reject_bad BEFORE INSERT ON completed "
            "WHEN NEW.article_id = 'bad' BEGIN SELECT RAISE(ABORT, 'fixture'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            state.complete({"a": 1, "bad": 2})
        assert state.totals() == (0, 0)
        state.complete({"a": 1})
        with pytest.raises(ValueError, match="count"):
            state.complete({"b": 2, "a": 3})
        assert not state.has("b") and state.totals() == (1, 1)


@pytest.mark.parametrize("counts", [{"": 1}, {"a": -1}, {"a": True}])
def test_bad_completion_values_are_rejected_without_changes(
    tmp_path: Path, counts: dict[str, int]
) -> None:
    with SqliteCompletionStore(tmp_path / "completed.db", "fixture") as state:
        with pytest.raises(ValueError):
            state.complete(counts)
        assert state.totals() == (0, 0)

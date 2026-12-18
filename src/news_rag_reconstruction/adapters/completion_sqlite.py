"""RECONSTRUCTED durable completed-ID ledger, not the historical watermark store."""

import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

from news_rag_reconstruction.search_models import required_text


class SqliteCompletionStore:
    def __init__(self, path: Path, fingerprint: str) -> None:
        required_text(fingerprint, "fingerprint")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=30)
        try:
            self.connection.execute("PRAGMA synchronous=FULL")
            with self.connection:
                self.connection.execute(
                    "CREATE TABLE IF NOT EXISTS metadata "
                    "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )
                self.connection.execute(
                    "CREATE TABLE IF NOT EXISTS completed "
                    "(article_id TEXT PRIMARY KEY, "
                    "points INTEGER NOT NULL CHECK(points >= 0), "
                    "completed_at TEXT NOT NULL)"
                )
                row = self.connection.execute(
                    "SELECT value FROM metadata WHERE key='fingerprint'"
                ).fetchone()
                if row is not None and row[0] != fingerprint:
                    raise ValueError("completion fingerprint mismatch; use new state and targets")
                self.connection.execute(
                    "INSERT OR IGNORE INTO metadata VALUES ('fingerprint', ?)", (fingerprint,)
                )
        except BaseException:
            self.connection.close()
            raise

    def has(self, article_id: str) -> bool:
        return (
            self.connection.execute(
                "SELECT 1 FROM completed WHERE article_id=?", (article_id,)
            ).fetchone()
            is not None
        )

    def complete(self, counts: Mapping[str, int]) -> None:
        for article_id, count in counts.items():
            required_text(article_id, "article_id")
            if type(count) is not int or count < 0:
                raise ValueError("completion point count must be a nonnegative integer")
        with self.connection:
            for article_id, count in counts.items():
                row = self.connection.execute(
                    "SELECT points FROM completed WHERE article_id=?", (article_id,)
                ).fetchone()
                if row is not None and row[0] != count:
                    raise ValueError("completed point count changed")
                self.connection.execute(
                    "INSERT OR IGNORE INTO completed VALUES (?, ?, ?)",
                    (article_id, count, datetime.now(UTC).isoformat()),
                )

    def totals(self) -> tuple[int, int]:
        row = self.connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(points),0) FROM completed"
        ).fetchone()
        return int(row[0]), int(row[1])

    def __enter__(self) -> "SqliteCompletionStore":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.connection.close()

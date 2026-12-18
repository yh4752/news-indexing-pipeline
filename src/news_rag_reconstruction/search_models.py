"""RECONSTRUCTED search contracts, not historical DTOs or ranking settings."""

from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from typing import Literal

from news_rag_reconstruction.models import Article, PointId


def bounded_integer(value: int, name: str, upper: int | None = None) -> None:
    if type(value) is not int or value < 1 or (upper is not None and value > upper):
        raise ValueError(f"{name} must be a positive integer within its limit")


def required_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def aware_datetime(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("date must be a timezone-aware datetime")
    return value.astimezone(UTC)


def finite_score(value: object) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value):
        raise ValueError("score must be finite")
    return float(value)


def parse_published_at(value: object) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("published_at must be an ISO datetime string or null")
    return aware_datetime(datetime.fromisoformat(value))


@dataclass(frozen=True, slots=True)
class DateRange:
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", aware_datetime(self.start))
        object.__setattr__(self, "end", aware_datetime(self.end))
        if self.start >= self.end:
            raise ValueError("date start must precede end")

    def contains(self, value: datetime | None) -> bool:
        return value is not None and self.start <= aware_datetime(value) < self.end


@dataclass(frozen=True, slots=True)
class SearchRequest:
    query: str
    top_k: int
    date_range: DateRange | None = None

    def __post_init__(self) -> None:
        required_text(self.query, "query")
        query = self.query.strip()
        if len(query) > 4096:
            raise ValueError("query exceeds 4096 characters")
        object.__setattr__(self, "query", query)
        bounded_integer(self.top_k, "top_k", 100)
        if self.date_range is not None and not isinstance(self.date_range, DateRange):
            raise ValueError("date_range must be a DateRange or null")


@dataclass(frozen=True, slots=True)
class SearchOptions:
    bm25_limit: int
    dense_limit: int
    rrf_constant: int
    dimension: int

    def __post_init__(self) -> None:
        bounded_integer(self.bm25_limit, "bm25_limit", 200)
        bounded_integer(self.dense_limit, "dense_limit", 1000)
        bounded_integer(self.rrf_constant, "rrf_constant")
        bounded_integer(self.dimension, "dimension")


@dataclass(frozen=True, slots=True)
class Bm25Hit:
    article_id: str
    score: float

    def __post_init__(self) -> None:
        required_text(self.article_id, "article_id")
        finite_score(self.score)


@dataclass(frozen=True, slots=True)
class DenseHit:
    point_id: PointId
    article_id: str
    chunk_index: int
    text: str
    published_at: datetime | None
    score: float

    def __post_init__(self) -> None:
        if isinstance(self.point_id, str):
            required_text(self.point_id, "point_id")
        elif type(self.point_id) is not int or not 0 <= self.point_id < 2**64:
            raise ValueError("point_id must be a nonempty string or unsigned integer")
        required_text(self.article_id, "article_id")
        required_text(self.text, "text")
        if type(self.chunk_index) is not int or self.chunk_index < 0:
            raise ValueError("chunk_index must be a nonnegative integer")
        finite_score(self.score)
        if self.published_at is not None:
            object.__setattr__(self, "published_at", aware_datetime(self.published_at))


@dataclass(frozen=True, slots=True)
class FusedHit:
    article_id: str
    score: float
    bm25_rank: int | None
    dense_rank: int | None
    bm25_score: float | None
    dense_score: float | None
    evidence: DenseHit | None


@dataclass(frozen=True, slots=True)
class SearchArticle:
    article: Article
    ranking: FusedHit


@dataclass(frozen=True, slots=True)
class SearchResult:
    query: str
    date_range: DateRange | None
    articles: tuple[SearchArticle, ...]
    reconstruction_status: Literal["RECONSTRUCTED"] = "RECONSTRUCTED"

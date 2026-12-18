"""RECONSTRUCTED article-level title/content RRF, prior to the existing BM25 fusion."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from math import isfinite

from news_rag_reconstruction.models import EmbeddingVector, PointId
from news_rag_reconstruction.search import DenseSearch
from news_rag_reconstruction.search_models import DateRange, DenseHit, bounded_integer


@dataclass(frozen=True, slots=True)
class NamedDenseOptions:
    title_weight: float = 1.0
    content_weight: float = 1.0
    rrf_constant: int = 60

    def __post_init__(self) -> None:
        bounded_integer(self.rrf_constant, "dense_rrf_constant")
        for weight in (self.title_weight, self.content_weight):
            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not isfinite(weight)
                or weight <= 0
            ):
                raise ValueError("named vector weights must be positive finite numbers")


def _representatives(hits: Sequence[DenseHit]) -> dict[str, DenseHit]:
    if len({hit.point_id for hit in hits}) != len(hits):
        raise ValueError("duplicate named dense point")
    representatives: dict[str, DenseHit] = {}
    for hit in sorted(hits, key=lambda h: (-h.score, h.article_id, h.chunk_index, str(h.point_id))):
        representatives.setdefault(hit.article_id, hit)
    return representatives


def fuse_named_articles(
    title: Sequence[DenseHit], content: Sequence[DenseHit], options: NamedDenseOptions
) -> tuple[DenseHit, ...]:
    """Each article receives one vote per named channel; raw scores remain channel-local."""
    points: dict[PointId, DenseHit] = {}
    article_dates: dict[str, datetime | None] = {}
    for hit in (*title, *content):
        previous = points.get(hit.point_id)
        if previous is not None and (
            previous.article_id,
            previous.chunk_index,
            previous.text,
            previous.published_at,
        ) != (hit.article_id, hit.chunk_index, hit.text, hit.published_at):
            raise ValueError("named point payload conflict")
        points[hit.point_id] = hit
        if hit.article_id in article_dates and article_dates[hit.article_id] != hit.published_at:
            raise ValueError("named article date conflict")
        article_dates[hit.article_id] = hit.published_at
    title_reps, content_reps = _representatives(title), _representatives(content)
    scores: dict[str, float] = {}
    for weight, representatives in (
        (options.title_weight, title_reps),
        (options.content_weight, content_reps),
    ):
        for rank, article_id in enumerate(representatives, 1):
            scores[article_id] = scores.get(article_id, 0.0) + weight / (
                options.rrf_constant + rank
            )
    combined = (
        replace(content_reps.get(article_id) or title_reps[article_id], score=score)
        for article_id, score in scores.items()
    )
    return tuple(sorted(combined, key=lambda h: (-h.score, h.article_id)))


@dataclass(frozen=True, slots=True)
class NamedDenseSearch:
    title: DenseSearch
    content: DenseSearch
    options: NamedDenseOptions

    def search(
        self, vector: EmbeddingVector, date_range: DateRange | None, limit: int
    ) -> tuple[DenseHit, ...]:
        bounded_integer(limit, "dense_limit", 1000)
        channels = []
        for channel in (self.title, self.content):
            hits = channel.search(vector, date_range, limit)
            if len(hits) > limit:
                raise ValueError("named backend exceeded candidate limit")
            if date_range is not None and any(
                not date_range.contains(hit.published_at) for hit in hits
            ):
                raise ValueError("named dense date violates requested range")
            channels.append(hits)
        return fuse_named_articles(channels[0], channels[1], self.options)[:limit]

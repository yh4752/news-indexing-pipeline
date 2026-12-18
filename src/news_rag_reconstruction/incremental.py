"""RECONSTRUCTED new-ID policy and success-after-readback completion contract."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from news_rag_reconstruction.models import Article
from news_rag_reconstruction.search_models import bounded_integer, required_text
from news_rag_reconstruction.storage import ArticleSink
from news_rag_reconstruction.v2_pipeline import NamedVectorPoint, V2IndexingPipeline


class IncrementalSource(Protocol):
    def iter_article_ids(self) -> Iterable[str]: ...
    def read_articles(self, ids: Sequence[str]) -> tuple[Article, ...]: ...


class CompletionStore(Protocol):
    def has(self, article_id: str) -> bool: ...
    def complete(self, counts: Mapping[str, int]) -> None: ...


class NamedPointSink(Protocol):
    def upsert_points(self, points: Sequence[NamedVectorPoint]) -> None: ...


@dataclass(frozen=True, slots=True)
class IncrementalResult:
    source_ids_scanned: int
    completed_skipped: int
    duplicate_ids_skipped: int
    batches_completed: int
    articles_written: int
    points_written: int
    embedding_texts: int


@dataclass(frozen=True, slots=True)
class V2IncrementalIndexer:
    source: IncrementalSource
    state: CompletionStore
    article_sink: ArticleSink
    point_sink: NamedPointSink
    pipeline: V2IndexingPipeline
    verify: Callable[[Sequence[Article], Sequence[NamedVectorPoint]], None]
    batch_size: int

    def __post_init__(self) -> None:
        bounded_integer(self.batch_size, "batch_size")

    def run(self) -> IncrementalResult:
        seen: set[str] = set()
        pending: list[str] = []
        scanned = skipped = duplicates = batches = written = points = embedded = 0

        def flush() -> None:
            nonlocal batches, written, points, embedded
            articles = self.source.read_articles(pending)
            by_id = {a.article_id: a for a in articles}
            if len(articles) != len(pending) or set(by_id) != set(pending):
                raise ValueError("new article set does not match pending IDs")
            ordered = tuple(by_id[i] for i in pending)
            built = {a.article_id: self.pipeline.build_points(a) for a in ordered}
            batch_points = tuple(point for group in built.values() for point in group)
            self.article_sink.write_articles(ordered)
            if batch_points:
                self.point_sink.upsert_points(batch_points)
            self.verify(ordered, batch_points)
            self.state.complete({article_id: len(group) for article_id, group in built.items()})
            batches += 1
            written += len(ordered)
            points += len(batch_points)
            embedded += sum(1 + len(group) for group in built.values() if group)
            pending.clear()

        iterator = iter(self.source.iter_article_ids())
        try:
            for article_id in iterator:
                required_text(article_id, "article_id")
                scanned += 1
                if article_id in seen:
                    duplicates += 1
                    continue
                seen.add(article_id)
                if self.state.has(article_id):
                    skipped += 1
                    continue
                pending.append(article_id)
                if len(pending) == self.batch_size:
                    flush()
            if pending:
                flush()
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()
        return IncrementalResult(scanned, skipped, duplicates, batches, written, points, embedded)

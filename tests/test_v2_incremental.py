from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock
from uuid import UUID

import pytest

from news_rag_reconstruction.chunking import CharacterChunker
from news_rag_reconstruction.embeddings import FixtureEmbeddingProvider
from news_rag_reconstruction.incremental import V2IncrementalIndexer
from news_rag_reconstruction.models import Article, EmbeddingVector
from news_rag_reconstruction.point_ids import UUID5PointIdStrategy
from news_rag_reconstruction.v2_pipeline import V2IndexingPipeline


def article(article_id: str = "a", content: str = "abcdefghij") -> Article:
    return Article(article_id, "Headline", content, "Fixture", datetime(2026, 1, 1, tzinfo=UTC))


def pipeline(provider: Mock | FixtureEmbeddingProvider | None = None) -> V2IndexingPipeline:
    return V2IndexingPipeline(
        CharacterChunker(6, 2),
        provider or FixtureEmbeddingProvider(2),
        UUID5PointIdStrategy(UUID("8376b2ad-ce40-4d72-944a-a4935af960f1")),
        2,
    )


def test_title_is_embedded_once_and_reused_on_every_chunk() -> None:
    embed = Mock(wraps=FixtureEmbeddingProvider(2))
    points = pipeline(embed).build_points(article())
    embed.embed_texts.assert_called_once_with(["Headline", "abcdef", "efghij"])
    assert len(points) == 2
    assert points[0].dense_title == points[1].dense_title
    assert points[0].dense_content != points[1].dense_content
    assert points[0].point_id != points[1].point_id
    assert points == pipeline().build_points(article())


def test_empty_body_creates_no_vectors_and_blank_title_for_body_is_rejected() -> None:
    embed = Mock()
    assert pipeline(embed).build_points(article(content="")) == ()
    embed.embed_texts.assert_not_called()
    with pytest.raises(ValueError, match="title"):
        pipeline(embed).build_points(replace(article(), title=" "))


@pytest.mark.parametrize(
    "vectors",
    [
        (),
        (EmbeddingVector((1.0, 0.0)),),
        (EmbeddingVector((1.0,)),) * 3,
        (EmbeddingVector((0.0, 0.0)),) * 3,
        (EmbeddingVector((float("nan"), 1.0)),) * 3,
    ],
)
def test_bad_embedding_never_becomes_named_points(vectors: tuple[EmbeddingVector, ...]) -> None:
    with pytest.raises(ValueError):
        pipeline(Mock(embed_texts=Mock(return_value=vectors))).build_points(article())


class Source:
    def __init__(self, articles: Sequence[Article], ids: Sequence[str] | None = None) -> None:
        self.articles = {a.article_id: a for a in articles}
        self.ids = ids if ids is not None else list(self.articles)
        self.reads: list[tuple[str, ...]] = []

    def iter_article_ids(self) -> Iterator[str]:
        yield from self.ids

    def read_articles(self, ids: Sequence[str]) -> tuple[Article, ...]:
        self.reads.append(tuple(ids))
        return tuple(self.articles[i] for i in reversed(ids))


class Store:
    def __init__(self) -> None:
        self.ids: dict[str, int] = {}

    def has(self, article_id: str) -> bool:
        return article_id in self.ids

    def complete(self, counts: Mapping[str, int]) -> None:
        self.ids.update(counts)


def job(
    source: Source, store: Store, fault: str | None = None
) -> tuple[V2IncrementalIndexer, Mock, Mock, Mock]:
    es = Mock()
    qd = Mock()
    verify = Mock()
    if fault == "es":
        es.write_articles.side_effect = RuntimeError("ES")
    if fault == "qdrant":
        qd.upsert_points.side_effect = RuntimeError("Qdrant")
    if fault == "verify":
        verify.side_effect = RuntimeError("verify")
    return V2IncrementalIndexer(source, store, es, qd, pipeline(), verify, 1), es, qd, verify


def test_same_date_duplicates_and_old_publication_arrival_are_new_by_id() -> None:
    store = Store()
    first = Source((article(),), ["a", "a"])
    result, _, _, _ = job(first, store)
    assert result.run().articles_written == 1
    assert first.reads == [("a",)]
    old = replace(article("late"), published_at=datetime(2020, 1, 1, tzinfo=UTC))
    second = Source((article(), old, article("same-date")))
    result, es, _, _ = job(second, store)
    assert result.run().articles_written == 2
    assert second.reads == [("late",), ("same-date",)]
    assert es.write_articles.call_count == 2


def test_no_new_input_skips_body_embedding_and_both_writes() -> None:
    source, store = Source((article(),)), Store()
    job(source, store)[0].run()
    source.reads.clear()
    result, es, qd, verify = job(source, store)
    embed = Mock(side_effect=AssertionError("must not embed"))
    result = replace(result, pipeline=pipeline(Mock(embed_texts=embed)))
    assert result.run().articles_written == 0
    assert source.reads == []
    es.write_articles.assert_not_called()
    qd.upsert_points.assert_not_called()
    verify.assert_not_called()


@pytest.mark.parametrize("fault", ["es", "qdrant", "verify", "commit"])
def test_partial_failure_does_not_mark_completed_and_retry_uses_same_ids(fault: str) -> None:
    source, store = Source((article(),)), Store()
    failed, _, qd, _ = job(source, store, fault)
    if fault == "commit":
        failed = replace(
            failed,
            state=Mock(has=Mock(return_value=False), complete=Mock(side_effect=RuntimeError())),
        )
    with pytest.raises(RuntimeError):
        failed.run()
    assert not store.has("a")
    success, _, success_qd, _ = job(source, store)
    assert success.run().articles_written == 1
    if fault != "es":
        assert qd.upsert_points.call_args.args[0] == success_qd.upsert_points.call_args.args[0]


def test_successful_prefix_survives_later_batch_failure() -> None:
    source, store = Source((article("a"), article("b"))), Store()
    failed, es, _, _ = job(source, store)
    es.write_articles.side_effect = [None, RuntimeError("second")]
    with pytest.raises(RuntimeError):
        failed.run()
    assert store.has("a") and not store.has("b")
    source.reads.clear()
    success = job(source, store)[0]
    assert success.run().articles_written == 1
    assert source.reads == [("b",)]


def test_existing_modifications_and_deletions_are_out_of_scope() -> None:
    store = Store()
    job(Source((article(),)), store)[0].run()
    changed = Source((replace(article(), content="modified"),))
    assert job(changed, store)[0].run().articles_written == 0
    assert job(Source(()), store)[0].run().articles_written == 0
    assert store.has("a")


def test_missing_body_readback_fails_without_state_commit() -> None:
    store = Store()
    source = Source((article(),))
    source.read_articles = Mock(return_value=())  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="article set"):
        job(source, store)[0].run()
    assert not store.has("a")

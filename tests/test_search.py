from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pytest

from news_rag_reconstruction.models import Article, EmbeddingVector
from news_rag_reconstruction.search import HybridSearchService, fuse_articles
from news_rag_reconstruction.search_models import (
    Bm25Hit,
    DateRange,
    DenseHit,
    SearchOptions,
    SearchRequest,
)

NOW = datetime(2026, 10, 8, tzinfo=UTC)
DATES = DateRange(NOW, datetime(2026, 10, 9, tzinfo=UTC))


def dense(article: str, chunk: int, score: float = 0.9) -> DenseHit:
    return DenseHit(f"{article}-{chunk}", article, chunk, "Fixture evidence", NOW, score)


def article(article_id: str, published: datetime | None = NOW) -> Article:
    return Article(article_id, "Fixture title", "Fixture content", None, published)


@dataclass
class LexicalFixture:
    hits: tuple[Bm25Hit, ...] = ()
    error: bool = False
    requests: list[SearchRequest] = field(default_factory=list)

    def search(self, request: SearchRequest, limit: int) -> tuple[Bm25Hit, ...]:
        self.requests.append(request)
        if self.error:
            raise RuntimeError("lexical failed")
        return self.hits[:limit]


@dataclass
class DenseFixture:
    hits: tuple[DenseHit, ...] = ()
    error: bool = False
    dates: list[DateRange | None] = field(default_factory=list)

    def search(
        self, vector: EmbeddingVector, date_range: DateRange | None, limit: int
    ) -> tuple[DenseHit, ...]:
        self.dates.append(date_range)
        if self.error:
            raise RuntimeError("dense failed")
        return self.hits[:limit]


@dataclass
class ReaderFixture:
    values: tuple[Article, ...] = ()
    error: bool = False
    requested: list[tuple[str, ...]] = field(default_factory=list)

    def read(self, article_ids: Sequence[str]) -> tuple[Article, ...]:
        self.requested.append(tuple(article_ids))
        if self.error:
            raise RuntimeError("reader failed")
        return self.values


@dataclass
class EmbedFixture:
    vectors: tuple[EmbeddingVector, ...] = (EmbeddingVector((1.0, 0.5)),)
    inputs: list[tuple[str, ...]] = field(default_factory=list)

    def embed_texts(self, texts: Sequence[str]) -> tuple[EmbeddingVector, ...]:
        self.inputs.append(tuple(texts))
        return self.vectors


def test_date_range_normalizes_offsets_and_uses_half_open_bounds() -> None:
    dates = DateRange(
        datetime.fromisoformat("2026-10-08T09:00:00+09:00"),
        datetime.fromisoformat("2026-10-09T09:00:00+09:00"),
    )
    assert dates == DATES
    assert dates.start.tzinfo == UTC
    assert dates.contains(NOW)
    assert not dates.contains(dates.end)
    assert not dates.contains(None)


@pytest.mark.parametrize(
    ("start", "end"),
    [(NOW.replace(tzinfo=None), DATES.end), (NOW, NOW), (DATES.end, NOW)],
)
def test_invalid_dates_rejected(start: datetime, end: datetime) -> None:
    with pytest.raises(ValueError):
        DateRange(start, end)


@pytest.mark.parametrize("query", ["", "  ", "a" * 4097])
def test_invalid_query_rejected(query: str) -> None:
    with pytest.raises(ValueError):
        SearchRequest(query, 5)


@pytest.mark.parametrize("top_k", [0, 101, True])
def test_invalid_top_k_rejected(top_k: int) -> None:
    with pytest.raises(ValueError):
        SearchRequest("query", top_k)


@pytest.mark.parametrize(
    "values",
    [(0, 100, 60, 2), (201, 100, 60, 2), (20, 1001, 60, 2), (20, 100, 0, 2), (20, 100, 60, True)],
)
def test_invalid_options_rejected(values: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValueError):
        SearchOptions(*values)


def test_grouping_prevents_extra_chunk_votes_and_compresses_article_ranks() -> None:
    fused = fuse_articles(
        (Bm25Hit("B", 2.0), Bm25Hit("A", 1.0)),
        (dense("A", 0, 0.95), dense("A", 1, 0.9), dense("B", 0, 0.8)),
        60,
    )
    assert [hit.article_id for hit in fused] == ["A", "B"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1].score == pytest.approx(fused[0].score)
    assert (fused[0].bm25_rank, fused[0].dense_rank) == (2, 1)
    assert fused[1].dense_rank == 2
    assert fused[0].evidence == dense("A", 0, 0.95)


def test_fusion_keeps_single_branch_articles_and_stable_ties() -> None:
    fused = fuse_articles((Bm25Hit("B", 5),), (dense("A", 0, -0.2),), 60)
    assert [hit.article_id for hit in fused] == ["A", "B"]
    assert fused[0].bm25_rank is None
    assert fused[1].evidence is None
    assert fuse_articles((), (), 60) == ()


def test_dense_tie_selects_stable_article_chunk_identity() -> None:
    fused = fuse_articles((), (dense("B", 0), dense("A", 1), dense("A", 0)), 60)
    assert [hit.article_id for hit in fused] == ["A", "B"]
    assert fused[0].evidence == dense("A", 0)


def test_malformed_duplicate_results_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        fuse_articles((Bm25Hit("A", 1), Bm25Hit("A", 2)), (), 60)
    with pytest.raises(ValueError, match="duplicate"):
        fuse_articles((), (dense("A", 0), dense("A", 0)), 60)


@pytest.mark.parametrize("score", [float("inf"), float("nan")])
def test_nonfinite_hit_scores_rejected(score: float) -> None:
    with pytest.raises(ValueError):
        Bm25Hit("A", score)
    with pytest.raises(ValueError):
        dense("A", 0, score)


def test_shared_service_queries_both_branches_and_hydrates_in_fused_order() -> None:
    lexical = LexicalFixture((Bm25Hit("B", 2), Bm25Hit("A", 1)))
    semantic = DenseFixture((dense("A", 0), dense("A", 1, 0.8), dense("B", 0, 0.7)))
    reader = ReaderFixture((article("B"), article("A")))
    embed = EmbedFixture()
    service = HybridSearchService(lexical, semantic, reader, embed, SearchOptions(20, 100, 60, 2))
    result = service.search(SearchRequest("  query  ", 2, DATES))
    assert result.reconstruction_status == "RECONSTRUCTED"
    assert result.query == "query"
    assert [hit.article.article_id for hit in result.articles] == ["A", "B"]
    assert reader.requested == [("A", "B")]
    assert embed.inputs == [("query",)]
    assert semantic.dates == [DATES]
    assert lexical.requests[0].date_range == DATES


@pytest.mark.parametrize("lexical_only", [True, False])
def test_one_successful_empty_branch_uses_the_other(lexical_only: bool) -> None:
    service = HybridSearchService(
        LexicalFixture((Bm25Hit("A", 2),) if lexical_only else ()),
        DenseFixture(() if lexical_only else (dense("A", 0),)),
        ReaderFixture((article("A"),)),
        EmbedFixture(),
        SearchOptions(20, 100, 60, 2),
    )
    assert len(service.search(SearchRequest("query", 5)).articles) == 1


def test_empty_search_still_queries_both_but_does_not_hydrate() -> None:
    semantic = DenseFixture()
    reader = ReaderFixture()
    result = HybridSearchService(
        LexicalFixture(), semantic, reader, EmbedFixture(), SearchOptions(20, 100, 60, 2)
    ).search(SearchRequest("query", 5))
    assert result.articles == ()
    assert semantic.dates == [None]
    assert not reader.requested


@pytest.mark.parametrize(
    "vectors",
    [
        (),
        (EmbeddingVector((1.0,)),),
        (EmbeddingVector((0.0, 0.0)),),
        (EmbeddingVector((1.0, float("nan"))),),
        (EmbeddingVector((1.0, 2.0)), EmbeddingVector((1.0, 2.0))),
    ],
)
def test_bad_query_embeddings_fail_before_dense_call(vectors: tuple[EmbeddingVector, ...]) -> None:
    semantic = DenseFixture()
    service = HybridSearchService(
        LexicalFixture(),
        semantic,
        ReaderFixture(),
        EmbedFixture(vectors),
        SearchOptions(20, 100, 60, 2),
    )
    with pytest.raises(ValueError, match="embedding"):
        service.search(SearchRequest("query", 5))
    assert not semantic.dates


@pytest.mark.parametrize("backend", ["lexical", "dense", "reader"])
def test_backend_failure_is_not_silently_downgraded(backend: str) -> None:
    service = HybridSearchService(
        LexicalFixture((Bm25Hit("A", 1),), backend == "lexical"),
        DenseFixture((dense("A", 0),), backend == "dense"),
        ReaderFixture((article("A"),), backend == "reader"),
        EmbedFixture(),
        SearchOptions(20, 100, 60, 2),
    )
    with pytest.raises(RuntimeError, match="failed"):
        service.search(SearchRequest("query", 5))


@pytest.mark.parametrize("values", [(), (article("B"),), (article("A"), article("A"))])
def test_missing_or_wrong_hydration_fails(values: tuple[Article, ...]) -> None:
    service = HybridSearchService(
        LexicalFixture((Bm25Hit("A", 1),)),
        DenseFixture(),
        ReaderFixture(values),
        EmbedFixture(),
        SearchOptions(20, 100, 60, 2),
    )
    with pytest.raises(ValueError, match="article"):
        service.search(SearchRequest("query", 5))


@pytest.mark.parametrize("published", [None, DATES.end, NOW.replace(tzinfo=None)])
def test_canonical_article_outside_filter_fails(published: datetime | None) -> None:
    service = HybridSearchService(
        LexicalFixture((Bm25Hit("A", 1),)),
        DenseFixture(),
        ReaderFixture((article("A", published),)),
        EmbedFixture(),
        SearchOptions(20, 100, 60, 2),
    )
    with pytest.raises(ValueError, match="date"):
        service.search(SearchRequest("query", 5, DATES))


def test_selected_dense_and_canonical_dates_must_match_even_without_filter() -> None:
    service = HybridSearchService(
        LexicalFixture(),
        DenseFixture((dense("A", 0),)),
        ReaderFixture((article("A", None),)),
        EmbedFixture(),
        SearchOptions(20, 100, 60, 2),
    )
    with pytest.raises(ValueError, match="date"):
        service.search(SearchRequest("query", 5))


def test_top_k_selects_only_canonical_articles_needed() -> None:
    reader = ReaderFixture((article("A"),))
    service = HybridSearchService(
        LexicalFixture((Bm25Hit("A", 2), Bm25Hit("B", 1))),
        DenseFixture(),
        reader,
        EmbedFixture(),
        SearchOptions(20, 100, 60, 2),
    )
    assert len(service.search(SearchRequest("query", 1)).articles) == 1
    assert reader.requested == [("A",)]

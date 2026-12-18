from dataclasses import replace
from datetime import UTC, datetime

import pytest
from test_search import (
    DATES,
    DenseFixture,
    EmbedFixture,
    LexicalFixture,
    ReaderFixture,
    article,
    dense,
)

from news_rag_reconstruction.named_search import (
    NamedDenseOptions,
    NamedDenseSearch,
    fuse_named_articles,
)
from news_rag_reconstruction.search import HybridSearchService
from news_rag_reconstruction.search_models import Bm25Hit, DenseHit, SearchOptions, SearchRequest


def test_inner_groups_each_channel_before_rrf_and_uses_body_evidence() -> None:
    title = (dense("A", 0, 0.99), dense("A", 1, 0.98), dense("B", 0, 0.8))
    content = (dense("B", 1, 0.97), dense("A", 2, 0.7))
    fused = fuse_named_articles(title, content, NamedDenseOptions())
    assert [hit.article_id for hit in fused] == ["A", "B"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1].score == pytest.approx(fused[0].score)
    assert fused[0].point_id == "A-2" and fused[1].point_id == "B-1"


def test_weighted_inner_and_single_channel_articles_keep_stable_order() -> None:
    fused = fuse_named_articles(
        (dense("A", 0), dense("B", 0, 0.8)),
        (dense("B", 1), dense("C", 0, 0.8)),
        NamedDenseOptions(title_weight=3, content_weight=1, rrf_constant=10),
    )
    scores = {h.article_id: h.score for h in fused}
    assert scores == pytest.approx({"A": 3 / 11, "B": 3 / 12 + 1 / 11, "C": 1 / 12})
    assert [h.article_id for h in fused] == ["B", "A", "C"]
    assert next(h for h in fused if h.article_id == "A").text == "Fixture evidence"


def test_raw_scales_and_input_order_do_not_change_rrf() -> None:
    title = (dense("B", 1, 1), dense("A", 1, 1), dense("A", 0, 1))
    content = (dense("A", 2, -100), dense("B", 2, -100))
    result = fuse_named_articles(title, content, NamedDenseOptions())
    assert result == fuse_named_articles(
        tuple(reversed(title)), tuple(reversed(content)), NamedDenseOptions()
    )
    assert [h.article_id for h in result] == ["A", "B"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("title_weight", 0),
        ("title_weight", -1),
        ("content_weight", True),
        ("content_weight", float("inf")),
        ("title_weight", float("nan")),
        ("rrf_constant", 0),
        ("rrf_constant", True),
    ],
)
def test_invalid_options_fail(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        NamedDenseOptions(**{field: value})  # type: ignore[arg-type]


def test_duplicate_points_and_cross_channel_payload_or_date_conflicts_fail() -> None:
    same = dense("A", 0)
    with pytest.raises(ValueError, match="duplicate"):
        fuse_named_articles((same, same), (), NamedDenseOptions())
    for changed in (replace(same, text="Conflict"), replace(same, article_id="B")):
        with pytest.raises(ValueError, match="payload"):
            fuse_named_articles((same,), (changed,), NamedDenseOptions())
    with pytest.raises(ValueError, match="date"):
        fuse_named_articles(
            (same,), (replace(dense("A", 1), published_at=None),), NamedDenseOptions()
        )


def test_same_point_in_both_channels_has_two_votes_not_duplicate_error() -> None:
    hit = dense("A", 0)
    fused = fuse_named_articles((hit,), (replace(hit, score=0.1),), NamedDenseOptions())
    assert fused[0].score == pytest.approx(2 / 61)


def test_no_candidates_is_empty_and_one_empty_channel_is_valid() -> None:
    assert fuse_named_articles((), (), NamedDenseOptions()) == ()
    assert fuse_named_articles((dense("A", 0),), (), NamedDenseOptions())[0].score == pytest.approx(
        1 / 61
    )
    assert fuse_named_articles((), (dense("A", 0),), NamedDenseOptions())[0].score == pytest.approx(
        1 / 61
    )


def test_three_channels_share_date_one_embedding_and_existing_outer_rrf() -> None:
    title = DenseFixture((dense("A", 0), dense("A", 1, 0.8), dense("B", 0, 0.7)))
    content = DenseFixture((dense("B", 1), dense("A", 2, 0.7)))
    embedding = EmbedFixture()
    reader = ReaderFixture((article("B"), article("A")))
    lexical = LexicalFixture((Bm25Hit("B", 2), Bm25Hit("A", 1)))
    service = HybridSearchService(
        lexical,
        NamedDenseSearch(title, content, NamedDenseOptions()),
        reader,
        embedding,
        SearchOptions(20, 100, 60, 2),
    )
    result = service.search(SearchRequest("query", 2, DATES))
    assert embedding.inputs == [("query",)]
    assert title.dates == content.dates == [DATES]
    assert lexical.requests[0].date_range == DATES
    assert [h.article.article_id for h in result.articles] == ["A", "B"]
    assert result.articles[0].ranking.score == pytest.approx(1 / 62 + 1 / 61)
    assert result.articles[0].ranking.dense_score == pytest.approx(1 / 61 + 1 / 62)
    assert result.articles[0].ranking.evidence is not None
    assert result.articles[0].ranking.evidence.point_id == "A-2"


@pytest.mark.parametrize("channel", ["title", "content"])
def test_named_failure_does_not_silently_use_remaining_channel(channel: str) -> None:
    title = DenseFixture((dense("A", 0),), error=channel == "title")
    content = DenseFixture((dense("A", 0),), error=channel == "content")
    reader = ReaderFixture((article("A"),))
    service = HybridSearchService(
        LexicalFixture((Bm25Hit("A", 2),)),
        NamedDenseSearch(title, content, NamedDenseOptions()),
        reader,
        EmbedFixture(),
        SearchOptions(20, 100, 60, 2),
    )
    with pytest.raises(RuntimeError, match="dense failed"):
        service.search(SearchRequest("query", 5))
    assert reader.requested == []


@pytest.mark.parametrize("channel", ["title", "content"])
def test_either_channel_date_violation_fails_before_fusion(channel: str) -> None:
    invalid = replace(dense("A", 0), published_at=datetime(2020, 1, 1, tzinfo=UTC))
    title = DenseFixture((invalid if channel == "title" else dense("A", 0),))
    content = DenseFixture((invalid if channel == "content" else dense("A", 0),))
    with pytest.raises(ValueError, match="date"):
        NamedDenseSearch(title, content, NamedDenseOptions()).search(
            EmbedFixture().vectors[0], DATES, 5
        )


def test_each_channel_limit_is_checked_and_combined_output_is_bounded() -> None:
    class Unbounded:
        def search(self, *args: object) -> tuple[DenseHit, ...]:
            return (dense("A", 0), dense("B", 0))

    with pytest.raises(ValueError, match="limit"):
        NamedDenseSearch(Unbounded(), DenseFixture(), NamedDenseOptions()).search(
            EmbedFixture().vectors[0], None, 1
        )
    result = NamedDenseSearch(
        DenseFixture((dense("A", 0),)), DenseFixture((dense("B", 0),)), NamedDenseOptions()
    ).search(EmbedFixture().vectors[0], None, 1)
    assert len(result) == 1

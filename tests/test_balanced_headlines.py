"""RECONSTRUCTED. Synthetic fixtures unrelated to RSS evaluation articles."""

from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from news_rag_reconstruction.balanced_headlines import BalancedHeadlineSearch, compound
from news_rag_reconstruction.japanese_headlines import HeadlinePlan
from news_rag_reconstruction.models import Article
from news_rag_reconstruction.search_local import LocalSearchConfig
from news_rag_reconstruction.search_models import (
    FusedHit,
    SearchArticle,
    SearchRequest,
    SearchResult,
)
from news_rag_reconstruction.week_ranges import weekday_span


def row(name: str, title: str, source: str = "NHK", rank: int = 1) -> SearchArticle:
    return SearchArticle(
        Article(name, title, "", source, None), FusedHit(name, 0.02, rank, rank, 0.5, 0.3, None)
    )


def run(query: str, plan: HeadlinePlan, *items: SearchArticle) -> tuple[SearchArticle, ...]:
    model = Mock()
    model.complete.return_value = plan.model_dump_json()
    search = Mock(return_value=SearchResult("expanded", None, items))
    result = BalancedHeadlineSearch(search, model).search(SearchRequest(query, 10))
    assert result.query == query
    assert model.complete.call_args.args[1] == query
    return result.articles


def test_corroborated_name_only_when_strict_empty_and_source_preserved() -> None:
    plan = HeadlinePlan(sources=["NHK"], entities=[["NHK"], ["青空鉄道"]], groups=[["ダイヤ変更"]])
    hit = row("ok", "青空鉄道が運行時間を見直し")
    wrong = row("no", "青空鉄道のダイヤ変更", "MLIT")
    exact = row("match", "青空鉄道のダイヤ変更")
    assert run("NHKで青空鉄道のダイヤ変更", plan, wrong, hit) == (hit,)
    assert run("NHKで青空鉄道のダイヤ変更", plan, wrong, hit, exact) == (exact,)


def test_no_entity_or_wrong_place_is_not_recovered() -> None:
    plan = HeadlinePlan(sources=[], entities=[["白山電機"], ["新星商事"]], groups=[["提携"]])
    article = row("a", "白山電機の提携")
    assert not run("白山電機と新星商事の提携", plan, article)
    plan = HeadlinePlan(sources=[], entities=[], groups=[["開業"]])
    assert not run("大阪市での開業", plan, row("b", "名古屋市で開業"))


def test_opposite_direction_even_on_first_result() -> None:
    plan = HeadlinePlan(sources=[], entities=[], groups=[["運賃"]])
    assert not run("버스 가격 인하", plan, row("x", "バス運賃の値上げ"))
    assert run("버스 가격 인하", plan, row("x", "バス運賃の値下げ"))


def test_compound_gaps_and_rank_support() -> None:
    assert compound("住宅の耐震検査", "住宅検査")
    assert not compound("住宅の引き渡し後の検査", "住宅検査")
    plan = HeadlinePlan(sources=[], entities=[], groups=[["住宅検査"]])
    assert run("住宅検査", plan, row("a", "住宅の耐震検査"))
    assert not run("住宅検査", plan, row("a", "住宅の耐震検査", rank=88))


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("先週火曜から木曜までの行事", "2025-12-23", "2025-12-25"),
        ("이번 주 목요일부터 토요일까지", "2026-01-01", "2026-01-03"),
        ("来週の月曜日〜日曜日", "2026-01-05", "2026-01-11"),
    ],
)
def test_local_week(phrase: str, start: str, end: str) -> None:
    result = weekday_span(phrase, datetime(2025, 12, 31, 23, tzinfo=UTC), "Asia/Seoul")
    assert result and str(result.start_date) == start and str(result.end_date) == end
    assert result.date_range and result.date_range.start.hour == 15


@pytest.mark.parametrize(
    "phrase",
    [
        "今週金曜から月曜",
        "지난주 월요일부터 화요일과 어제",
        "昨日と来週月曜から水曜",
        "今週月曜から火曜と先週木曜から金曜",
    ],
)
def test_do_not_guess_other_dates(phrase: str) -> None:
    assert weekday_span(phrase, datetime(2026, 1, 1, tzinfo=UTC), "Asia/Tokyo") is None


def test_configuration_cannot_accidentally_enable_the_new_policy() -> None:
    with pytest.raises(ValueError, match="balanced_headlines"):
        LocalSearchConfig(
            "es", "idx", "db", "col", "model", "cache", 8, 1, 10, 10, 60, balanced_headlines=True
        )

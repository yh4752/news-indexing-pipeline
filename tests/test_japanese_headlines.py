"""RECONSTRUCTED regression tests for Japanese headline constraints."""

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from news_rag_reconstruction.japanese_headlines import HeadlinePlan, JapaneseHeadlineSearch
from news_rag_reconstruction.models import Article
from news_rag_reconstruction.search_models import (
    DateRange,
    FusedHit,
    SearchArticle,
    SearchRequest,
    SearchResult,
)


def test_filter_before_top_k_and_preserve_original_question_and_dates() -> None:
    start = datetime(2026, 2, 1, tzinfo=UTC)
    dates = DateRange(start, start + timedelta(days=1))
    request = SearchRequest("어제 NHK 우주 탐사", 1, dates)
    model = Mock()
    model.complete.return_value = (
        '{"sources":["NHK"],"entities":[],"groups":[["宇宙","ＪＡＸＡ"],["探査"]]}'
    )
    candidates = (
        ("MLIT", "宇宙探査"),
        ("NHK", "宇宙旅行"),
        ("NHK", "JAXA・探査結果"),
        ("NHK", "宇宙探査"),
    )
    hits = tuple(
        SearchArticle(
            Article(str(i), title, "", org, start),
            FusedHit(str(i), 1.0 / i, i, None, 1.0, None, None),
        )
        for i, (org, title) in enumerate(candidates, 1)
    )
    search = Mock(return_value=SearchResult("expanded", dates, hits))
    result = JapaneseHeadlineSearch(search, model).search(request)
    assert result == SearchResult(request.query, dates, (hits[2],))
    assert search.call_args.args[0] == SearchRequest("宇宙 ＪＡＸＡ 探査", 100, dates)
    assert model.complete.call_args.args[1] == request.query


def test_no_fallback_to_unrelated_headlines() -> None:
    model = Mock()
    model.complete.return_value = '{"sources":[],"entities":[],"groups":[["美術館"],["休館"]]}'
    hit = SearchArticle(
        Article("1", "美術館の展示", "", None, None), FusedHit("1", 1.0, 1, None, 1.0, None, None)
    )
    search = Mock(return_value=SearchResult("美術館 休館", None, (hit,)))
    assert (
        JapaneseHeadlineSearch(search, model).search(SearchRequest("美術館の休館", 5)).articles
        == ()
    )


def test_source_only_and_date_only_requests() -> None:
    plan = HeadlinePlan(sources=["NHK"], entities=[], groups=[])
    assert plan.accepts("地域情報", "NHK")
    assert not plan.accepts("NHK", None)
    model = Mock()
    model.complete.return_value = '{"sources":[],"entities":[],"groups":[]}'
    search = Mock()
    req = SearchRequest("昨日のニュース", 3)
    JapaneseHeadlineSearch(search, model).search(req)
    search.assert_called_once_with(req)


@pytest.mark.parametrize(
    "raw",
    [
        '{"sources":[],"entities":[],"groups":[[]]}',
        '{"sources":["unknown"],"entities":[],"groups":[]}',
        '{"sources":[],"entities":[],"groups":[["*"]]}',
    ],
)
def test_invalid_plan_does_not_broaden_search(raw: str) -> None:
    model, search = Mock(), Mock()
    model.complete.return_value = raw
    with pytest.raises(ValidationError):
        JapaneseHeadlineSearch(search, model).search(SearchRequest("例", 1))
    search.assert_not_called()


def test_unmentioned_publisher_does_not_override_entity_and_event() -> None:
    model = Mock()
    model.complete.return_value = '{"sources":["NHK"],"entities":[["日産"]],"groups":[["新車"]]}'
    rows = [("日産の新車", "MLIT"), ("日産の工場", "NHK"), ("別会社の新車", "MLIT")]
    hits = tuple(
        SearchArticle(
            Article(str(i), title, "", source, None),
            FusedHit(str(i), 1.0, i, None, 1.0, None, None),
        )
        for i, (title, source) in enumerate(rows, 1)
    )
    service = JapaneseHeadlineSearch(
        Mock(return_value=SearchResult("日産 新車", None, hits)), model
    )
    assert service.search(SearchRequest("닛산 신차", 10)).articles == (hits[0],)


def test_katakana_compound_shortening_is_limited_to_topics() -> None:
    topic = HeadlinePlan(sources=[], entities=[], groups=[["バスケットボール"]])
    person = HeadlinePlan(sources=[], entities=[["バスケットボール"]], groups=[])
    assert topic.accepts("バスケットの試合", None)
    assert not person.accepts("バスケットの試合", None)
    assert not topic.accepts("ボールの販売", None)


def test_exact_wording_recovers_hit_displaced_by_query_expansion() -> None:
    model = Mock()
    model.complete.return_value = '{"sources":[],"entities":[],"groups":[["天文台","望遠鏡"]]}'
    request = SearchRequest("天文台のニュース", 1)
    exact = SearchArticle(
        Article("x", "天文台", "", None, None), FusedHit("x", 1.0, 1, None, 1.0, None, None)
    )
    other = SearchArticle(
        Article("y", "望遠鏡", "", None, None), FusedHit("y", 1.0, 1, None, 1.0, None, None)
    )
    search = Mock(
        side_effect=[
            SearchResult("天文台 望遠鏡", None, (other,)),
            SearchResult("天文台のニュース", None, (other, exact)),
        ]
    )
    result = JapaneseHeadlineSearch(search, model).search(request)
    assert result.articles == (exact,)
    assert result.query == request.query


def test_parallel_topics_can_match_either_but_two_named_people_must_both_match() -> None:
    model = Mock()
    model.complete.return_value = '{"sources":[],"entities":[],"groups":[["美術"],["音楽"]]}'
    hit = SearchArticle(
        Article("a", "美術展", "", None, None), FusedHit("a", 1.0, 1, None, 1.0, None, None)
    )
    candidates = Mock(return_value=SearchResult("美術 音楽", None, (hit,)))
    result = JapaneseHeadlineSearch(candidates, model).search(SearchRequest("美術と音楽", 5))
    assert result.articles == (hit,)
    people = HeadlinePlan(sources=[], entities=[["田中"], ["鈴木"]], groups=[])
    assert not people.accepts("田中と会談", "NHK")
    assert people.accepts("田中と鈴木が会談", "NHK")


@pytest.mark.parametrize(
    ("question", "entity", "topic", "title"),
    [
        ("지역 은행 유출", "地方銀行", "漏洩", "地方銀行の情報漏えい"),
        ("여객선 지연", "汽船", "運航トラブル", "汽船の運航が停止"),
    ],
)
def test_headline_variants_keep_the_required_entity(
    question: str, entity: str, topic: str, title: str
) -> None:
    model = Mock()
    model.complete.return_value = HeadlinePlan(
        sources=[], entities=[[entity]], groups=[[topic]]
    ).model_dump_json()
    hits = tuple(
        SearchArticle(
            Article(str(i), text, "", None, None),
            FusedHit(str(i), 1.0, i, None, 1.0, None, None),
        )
        for i, text in enumerate([title.replace(entity, "別会社"), title], 1)
    )
    search = Mock(return_value=SearchResult(question, None, hits))
    result = JapaneseHeadlineSearch(search, model).search(SearchRequest(question, 5))
    assert result.articles == (hits[1],)


def test_broad_topic_adds_japanese_subtopics() -> None:
    model = Mock()
    model.complete.return_value = '{"sources":[],"entities":[],"groups":[["文化"]]}'
    hit = SearchArticle(
        Article("1", "美術展の開幕", "", None, None), FusedHit("1", 1.0, 1, None, 1.0, None, None)
    )
    candidates = Mock(return_value=SearchResult("文化", None, (hit,)))
    result = JapaneseHeadlineSearch(candidates, model).search(SearchRequest("문화 소식", 1))
    assert result.articles == (hit,)
    assert "美術" in candidates.call_args.args[0].query

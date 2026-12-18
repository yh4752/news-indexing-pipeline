from datetime import datetime
from unittest.mock import Mock

from elasticsearch import Elasticsearch
from fastapi.testclient import TestClient
from test_search import EmbedFixture

from news_rag_reconstruction.adapters.search_elasticsearch import ElasticsearchSearch
from news_rag_reconstruction.comparison import QueryFrame
from news_rag_reconstruction.japanese_headlines import HeadlinePlan
from news_rag_reconstruction.search import HybridSearchService
from news_rag_reconstruction.search_api import EXAMPLE, SampleModel, create_app
from news_rag_reconstruction.search_models import SearchRequest


def test_role_and_entity_hints_deduplicate_without_boosting_time() -> None:
    frame = QueryFrame("大臣", "日本", "昨日", "佐藤", ("交通",), ("佐藤",))
    assert frame.hints() == ("大臣", "日本", "佐藤", "交通")
    plan = HeadlinePlan(sources=["MLIT"], entities=[["東京"]], groups=[["鉄道"]])
    assert QueryFrame.project(plan, "昨日").hints() == ("東京", "鉄道")


def test_keyword_boost_keeps_original_query_and_is_optional() -> None:
    client = Mock(spec=Elasticsearch)
    client.search.return_value = {
        "timed_out": False,
        "_shards": {"failed": 0},
        "hits": {"hits": []},
    }
    adapter = ElasticsearchSearch(client, "demo", ("鉄道",))
    adapter.search(SearchRequest("鉄道の発表", 10), 20)
    body = client.search.call_args.kwargs["query"]["bool"]
    assert body["minimum_should_match"] == 0
    assert body["must"][0]["multi_match"]["query"] == "鉄道の発表"
    assert body["should"][0]["match_phrase"]["title"]["query"] == "鉄道"


def test_fixture_api_controls_outbound_queries() -> None:
    client = Mock(spec=Elasticsearch)
    client.search.return_value = {
        "timed_out": False,
        "_shards": {"failed": 0},
        "hits": {"hits": []},
    }
    api = ElasticsearchSearch(client, "demo")
    dense = Mock()
    dense.search.return_value = ()
    from news_rag_reconstruction.search_models import SearchOptions

    service = HybridSearchService(api, dense, api, EmbedFixture(), SearchOptions(20, 100, 60, 2))
    with TestClient(
        create_app(
            service, SampleModel(), lambda: datetime.fromisoformat("2026-12-16T12:00:00+09:00")
        )
    ) as c:
        assert c.post("/v1/search", json={"query": "unknown"}).status_code == 422
        for mode in ("plain", "baseline", "enhanced"):
            r = c.post("/v1/search", json={"query": EXAMPLE, "mode": mode})
            assert r.status_code == 200 and r.json()["articles"] == []
            assert r.json()["date_range"]["start"].startswith("2026-12-14T15:")

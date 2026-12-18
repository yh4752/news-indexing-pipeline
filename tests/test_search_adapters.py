from contextlib import closing
from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from elasticsearch import Elasticsearch
from qdrant_client import QdrantClient
from qdrant_client.http import models

from news_rag_reconstruction.adapters.search_elasticsearch import ElasticsearchSearch
from news_rag_reconstruction.adapters.search_qdrant import QdrantSearch
from news_rag_reconstruction.models import EmbeddingVector
from news_rag_reconstruction.search_models import DateRange, SearchRequest

DATES = DateRange(datetime(2026, 10, 8, tzinfo=UTC), datetime(2026, 10, 9, tzinfo=UTC))


def source(article_id: str = "A") -> dict[str, Any]:
    return {
        "article_id": article_id,
        "title": "Fixture",
        "content": "Body",
        "organization": None,
        "published_at": DATES.start.isoformat(),
    }


def response() -> dict[str, Any]:
    return {
        "timed_out": False,
        "_shards": {"failed": 0},
        "hits": {"hits": [{"_id": "A", "_score": 1.5, "_source": {"article_id": "A"}}]},
    }


def test_elasticsearch_uses_explicit_fields_and_identical_utc_range() -> None:
    client = Mock()
    client.search.return_value = response()
    adapter = ElasticsearchSearch(cast(Elasticsearch, client), "search")
    hits = adapter.search(SearchRequest("query", 5, DATES), 20)
    assert hits[0].article_id == "A"
    kwargs = client.search.call_args.kwargs
    assert kwargs["index"] == "search"
    assert kwargs["size"] == 20
    assert kwargs["allow_partial_search_results"] is False
    assert kwargs["sort"] == [{"_score": "desc"}, {"article_id": "asc"}]
    assert kwargs["query"] == {
        "bool": {
            "must": [
                {
                    "multi_match": {
                        "query": "query",
                        "fields": ["title", "content"],
                        "type": "best_fields",
                        "operator": "or",
                    }
                }
            ],
            "filter": [
                {
                    "range": {
                        "published_at": {
                            "gte": DATES.start.isoformat(),
                            "lt": DATES.end.isoformat(),
                        }
                    }
                }
            ],
        }
    }


@pytest.mark.parametrize("kind", ["timeout", "shards", "id", "score", "missing"])
def test_elasticsearch_rejects_partial_or_malformed_search(kind: str) -> None:
    data = response()
    if kind == "timeout":
        data["timed_out"] = True
    elif kind == "shards":
        data["_shards"]["failed"] = 1
    elif kind == "id":
        data["hits"]["hits"][0]["_id"] = "wrong"
    elif kind == "score":
        data["hits"]["hits"][0]["_score"] = None
    else:
        del data["hits"]
    client = Mock()
    client.search.return_value = data
    with pytest.raises(ValueError):
        ElasticsearchSearch(cast(Elasticsearch, client), "search").search(SearchRequest("q", 5), 20)


def test_mget_returns_canonical_articles_in_requested_order() -> None:
    client = Mock()
    client.mget.return_value = {
        "docs": [
            {"_id": "B", "found": True, "_source": source("B")},
            {"_id": "A", "found": True, "_source": source("A")},
        ]
    }
    result = ElasticsearchSearch(cast(Elasticsearch, client), "search").read(["A", "B"])
    assert [a.article_id for a in result] == ["A", "B"]
    assert result[0].published_at == DATES.start
    client.mget.assert_called_once_with(index="search", ids=["A", "B"])


@pytest.mark.parametrize("kind", ["missing", "error", "duplicate", "id", "date", "field"])
def test_mget_rejects_incomplete_or_malformed_documents(kind: str) -> None:
    doc: dict[str, Any] = {"_id": "A", "found": True, "_source": source()}
    docs = [doc]
    if kind == "missing":
        doc["found"] = False
    elif kind == "error":
        doc["error"] = {"type": "fixture"}
    elif kind == "duplicate":
        docs.append(doc)
    elif kind == "id":
        doc["_source"]["article_id"] = "B"
    elif kind == "date":
        doc["_source"]["published_at"] = "2026-10-08"
    else:
        doc["_source"]["content"] = 123
    client = Mock()
    client.mget.return_value = {"docs": docs}
    with pytest.raises(ValueError):
        ElasticsearchSearch(cast(Elasticsearch, client), "search").read(["A"])


def test_qdrant_query_uses_datetime_range_and_unnamed_vector() -> None:
    client = Mock()
    point_id = str(uuid4())
    client.query_points.return_value = models.QueryResponse(
        points=[
            models.ScoredPoint(
                id=point_id,
                version=1,
                score=0.9,
                payload={
                    "article_id": "A",
                    "chunk_index": 0,
                    "text": "Fixture",
                    "published_at": DATES.start.isoformat(),
                },
            )
        ]
    )
    result = QdrantSearch(cast(QdrantClient, client), "collection").search(
        EmbeddingVector((1.0, 0.5)), DATES, 100
    )
    assert result[0].point_id == point_id
    kwargs = client.query_points.call_args.kwargs
    assert kwargs["query"] == [1.0, 0.5]
    assert kwargs["limit"] == 100
    assert kwargs["with_vectors"] is False
    assert "using" not in kwargs
    assert kwargs["query_filter"].model_dump(mode="json", exclude_none=True) == {
        "must": [
            {
                "key": "published_at",
                "range": {"gte": "2026-10-08T00:00:00Z", "lt": "2026-10-09T00:00:00Z"},
            }
        ]
    }


def test_qdrant_normalizes_sdk_uuid_identity() -> None:
    client = Mock()
    point_id = uuid4()
    point = models.ScoredPoint.model_construct(
        id=point_id,
        version=1,
        score=0.9,
        payload={"article_id": "A", "chunk_index": 0, "text": "Fixture", "published_at": None},
    )
    assert isinstance(point.id, UUID)
    client.query_points.return_value = models.QueryResponse(points=[point])
    result = QdrantSearch(cast(QdrantClient, client), "fixture").search(
        EmbeddingVector((1.0, 0.5)), None, 100
    )
    assert result[0].point_id == str(point_id)


@pytest.mark.parametrize("kind", ["none", "id", "chunk", "text", "date", "missing"])
def test_qdrant_rejects_malformed_payload(kind: str) -> None:
    payload: dict[str, Any] | None = {
        "article_id": "A",
        "chunk_index": 0,
        "text": "Fixture",
        "published_at": None,
    }
    if kind == "none":
        payload = None
    else:
        assert payload is not None
        if kind == "id":
            payload["article_id"] = 1
        elif kind == "chunk":
            payload["chunk_index"] = True
        elif kind == "text":
            payload["text"] = ""
        elif kind == "date":
            payload["published_at"] = "invalid"
        else:
            del payload["article_id"]
    client = Mock()
    client.query_points.return_value = models.QueryResponse(
        points=[
            models.ScoredPoint(
                id=str(uuid4()),
                version=1,
                score=0.9,
                payload=payload,
            )
        ]
    )
    with pytest.raises(ValueError):
        QdrantSearch(cast(QdrantClient, client), "collection").search(
            EmbeddingVector((1.0, 0.5)), None, 100
        )


def test_actual_qdrant_sdk_filters_start_end_and_missing_dates() -> None:
    with closing(QdrantClient(":memory:")) as client:
        client.create_collection(
            "fixture", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
        )
        dates = [DATES.start, DATES.end, None]
        client.upsert(
            "fixture",
            [
                models.PointStruct(
                    id=i,
                    vector=[1.0, 0.5],
                    payload={
                        "article_id": str(i),
                        "chunk_index": 0,
                        "text": "Fixture",
                        "published_at": date.isoformat() if date else None,
                    },
                )
                for i, date in enumerate(dates)
            ],
            wait=True,
        )
        adapter = QdrantSearch(client, "fixture")
        assert [
            hit.article_id for hit in adapter.search(EmbeddingVector((1.0, 0.5)), DATES, 100)
        ] == ["0"]
        assert len(adapter.search(EmbeddingVector((1.0, 0.5)), None, 100)) == 3

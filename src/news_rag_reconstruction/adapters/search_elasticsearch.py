"""RECONSTRUCTED read-only BM25 and canonical article lookup for the current ES schema."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from elasticsearch import Elasticsearch

from news_rag_reconstruction.models import Article
from news_rag_reconstruction.search_models import (
    Bm25Hit,
    SearchRequest,
    bounded_integer,
    finite_score,
    parse_published_at,
    required_text,
)


def _object(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


@dataclass(frozen=True, slots=True)
class ElasticsearchSearch:
    client: Elasticsearch
    index: str
    # None preserves the plain retriever. An empty tuple still enables the title boost.
    hints: tuple[str, ...] | None = None

    def search(self, request: SearchRequest, limit: int) -> tuple[Bm25Hit, ...]:
        bounded_integer(limit, "bm25_limit", 200)
        filters = []
        if request.date_range is not None:
            filters.append(
                {
                    "range": {
                        "published_at": {
                            "gte": request.date_range.start.isoformat(),
                            "lt": request.date_range.end.isoformat(),
                        }
                    }
                }
            )
        fields = ["title", "content"] if self.hints is None else ["title^3", "content"]
        query: dict[str, Any] = {
            "must": [
                {
                    "multi_match": {
                        "query": request.query,
                        "fields": fields,
                        "type": "best_fields",
                        "operator": "or",
                    }
                }
            ],
            "filter": filters,
        }
        if self.hints:
            # A reconstruction choice: evidence boosts the raw query, never authorizes DSL.
            clauses: list[dict[str, Any]] = []
            for hint in self.hints:
                clauses.extend(
                    [
                        {"match_phrase": {"title": {"query": hint, "boost": 3.0}}},
                        {"match": {"content": {"query": hint, "operator": "and", "boost": 1.2}}},
                    ]
                )
            query["should"] = clauses
            query["minimum_should_match"] = 0
        response = self.client.search(
            index=self.index,
            size=limit,
            timeout="30s",
            allow_partial_search_results=False,
            sort=[{"_score": "desc"}, {"article_id": "asc"}],
            source_includes=["article_id"],
            query={"bool": query},
        )
        shards = _object(response.get("_shards"), "_shards")
        if response.get("timed_out") is not False or shards.get("failed") != 0:
            raise ValueError("ES returned timed out or partial search")
        hits = _object(response.get("hits"), "hits").get("hits")
        if not isinstance(hits, list):
            raise ValueError("ES hits must be a list")
        result = []
        for value in hits:
            hit = _object(value, "hit")
            source = _object(hit.get("_source"), "_source")
            article_id = required_text(source.get("article_id"), "article_id")
            if hit.get("_id") != article_id:
                raise ValueError("ES hit ID does not match article_id")
            result.append(Bm25Hit(article_id, finite_score(hit.get("_score"))))
        return tuple(result)

    def read(self, article_ids: Sequence[str]) -> tuple[Article, ...]:
        if not article_ids:
            return ()
        if len(set(article_ids)) != len(article_ids):
            raise ValueError("duplicate requested article ID")
        response = self.client.mget(index=self.index, ids=list(article_ids))
        docs = response.get("docs")
        if not isinstance(docs, list) or len(docs) != len(article_ids):
            raise ValueError("mget article count does not match request")
        articles: dict[str, Article] = {}
        for value in docs:
            doc = _object(value, "document")
            if doc.get("found") is not True or "error" in doc:
                raise ValueError("canonical article missing or errored")
            source = _object(doc.get("_source"), "_source")
            article_id = required_text(source.get("article_id"), "article_id")
            if (
                doc.get("_id") != article_id
                or article_id not in article_ids
                or article_id in articles
            ):
                raise ValueError("canonical article ID mismatch or duplicate")
            title = required_text(source.get("title"), "title")
            content = source.get("content")
            if not isinstance(content, str):
                raise ValueError("content must be a string")
            if "organization" not in source or "published_at" not in source:
                raise ValueError("canonical article metadata fields missing")
            organization = source["organization"]
            if organization is not None and not isinstance(organization, str):
                raise ValueError("organization must be a string or null")
            articles[article_id] = Article(
                article_id, title, content, organization, parse_published_at(source["published_at"])
            )
        return tuple(articles[article_id] for article_id in article_ids)

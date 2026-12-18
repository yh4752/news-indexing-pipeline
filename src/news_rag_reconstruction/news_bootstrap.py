"""RECONSTRUCTED Source ES seeding for local RSS runs, not historical MinIO ingestion."""

from collections.abc import Sequence

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

from news_rag_reconstruction.adapters.elasticsearch import (
    ElasticsearchArticleSource,
    SourceFieldMapping,
)
from news_rag_reconstruction.models import Article
from news_rag_reconstruction.rss import RssRecord

SOURCE_FIELDS = SourceFieldMapping("article_id", "title", "content", "organization", "published_at")
SOURCE_MAPPING = {
    "properties": {
        "article_id": {"type": "keyword"},
        "title": {"type": "text"},
        "content": {"type": "text"},
        "organization": {"type": "keyword"},
        "published_at": {"type": "date"},
        "source_url": {"type": "keyword"},
        "feed_url": {"type": "keyword"},
        "content_scope": {"type": "keyword"},
        "reconstruction_status": {"type": "keyword"},
    }
}


def seed_source(
    client: Elasticsearch, index: str, records: Sequence[RssRecord]
) -> tuple[Article, ...]:
    """Seed a current Source schema and verify selected articles using the PR 2 reader."""
    if not records:
        return ()
    expected = {record.article.article_id: record.article for record in records}
    if len(expected) != len(records):
        raise ValueError("Source seed requires unique article IDs")
    if not client.indices.exists(index=index):
        client.indices.create(index=index, mappings=SOURCE_MAPPING)
    actions = []
    for record in records:
        article = record.article
        actions.append(
            {
                "_op_type": "index",
                "_index": index,
                "_id": article.article_id,
                "_source": {
                    "article_id": article.article_id,
                    "title": article.title,
                    "content": article.content,
                    "organization": article.organization,
                    "published_at": article.published_at.isoformat()
                    if article.published_at
                    else None,
                    "source_url": record.source_url,
                    "feed_url": record.feed_url,
                    "content_scope": record.content_scope,
                    "reconstruction_status": "RECONSTRUCTED",
                },
            }
        )
    written, errors = bulk(client, actions)
    if written != len(records) or errors:
        raise RuntimeError("Source ES bulk did not write all articles")
    client.indices.refresh(index=index)
    actual = tuple(
        ElasticsearchArticleSource(
            client=client,
            index=index,
            query={"query": {"ids": {"values": list(expected)}}},
            fields=SOURCE_FIELDS,
        ).iter_articles()
    )
    if len(actual) != len(expected) or {a.article_id: a for a in actual} != expected:
        raise RuntimeError("Source ES verification does not match the normalized RSS articles")
    return actual

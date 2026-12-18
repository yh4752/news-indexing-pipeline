"""RECONSTRUCTED small RSS → Source ES → search ES/Qdrant local execution."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from uuid import UUID

import httpx
from elasticsearch import Elasticsearch
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from news_rag_reconstruction.adapters.elasticsearch import (
    ElasticsearchArticleSink,
    ElasticsearchArticleSource,
)
from news_rag_reconstruction.adapters.local_embedding import LocalEmbeddingProvider
from news_rag_reconstruction.adapters.qdrant import QdrantVectorPointSink
from news_rag_reconstruction.batch import V1BatchIndexer
from news_rag_reconstruction.chunking import CharacterChunker
from news_rag_reconstruction.models import Article
from news_rag_reconstruction.news_bootstrap import SOURCE_FIELDS, SOURCE_MAPPING, seed_source
from news_rag_reconstruction.pipeline import V1IndexingPipeline
from news_rag_reconstruction.point_ids import UUID5PointIdStrategy
from news_rag_reconstruction.rss import fetch_rss, parse_rss

MAX_RSS_BYTES = 2 * 1024 * 1024


def prepare_collection(client: QdrantClient, collection: str, dimension: int) -> None:
    """Create if absent, reject incompatible collections without deleting any data."""
    if not client.collection_exists(collection):
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        )
    vectors = client.get_collection(collection).config.params.vectors
    if (
        not isinstance(vectors, models.VectorParams)
        or vectors.size != dimension
        or vectors.distance != models.Distance.COSINE
    ):
        raise ValueError(
            "collection must have one unnamed COSINE vector of the configured dimension"
        )


def verify_storage(
    es: Elasticsearch,
    qdrant: QdrantClient,
    search_index: str,
    collection: str,
    articles: Sequence[Article],
    chunker: CharacterChunker,
    ids: UUID5PointIdStrategy,
    dimension: int,
) -> int:
    """Verify selected search articles and every expected point without embedding twice."""
    expected_articles = {article.article_id: article for article in articles}
    es.indices.refresh(index=search_index)
    actual = tuple(
        ElasticsearchArticleSource(
            es, search_index, {"query": {"ids": {"values": list(expected_articles)}}}, SOURCE_FIELDS
        ).iter_articles()
    )
    if len(actual) != len(articles) or {a.article_id: a for a in actual} != expected_articles:
        raise RuntimeError("search ES verification failed")

    expected = {}
    for article in articles:
        for chunk in chunker.chunk(article):
            expected[ids.create(chunk.article_id, chunk.chunk_index)] = {
                "article_id": chunk.article_id,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "title": chunk.title,
                "organization": chunk.organization,
                "published_at": chunk.published_at.isoformat() if chunk.published_at else None,
                "reconstruction_status": "RECONSTRUCTED",
            }
    point_ids = list(expected)
    stored = qdrant.count(
        collection_name=collection,
        count_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="article_id", match=models.MatchAny(any=list(expected_articles))
                )
            ]
        ),
        exact=True,
    ).count
    if stored != len(expected):
        raise RuntimeError("Qdrant article point set verification failed; use a fresh collection")
    found = set()
    for start in range(0, len(point_ids), 100):
        records = qdrant.retrieve(
            collection_name=collection,
            ids=point_ids[start : start + 100],
            with_payload=True,
            with_vectors=True,
        )
        for record in records:
            vector = record.vector
            if (
                str(record.id) not in expected
                or record.payload != expected[str(record.id)]
                or not isinstance(vector, list)
                or len(vector) != dimension
                or not all(isinstance(v, (int, float)) and isfinite(v) for v in vector)
                or not any(vector)
            ):
                raise RuntimeError("Qdrant point verification failed")
            found.add(str(record.id))
    if found != set(expected):
        raise RuntimeError("Qdrant missing point verification failed")
    return len(found)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "feed-url",
        "organization",
        "es-url",
        "source-index",
        "search-index",
        "qdrant-url",
        "collection",
        "model-name",
    ):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--model-cache", required=True, type=Path)
    parser.add_argument("--rss-snapshot", required=True, type=Path)
    parser.add_argument("--reuse-snapshot", action="store_true")
    parser.add_argument("--namespace", required=True, type=UUID)
    for name in ("dimension", "chunk-size", "chunk-overlap", "batch-size"):
        parser.add_argument(f"--{name}", required=True, type=int)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if (
        not 1 <= args.limit <= 100
        or args.threads <= 0
        or args.dimension <= 0
        or args.batch_size <= 0
    ):
        parser.error("limit must be 1..100; threads, dimension and batch-size must be positive")
    if args.source_index == args.search_index:
        parser.error("source-index and search-index must be distinct")
    CharacterChunker(args.chunk_size, args.chunk_overlap)
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.reuse_snapshot:
        with args.rss_snapshot.open("rb") as snapshot:
            xml = snapshot.read(MAX_RSS_BYTES + 1)
        if len(xml) > MAX_RSS_BYTES:
            raise ValueError("RSS snapshot exceeds byte limit")
    else:
        with httpx.Client(timeout=30, follow_redirects=True) as http:
            xml = fetch_rss(http, args.feed_url, max_bytes=MAX_RSS_BYTES)
        args.rss_snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.rss_snapshot.write_bytes(xml)
    records = parse_rss(
        xml, feed_url=args.feed_url, organization=args.organization, limit=args.limit
    )
    if not records:
        raise ValueError("RSS contains no usable articles")
    model = TextEmbedding(
        model_name=args.model_name, cache_dir=str(args.model_cache), threads=args.threads
    )
    provider = LocalEmbeddingProvider(model, args.dimension, args.batch_size)
    # Fail on a model/dimension mismatch before creating indices or seeding articles.
    provider.embed_texts(["로컬 embedding 설정 검증"])
    chunker = CharacterChunker(args.chunk_size, args.chunk_overlap)
    ids = UUID5PointIdStrategy(args.namespace)
    with Elasticsearch(args.es_url, request_timeout=30) as es:
        qdrant = QdrantClient(url=args.qdrant_url, timeout=30)
        try:
            prepare_collection(qdrant, args.collection, args.dimension)
            if not es.indices.exists(index=args.search_index):
                es.indices.create(index=args.search_index, mappings=SOURCE_MAPPING)
            articles = seed_source(es, args.source_index, records)
            query = {"query": {"ids": {"values": [a.article_id for a in articles]}}}
            result = V1BatchIndexer(
                source=ElasticsearchArticleSource(es, args.source_index, query, SOURCE_FIELDS),
                article_sink=ElasticsearchArticleSink(es, args.search_index),
                point_sink=QdrantVectorPointSink(qdrant, args.collection),
                pipeline=V1IndexingPipeline(chunker, provider, ids),
                batch_size=args.batch_size,
            ).run()
            points = verify_storage(
                es,
                qdrant,
                args.search_index,
                args.collection,
                articles,
                chunker,
                ids,
                args.dimension,
            )
            if result.articles_written != len(articles) or result.points_written != points:
                raise RuntimeError("batch result verification failed")
            print(
                json.dumps(
                    {
                        "reconstruction_status": "RECONSTRUCTED",
                        "verified": True,
                        "model": args.model_name,
                        "dimension": args.dimension,
                        "input_scopes": sorted({record.content_scope for record in records}),
                        "source_articles_verified": len(articles),
                        "search_articles_verified": len(articles),
                        "points_verified": points,
                        "batch": asdict(result),
                        "stored_totals": {
                            "source": es.count(index=args.source_index)["count"],
                            "search": es.count(index=args.search_index)["count"],
                            "qdrant": qdrant.count(args.collection, exact=True).count,
                        },
                    },
                    ensure_ascii=False,
                )
            )
        finally:
            qdrant.close()


if __name__ == "__main__":
    main()

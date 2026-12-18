"""RECONSTRUCTED v1 worker: read existing Source ES; never collect or seed RSS."""

import argparse
import json
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Any
from uuid import UUID

from elasticsearch import Elasticsearch
from fastembed import TextEmbedding
from qdrant_client import QdrantClient

from news_rag_reconstruction.adapters.elasticsearch import (
    ElasticsearchArticleSink,
    ElasticsearchArticleSource,
    SourceFieldMapping,
)
from news_rag_reconstruction.adapters.local_embedding import LocalEmbeddingProvider
from news_rag_reconstruction.adapters.qdrant import QdrantVectorPointSink
from news_rag_reconstruction.batch import V1BatchIndexer
from news_rag_reconstruction.chunking import CharacterChunker
from news_rag_reconstruction.live_local import prepare_collection, verify_storage
from news_rag_reconstruction.news_bootstrap import SOURCE_MAPPING
from news_rag_reconstruction.pipeline import V1IndexingPipeline
from news_rag_reconstruction.point_ids import UUID5PointIdStrategy


@dataclass(frozen=True, slots=True)
class IndexingConfig:
    es_url: str
    source_index: str
    search_index: str
    qdrant_url: str
    collection: str
    model_name: str
    model_cache: str
    dimension: int
    namespace: str
    chunk_size: int
    chunk_overlap: int
    batch_size: int
    threads: int
    query: dict[str, Any]
    fields: SourceFieldMapping

    def __post_init__(self) -> None:
        for key in (
            "es_url",
            "source_index",
            "search_index",
            "qdrant_url",
            "collection",
            "model_name",
            "model_cache",
            "namespace",
        ):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a nonempty string")
        for key in ("dimension", "chunk_size", "batch_size", "threads"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.chunk_overlap) is not int:
            raise ValueError("chunk_overlap must be an integer")
        CharacterChunker(self.chunk_size, self.chunk_overlap)
        UUID(self.namespace)
        if self.source_index == self.search_index:
            raise ValueError("Source and search indices must be distinct")
        if not isinstance(self.query, dict) or not isinstance(self.query.get("query"), dict):
            raise ValueError("query must contain an explicit Elasticsearch query object")
        for key, value in asdict(self.fields).items():
            if value is None and key in {"article_id", "organization", "published_at"}:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Source field {key} must be a nonempty string")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IndexingConfig":
        values = dict(data)
        fields = SourceFieldMapping(**values.pop("fields"))
        return cls(**values, fields=fields)


def index_source(config: IndexingConfig) -> dict[str, Any]:
    """Run once, then verify selected output against a bounded Source rescan."""
    with Elasticsearch(config.es_url, request_timeout=30) as es:
        if not es.indices.exists(index=config.source_index):
            raise ValueError("Source index must already exist")
        model = TextEmbedding(
            model_name=config.model_name, cache_dir=config.model_cache, threads=config.threads
        )
        provider = LocalEmbeddingProvider(model, config.dimension, config.batch_size)
        provider.embed_texts(["로컬 embedding 설정 검증"])
        chunker = CharacterChunker(config.chunk_size, config.chunk_overlap)
        ids = UUID5PointIdStrategy(UUID(config.namespace))
        qdrant = QdrantClient(url=config.qdrant_url, timeout=30)
        try:
            prepare_collection(qdrant, config.collection, config.dimension)
            if not es.indices.exists(index=config.search_index):
                es.indices.create(index=config.search_index, mappings=SOURCE_MAPPING)
            source = ElasticsearchArticleSource(
                client=es, index=config.source_index, query=config.query, fields=config.fields
            )
            result = V1BatchIndexer(
                source=source,
                article_sink=ElasticsearchArticleSink(es, config.search_index),
                point_sink=QdrantVectorPointSink(qdrant, config.collection),
                pipeline=V1IndexingPipeline(chunker, provider, ids),
                batch_size=config.batch_size,
            ).run()
            articles_verified = points_verified = 0
            iterator = source.iter_articles()
            while articles := tuple(islice(iterator, config.batch_size)):
                points_verified += verify_storage(
                    es,
                    qdrant,
                    config.search_index,
                    config.collection,
                    articles,
                    chunker,
                    ids,
                    config.dimension,
                )
                articles_verified += len(articles)
            if (
                articles_verified != result.articles_written
                or points_verified != result.points_written
            ):
                raise RuntimeError("Source rescan and batch result verification failed")
            return {
                "reconstruction_status": "RECONSTRUCTED",
                "verified": True,
                "model": config.model_name,
                "dimension": config.dimension,
                "articles_verified": articles_verified,
                "points_verified": points_verified,
                "batch": asdict(result),
            }
        finally:
            qdrant.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.config.read_text())
    if not isinstance(data, dict):
        raise ValueError("job config must be a JSON object")
    print(json.dumps(index_source(IndexingConfig.from_dict(data)), ensure_ascii=False))


if __name__ == "__main__":
    main()

"""RECONSTRUCTED Source-only v2 worker: new-ID ledger and dual named vectors."""

import argparse
import hashlib
import json
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from elasticsearch import Elasticsearch
from elasticsearch.helpers import scan
from fastembed import TextEmbedding
from qdrant_client import QdrantClient

from news_rag_reconstruction.adapters.completion_sqlite import SqliteCompletionStore
from news_rag_reconstruction.adapters.elasticsearch import (
    ElasticsearchArticleSink,
    ElasticsearchArticleSource,
)
from news_rag_reconstruction.adapters.local_embedding import LocalEmbeddingProvider
from news_rag_reconstruction.chunking import CharacterChunker
from news_rag_reconstruction.incremental import V2IncrementalIndexer
from news_rag_reconstruction.index_source import IndexingConfig
from news_rag_reconstruction.models import Article, EmbeddingVector
from news_rag_reconstruction.natural_dates import parse_json_object
from news_rag_reconstruction.news_bootstrap import SOURCE_FIELDS, SOURCE_MAPPING
from news_rag_reconstruction.point_ids import UUID5PointIdStrategy
from news_rag_reconstruction.search_models import required_text
from news_rag_reconstruction.state_lock import state_lock
from news_rag_reconstruction.v2_pipeline import V2IndexingPipeline
from news_rag_reconstruction.v2_storage import (
    QdrantNamedPointSink,
    prepare_named_collection,
    verify_named_storage,
)


@dataclass(frozen=True, slots=True)
class SourceIdReader:
    client: Elasticsearch
    index: str

    def iter_article_ids(self) -> Iterator[str]:
        iterator = scan(
            self.client, index=self.index, query={"query": {"match_all": {}}, "_source": False}
        )
        try:
            for hit in iterator:
                yield required_text(hit.get("_id"), "Source document ID")
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()

    def read_articles(self, ids: Sequence[str]) -> tuple[Article, ...]:
        return tuple(
            ElasticsearchArticleSource(
                self.client, self.index, {"query": {"ids": {"values": list(ids)}}}, SOURCE_FIELDS
            ).iter_articles()
        )


class LazyLocalEmbedding:
    def __init__(self, config: IndexingConfig) -> None:
        self.config = config
        self.provider: LocalEmbeddingProvider | None = None

    def embed_texts(self, texts: Sequence[str]) -> tuple[EmbeddingVector, ...]:
        if self.provider is None:
            model = TextEmbedding(
                model_name=self.config.model_name,
                cache_dir=self.config.model_cache,
                threads=self.config.threads,
            )
            self.provider = LocalEmbeddingProvider(
                model, self.config.dimension, self.config.batch_size
            )
        return self.provider.embed_texts(texts)


def semantic_signature(es: Elasticsearch, config: IndexingConfig) -> str:
    settings = es.indices.get_settings(index=config.source_index)
    source_uuid = required_text(
        settings[config.source_index]["settings"]["index"].get("uuid"), "Source UUID"
    )
    semantic = {
        name: getattr(config, name)
        for name in (
            "source_index",
            "search_index",
            "collection",
            "model_name",
            "dimension",
            "namespace",
            "chunk_size",
            "chunk_overlap",
        )
    }
    semantic.update(schema="v2-named-completion-v1", source_uuid=source_uuid)
    return hashlib.sha256(json.dumps(semantic, sort_keys=True).encode()).hexdigest()


def prepare_search_index(es: Elasticsearch, index: str, signature: str) -> None:
    if not es.indices.exists(index=index):
        es.indices.create(
            index=index,
            mappings={
                **SOURCE_MAPPING,
                "_meta": {
                    "pipeline_version": "v2",
                    "semantic_signature": signature,
                    "reconstruction_status": "RECONSTRUCTED",
                },
            },
        )
    mapping = es.indices.get_mapping(index=index)[index]["mappings"]
    meta = mapping.get("_meta", {})
    if meta.get("pipeline_version") != "v2" or meta.get("semantic_signature") != signature:
        raise ValueError("existing search index does not match this v2 semantic signature")


def guard_completed_targets(
    es: Elasticsearch, qd: QdrantClient, config: IndexingConfig, totals: tuple[int, int]
) -> None:
    articles, points = totals
    if (
        es.count(index=config.search_index)["count"] < articles
        or qd.count(config.collection, exact=True).count < points
    ):
        raise RuntimeError(
            "destination is missing completed data; restore targets or use fresh state/targets"
        )


def index_v2(config: IndexingConfig, state_dir: Path) -> dict[str, Any]:
    if config.fields != SOURCE_FIELDS or config.query != {"query": {"match_all": {}}}:
        raise ValueError("v2 requires the standard immutable Source fields and full-ID discovery")
    with state_lock(state_dir), Elasticsearch(config.es_url, request_timeout=30) as es:
        if not es.indices.exists(index=config.source_index):
            raise ValueError("Source index must already exist")
        signature = semantic_signature(es, config)
        with (
            SqliteCompletionStore(state_dir / "completed.db", signature) as state,
            closing(QdrantClient(url=config.qdrant_url, timeout=30)) as qd,
        ):
            totals = state.totals()
            if totals[0] and (
                not es.indices.exists(index=config.search_index)
                or not qd.collection_exists(config.collection)
            ):
                raise RuntimeError("completed destinations no longer exist")
            prepare_search_index(es, config.search_index, signature)
            prepare_named_collection(qd, config.collection, config.dimension)
            guard_completed_targets(es, qd, config, totals)
            result = V2IncrementalIndexer(
                SourceIdReader(es, config.source_index),
                state,
                ElasticsearchArticleSink(es, config.search_index),
                QdrantNamedPointSink(qd, config.collection),
                V2IndexingPipeline(
                    CharacterChunker(config.chunk_size, config.chunk_overlap),
                    LazyLocalEmbedding(config),
                    UUID5PointIdStrategy(UUID(config.namespace)),
                    config.dimension,
                ),
                lambda articles, points: verify_named_storage(
                    es,
                    qd,
                    config.search_index,
                    config.collection,
                    articles,
                    points,
                    config.dimension,
                ),
                config.batch_size,
            ).run()
            article_total, point_total = state.totals()
            return {
                "reconstruction_status": "RECONSTRUCTED",
                "version": "v2",
                "verified": True,
                "completion_policy": "verified_article_ids",
                "batch": asdict(result),
                "completed_articles": article_total,
                "completed_points": point_total,
            }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    config = IndexingConfig.from_dict(parse_json_object(args.config.read_text(encoding="utf-8")))
    print(json.dumps(index_v2(config, args.state_dir), ensure_ascii=False))


if __name__ == "__main__":
    main()

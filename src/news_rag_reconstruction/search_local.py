"""RECONSTRUCTED read-only local search CLI; no RSS, indexing or scheduler writes."""

import argparse
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from elasticsearch import Elasticsearch
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from news_rag_reconstruction.adapters.local_embedding import LocalEmbeddingProvider
from news_rag_reconstruction.adapters.search_elasticsearch import ElasticsearchSearch
from news_rag_reconstruction.adapters.search_qdrant import QdrantSearch
from news_rag_reconstruction.named_search import NamedDenseOptions, NamedDenseSearch
from news_rag_reconstruction.search import DenseSearch, HybridSearchService
from news_rag_reconstruction.search_models import (
    DateRange,
    SearchOptions,
    SearchRequest,
    SearchResult,
    aware_datetime,
    bounded_integer,
    required_text,
)


@dataclass(frozen=True, slots=True)
class LocalSearchConfig:
    es_url: str
    search_index: str
    qdrant_url: str
    collection: str
    model_name: str
    model_cache: str
    dimension: int
    threads: int
    bm25_limit: int
    dense_limit: int
    rrf_constant: int
    vector_name: str | None = None
    named_fusion: bool = False
    title_weight: float = 1.0
    content_weight: float = 1.0
    dense_rrf_constant: int = 60
    japanese_headlines: bool = False
    balanced_headlines: bool = False
    headline_strategy: Literal["guided", "compact"] = "guided"

    def __post_init__(self) -> None:
        for name in (
            "es_url",
            "search_index",
            "qdrant_url",
            "collection",
            "model_name",
            "model_cache",
        ):
            required_text(getattr(self, name), name)
        bounded_integer(self.threads, "threads")
        _ = self.options
        if self.vector_name not in (None, "dense_title", "dense_content"):
            raise ValueError("vector_name must be dense_title, dense_content or null")
        if type(self.japanese_headlines) is not bool:
            raise ValueError("japanese_headlines must be a boolean")
        if type(self.balanced_headlines) is not bool or (
            self.balanced_headlines and not self.japanese_headlines
        ):
            raise ValueError("balanced_headlines requires Japanese headline search")
        if self.headline_strategy not in ("guided", "compact") or (
            self.headline_strategy == "compact" and not self.balanced_headlines
        ):
            raise ValueError("compact strategy requires balanced headline search")
        if type(self.named_fusion) is not bool:
            raise ValueError("named_fusion must be a boolean")
        if self.named_fusion and self.vector_name is not None:
            raise ValueError("named fusion cannot also select a single vector")
        _ = self.named_options

    @property
    def named_options(self) -> NamedDenseOptions:
        return NamedDenseOptions(self.title_weight, self.content_weight, self.dense_rrf_constant)

    @property
    def options(self) -> SearchOptions:
        return SearchOptions(self.bm25_limit, self.dense_limit, self.rrf_constant, self.dimension)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "LocalSearchConfig":
        return cls(**dict(values))


def parse_date_range(start: str | None, end: str | None, timezone: str) -> DateRange | None:
    try:
        zone = ZoneInfo(timezone)
    except ZoneInfoNotFoundError as error:
        raise ValueError("timezone must be a known IANA zone") from error
    if start is None and end is None:
        return None
    if start is None or end is None:
        raise ValueError("date start and end must be provided together")

    def parse(value: str) -> datetime:
        if len(value) == 10:
            return datetime.combine(date.fromisoformat(value), time.min, zone)
        return aware_datetime(datetime.fromisoformat(value))

    return DateRange(parse(start), parse(end))


def _check_mapping(client: Elasticsearch, index: str) -> None:
    if not client.indices.exists(index=index):
        raise ValueError("existing search index required")
    mappings = client.indices.get_mapping(index=index)
    properties = mappings.get(index, {}).get("mappings", {}).get("properties", {})
    expected = {"article_id": "keyword", "title": "text", "content": "text", "published_at": "date"}
    if any(properties.get(name, {}).get("type") != value for name, value in expected.items()):
        raise ValueError("search index mapping does not match current search contract")


@contextmanager
def open_local_search(config: LocalSearchConfig) -> Iterator[HybridSearchService]:
    """Validate existing stores once; caller owns the shared service's lifetime."""
    with closing(Elasticsearch(config.es_url, request_timeout=30)) as es:
        _check_mapping(es, config.search_index)
        with closing(QdrantClient(url=config.qdrant_url, timeout=30)) as qdrant:
            if not qdrant.collection_exists(config.collection):
                raise ValueError("existing collection required")
            vectors = qdrant.get_collection(config.collection).config.params.vectors
            if config.vector_name is None and not config.named_fusion:
                if (
                    not isinstance(vectors, models.VectorParams)
                    or vectors.size != config.dimension
                    or vectors.distance != models.Distance.COSINE
                ):
                    raise ValueError("collection must have matching unnamed COSINE vector")
            elif (
                not isinstance(vectors, dict)
                or set(vectors) != {"dense_title", "dense_content"}
                or any(
                    v.size != config.dimension or v.distance != models.Distance.COSINE
                    for v in vectors.values()
                )
            ):
                raise ValueError("collection must have both matching named COSINE vectors")
            model = TextEmbedding(
                model_name=config.model_name, cache_dir=config.model_cache, threads=config.threads
            )
            provider = LocalEmbeddingProvider(model, config.dimension, 1)
            article_search = ElasticsearchSearch(es, config.search_index)
            dense: DenseSearch
            if config.named_fusion:
                dense = NamedDenseSearch(
                    QdrantSearch(qdrant, config.collection, "dense_title"),
                    QdrantSearch(qdrant, config.collection, "dense_content"),
                    config.named_options,
                )
            else:
                dense = QdrantSearch(qdrant, config.collection, config.vector_name)
            yield HybridSearchService(
                article_search,
                dense,
                article_search,
                provider,
                config.options,
            )


def search_local(config: LocalSearchConfig, request: SearchRequest) -> SearchResult:
    with open_local_search(config) as service:
        return service.search(request)


def _json_default(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--start")
    parser.add_argument("--end", help="Exclusive end date or aware datetime")
    parser.add_argument("--timezone", default="Asia/Seoul", help="Zone for date-only input")
    args = parser.parse_args(list(argv) if argv is not None else None)
    values = json.loads(args.config.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("search config must be a JSON object")
    config = LocalSearchConfig.from_dict(values)
    request = SearchRequest(
        args.query, args.top_k, parse_date_range(args.start, args.end, args.timezone)
    )
    result = search_local(config, request)
    print(json.dumps(asdict(result), default=_json_default, ensure_ascii=False))


if __name__ == "__main__":
    main()

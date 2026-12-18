"""RECONSTRUCTED named-vector storage and selected-batch readback verification."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from math import isfinite

from elasticsearch import Elasticsearch
from qdrant_client import QdrantClient, models

from news_rag_reconstruction.adapters.elasticsearch import ElasticsearchArticleSource
from news_rag_reconstruction.adapters.qdrant import QdrantVectorPointSink
from news_rag_reconstruction.models import Article
from news_rag_reconstruction.news_bootstrap import SOURCE_FIELDS
from news_rag_reconstruction.v2_pipeline import NamedVectorPoint

VECTOR_NAMES = frozenset({"dense_title", "dense_content"})


def prepare_named_collection(client: QdrantClient, collection: str, dimension: int) -> None:
    if not client.collection_exists(collection):
        client.create_collection(
            collection_name=collection,
            vectors_config={
                name: models.VectorParams(size=dimension, distance=models.Distance.COSINE)
                for name in sorted(VECTOR_NAMES)
            },
        )
    vectors = client.get_collection(collection).config.params.vectors
    if (
        not isinstance(vectors, dict)
        or set(vectors) != VECTOR_NAMES
        or any(
            value.size != dimension or value.distance != models.Distance.COSINE
            for value in vectors.values()
        )
    ):
        raise ValueError("collection must have both matching named COSINE vectors")


def serialize_named(point: NamedVectorPoint) -> models.PointStruct:
    payload = asdict(point.payload)
    payload["published_at"] = (
        point.payload.published_at.isoformat() if point.payload.published_at else None
    )
    return models.PointStruct(
        id=QdrantVectorPointSink._validated_id(point.point_id),
        vector={
            "dense_title": list(point.dense_title.values),
            "dense_content": list(point.dense_content.values),
        },
        payload=payload,
    )


@dataclass(frozen=True, slots=True)
class QdrantNamedPointSink:
    client: QdrantClient
    collection: str

    def upsert_points(self, points: Sequence[NamedVectorPoint]) -> None:
        if not points:
            return
        result = self.client.upsert(
            collection_name=self.collection, points=[serialize_named(p) for p in points], wait=True
        )
        if result.status != models.UpdateStatus.COMPLETED:
            raise RuntimeError("Qdrant named upsert did not complete")


def verify_named_storage(
    es: Elasticsearch,
    qdrant: QdrantClient,
    search_index: str,
    collection: str,
    articles: Sequence[Article],
    points: Sequence[NamedVectorPoint],
    dimension: int,
) -> None:
    expected_articles = {a.article_id: a for a in articles}
    es.indices.refresh(index=search_index)
    actual = tuple(
        ElasticsearchArticleSource(
            es, search_index, {"query": {"ids": {"values": list(expected_articles)}}}, SOURCE_FIELDS
        ).iter_articles()
    )
    if len(actual) != len(articles) or {a.article_id: a for a in actual} != expected_articles:
        raise RuntimeError("search ES verification failed")
    expected = {str(p.point_id): serialize_named(p) for p in points}
    count = qdrant.count(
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
    if count != len(expected):
        raise RuntimeError("named point set verification failed")
    ids = list(expected)
    found: set[str] = set()
    for start in range(0, len(ids), 100):
        for record in qdrant.retrieve(
            collection_name=collection,
            ids=ids[start : start + 100],
            with_payload=True,
            with_vectors=True,
        ):
            key = str(record.id)
            vectors = record.vector
            if (
                key not in expected
                or record.payload != expected[key].payload
                or not isinstance(vectors, dict)
                or set(vectors) != VECTOR_NAMES
            ):
                raise RuntimeError("named point payload/schema verification failed")
            for vector in vectors.values():
                if (
                    not isinstance(vector, list)
                    or len(vector) != dimension
                    or not all(isinstance(v, (int, float)) and isfinite(v) for v in vector)
                    or not any(vector)
                ):
                    raise RuntimeError("named vector dimension/finite/nonzero verification failed")
            found.add(key)
    if found != set(expected):
        raise RuntimeError("named missing point verification failed")

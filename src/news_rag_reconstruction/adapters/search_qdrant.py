"""RECONSTRUCTED read-only v1 dense search using the existing unnamed vector."""

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from qdrant_client import QdrantClient, models

from news_rag_reconstruction.models import EmbeddingVector
from news_rag_reconstruction.search_models import (
    DateRange,
    DenseHit,
    bounded_integer,
    parse_published_at,
)


@dataclass(frozen=True, slots=True)
class QdrantSearch:
    client: QdrantClient
    collection: str
    vector_name: str | None = None

    def search(
        self, vector: EmbeddingVector, date_range: DateRange | None, limit: int
    ) -> tuple[DenseHit, ...]:
        bounded_integer(limit, "dense_limit", 1000)
        query_filter = None
        if date_range is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="published_at",
                        range=models.DatetimeRange(gte=date_range.start, lt=date_range.end),
                    )
                ]
            )
        vector_options: dict[str, Any] = {"using": self.vector_name} if self.vector_name else {}
        response = self.client.query_points(
            collection_name=self.collection,
            query=list(vector.values),
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
            timeout=30,
            **vector_options,
        )
        results = []
        for point in response.points:
            payload = point.payload
            if payload is None or not all(
                key in payload for key in ("article_id", "chunk_index", "text", "published_at")
            ):
                raise ValueError("dense payload fields missing")
            results.append(
                DenseHit(
                    str(point.id) if isinstance(point.id, UUID) else point.id,
                    payload["article_id"],
                    payload["chunk_index"],
                    payload["text"],
                    parse_published_at(payload["published_at"]),
                    point.score,
                )
            )
        return tuple(results)

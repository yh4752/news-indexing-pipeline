from dataclasses import replace
from typing import cast
from unittest.mock import Mock
from uuid import UUID

import pytest
from elasticsearch import Elasticsearch
from qdrant_client import QdrantClient, models

import news_rag_reconstruction.v2_storage as storage
from news_rag_reconstruction.chunking import CharacterChunker
from news_rag_reconstruction.embeddings import FixtureEmbeddingProvider
from news_rag_reconstruction.models import Article
from news_rag_reconstruction.point_ids import UUID5PointIdStrategy
from news_rag_reconstruction.v2_pipeline import V2IndexingPipeline


def test_named_schema_must_have_exactly_both_matching_vectors() -> None:
    client = QdrantClient(":memory:")
    try:
        storage.prepare_named_collection(client, "named", 2)
        storage.prepare_named_collection(client, "named", 2)
        for vectors in (
            models.VectorParams(size=2, distance=models.Distance.COSINE),
            {"dense_content": models.VectorParams(size=2, distance=models.Distance.COSINE)},
            {
                name: models.VectorParams(size=3, distance=models.Distance.COSINE)
                for name in ("dense_title", "dense_content")
            },
        ):
            client.create_collection("bad", vectors_config=vectors)
            with pytest.raises(ValueError, match="named"):
                storage.prepare_named_collection(client, "bad", 2)
            client.delete_collection("bad")
    finally:
        client.close()


@pytest.mark.parametrize(
    "fault", [None, "search", "payload", "missing", "dimension", "zero", "stale", "unnamed"]
)
def test_named_readback_verifies_selected_article_and_point_set(
    monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    article = Article("a", "Headline", "Body", "Fixture", None)
    points = V2IndexingPipeline(
        CharacterChunker(100, 0),
        FixtureEmbeddingProvider(2),
        UUID5PointIdStrategy(UUID("8376b2ad-ce40-4d72-944a-a4935af960f1")),
        2,
    ).build_points(article)
    source = Mock(iter_articles=Mock(return_value=() if fault == "search" else (article,)))
    monkeypatch.setattr(storage, "ElasticsearchArticleSource", Mock(return_value=source))
    qd, es = Mock(), Mock()
    serialized = storage.serialize_named(points[0])
    payload = serialized.payload
    if fault == "payload":
        payload = {"article_id": "wrong"}
    vectors: dict[str, list[float]] | list[float] = cast(dict[str, list[float]], serialized.vector)
    if fault == "dimension":
        vectors = {"dense_title": [1.0], "dense_content": [1.0, 0.0]}
    if fault == "zero":
        vectors = {"dense_title": [0.0, 0.0], "dense_content": [1.0, 0.0]}
    if fault == "unnamed":
        vectors = [1.0, 0.0]
    qd.count.return_value = models.CountResult(count=2 if fault == "stale" else 1)
    qd.retrieve.return_value = (
        []
        if fault == "missing"
        else [
            models.Record.model_validate(
                {"id": points[0].point_id, "payload": payload, "vector": vectors}
            )
        ]
    )
    if fault:
        with pytest.raises(RuntimeError, match="verification"):
            storage.verify_named_storage(
                cast(Elasticsearch, es),
                cast(QdrantClient, qd),
                "search",
                "named",
                (article,),
                points,
                2,
            )
    else:
        storage.verify_named_storage(
            cast(Elasticsearch, es),
            cast(QdrantClient, qd),
            "search",
            "named",
            (article,),
            points,
            2,
        )
        assert qd.retrieve.call_args.kwargs["with_vectors"] is True


def test_named_upsert_waits_for_completion_and_rejects_bad_id() -> None:
    article = Article("a", "Title", "Body", None, None)
    point = V2IndexingPipeline(
        CharacterChunker(100, 0),
        FixtureEmbeddingProvider(2),
        UUID5PointIdStrategy(UUID("8376b2ad-ce40-4d72-944a-a4935af960f1")),
        2,
    ).build_points(article)[0]
    qd = Mock()
    qd.upsert.return_value.status = models.UpdateStatus.COMPLETED
    sink = storage.QdrantNamedPointSink(cast(QdrantClient, qd), "named")
    sink.upsert_points((point,))
    assert set(qd.upsert.call_args.kwargs["points"][0].vector) == {"dense_title", "dense_content"}
    assert qd.upsert.call_args.kwargs["wait"] is True
    with pytest.raises(ValueError):
        sink.upsert_points((replace(point, point_id="a:0"),))
    qd.upsert.return_value.status = models.UpdateStatus.ACKNOWLEDGED
    with pytest.raises(RuntimeError):
        sink.upsert_points((point,))

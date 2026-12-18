from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pytest
from qdrant_client import QdrantClient, models
from test_search import DATES, NOW
from test_search_local import config, install_runtime

from news_rag_reconstruction.adapters.search_qdrant import QdrantSearch
from news_rag_reconstruction.models import EmbeddingVector
from news_rag_reconstruction.named_search import NamedDenseOptions, NamedDenseSearch
from news_rag_reconstruction.search_local import LocalSearchConfig, open_local_search


def test_named_fusion_mode_is_explicit_and_legacy_stays_single_vector() -> None:
    legacy = LocalSearchConfig.from_dict(config())
    assert legacy.named_fusion is False
    combined = replace(legacy, named_fusion=True)
    assert combined.named_options == NamedDenseOptions(1.0, 1.0, 60)
    with pytest.raises(ValueError, match="single"):
        replace(combined, vector_name="dense_content")


@pytest.mark.parametrize(
    "changes",
    [
        {"named_fusion": "true"},
        {"title_weight": 0},
        {"content_weight": float("nan")},
        {"dense_rrf_constant": 0},
        {"content_weight": True},
    ],
)
def test_config_rejects_invalid_fusion_settings(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        LocalSearchConfig.from_dict({**config(), **changes})


def test_runtime_constructs_two_named_readers_and_reuses_existing_hybrid_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import news_rag_reconstruction.search_local as module

    es, qd, model, service = install_runtime(monkeypatch)
    qd.get_collection.return_value.config.params.vectors = {
        name: models.VectorParams(size=2, distance=models.Distance.COSINE)
        for name in ("dense_title", "dense_content")
    }
    cfg = LocalSearchConfig.from_dict({**config(), "named_fusion": True})
    with open_local_search(cfg) as opened:
        assert opened is service
    dense = module.HybridSearchService.call_args.args[1]  # type: ignore[attr-defined]
    assert isinstance(dense, NamedDenseSearch)
    assert isinstance(dense.title, QdrantSearch) and dense.title.vector_name == "dense_title"
    assert isinstance(dense.content, QdrantSearch) and dense.content.vector_name == "dense_content"
    model.assert_called_once()
    es.close.assert_called_once()
    qd.close.assert_called_once()
    qd.create_collection.assert_not_called()


def test_actual_named_sdk_date_filters_both_channels_start_included_end_missing_excluded() -> None:
    client = QdrantClient(":memory:")
    try:
        client.create_collection(
            "fixture",
            vectors_config={
                name: models.VectorParams(size=2, distance=models.Distance.COSINE)
                for name in ("dense_title", "dense_content")
            },
        )
        points = []
        for idx, published in enumerate((NOW, DATES.end, None, datetime(2020, 1, 1, tzinfo=UTC))):
            points.append(
                models.PointStruct(
                    id=idx,
                    vector={"dense_title": [1.0, 0.0], "dense_content": [0.0, 1.0]},
                    payload={
                        "article_id": f"article-{idx}",
                        "chunk_index": 0,
                        "text": "Body evidence",
                        "published_at": published.isoformat() if published else None,
                    },
                )
            )
        client.upsert("fixture", points, wait=True)
        title = QdrantSearch(client, "fixture", "dense_title")
        content = QdrantSearch(client, "fixture", "dense_content")
        for channel in (title, content):
            assert [
                h.article_id for h in channel.search(EmbeddingVector((1.0, 0.0)), DATES, 10)
            ] == ["article-0"]
        combined = NamedDenseSearch(title, content, NamedDenseOptions()).search(
            EmbeddingVector((1.0, 0.0)), DATES, 10
        )
        assert [h.article_id for h in combined] == ["article-0"]
        assert combined[0].score == pytest.approx(2 / 61)
        assert combined[0].text == "Body evidence"
    finally:
        client.close()

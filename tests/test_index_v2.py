import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest
from elasticsearch import Elasticsearch
from qdrant_client import QdrantClient

import news_rag_reconstruction.index_v2 as worker
from news_rag_reconstruction.index_source import IndexingConfig


def config() -> IndexingConfig:
    data = json.loads((Path(__file__).parents[1] / "configs/local-indexing.json").read_text())
    data.update(search_index="fixture-v2-search", collection="fixture-v2-points")
    return IndexingConfig.from_dict(data)


def test_discovery_reads_only_ids_and_pending_body_set_is_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = Mock()
    scan = Mock(return_value=iter([{"_id": "a"}, {"_id": "b"}]))
    monkeypatch.setattr(worker, "scan", scan)
    source = worker.SourceIdReader(cast(Elasticsearch, client), "source")
    assert list(source.iter_article_ids()) == ["a", "b"]
    assert scan.call_args.kwargs["query"]["_source"] is False
    factory = Mock(return_value=Mock(iter_articles=Mock(return_value=())))
    monkeypatch.setattr(worker, "ElasticsearchArticleSource", factory)
    assert source.read_articles(["b"]) == ()
    assert factory.call_args.args[2] == {"query": {"ids": {"values": ["b"]}}}


def install(monkeypatch: pytest.MonkeyPatch, ids: tuple[str, ...] = ()) -> tuple[Mock, Mock, Mock]:
    es, qd, model = Mock(), Mock(), Mock()
    es.indices.exists.return_value = True
    monkeypatch.setattr(worker, "Elasticsearch", Mock(return_value=nullcontext(es)))
    monkeypatch.setattr(worker, "QdrantClient", Mock(return_value=qd))
    monkeypatch.setattr(worker, "semantic_signature", Mock(return_value="fixture"))
    monkeypatch.setattr(worker, "prepare_search_index", Mock())
    monkeypatch.setattr(worker, "prepare_named_collection", Mock())
    monkeypatch.setattr(worker, "guard_completed_targets", Mock())
    monkeypatch.setattr(
        worker,
        "SourceIdReader",
        Mock(return_value=Mock(iter_article_ids=Mock(return_value=iter(ids)))),
    )
    monkeypatch.setattr(worker, "TextEmbedding", model)
    return es, qd, model


def test_no_new_ids_never_initializes_model_or_writes_destinations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    es, qd, model = install(monkeypatch)
    result = worker.index_v2(config(), tmp_path)
    assert result["verified"] is True and result["batch"]["articles_written"] == 0
    assert result["batch"]["embedding_texts"] == 0
    model.assert_not_called()
    es.bulk.assert_not_called()
    qd.upsert.assert_not_called()


def test_unavailable_source_or_nonstandard_query_fails_before_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    es, _, model = install(monkeypatch)
    es.indices.exists.return_value = False
    with pytest.raises(ValueError, match="Source"):
        worker.index_v2(config(), tmp_path)
    with pytest.raises(ValueError, match="Source"):
        worker.index_v2(replace(config(), query={"query": {"match_none": {}}}), tmp_path)
    model.assert_not_called()
    assert not (tmp_path / "completed.db").exists()


def test_semantic_signature_ignores_runtime_addresses_and_batching_but_binds_model() -> None:
    es = Mock()
    es.indices.get_settings.return_value = {
        config().source_index: {"settings": {"index": {"uuid": "source-uuid"}}}
    }
    cfg = config()
    signature = worker.semantic_signature(cast(Elasticsearch, es), cfg)
    assert signature == worker.semantic_signature(
        cast(Elasticsearch, es),
        replace(
            cfg, es_url="http://localhost:19200", model_cache="/host/cache", batch_size=1, threads=1
        ),
    )
    assert signature != worker.semantic_signature(
        cast(Elasticsearch, es), replace(cfg, model_name="different-model")
    )


def test_completed_count_guard_detects_missing_destination() -> None:
    es, qd = Mock(), Mock()
    es.count.return_value = {"count": 1}
    qd.count.return_value.count = 1
    worker.guard_completed_targets(
        cast(Elasticsearch, es), cast(QdrantClient, qd), config(), (1, 1)
    )
    with pytest.raises(RuntimeError, match="completed"):
        worker.guard_completed_targets(
            cast(Elasticsearch, es), cast(QdrantClient, qd), config(), (2, 1)
        )
    with pytest.raises(RuntimeError, match="completed"):
        worker.guard_completed_targets(
            cast(Elasticsearch, es), cast(QdrantClient, qd), config(), (1, 2)
        )


def test_search_index_rejects_unmanaged_or_different_semantic_signature() -> None:
    es = Mock()
    es.indices.exists.return_value = True
    for meta in ({}, {"pipeline_version": "v2", "semantic_signature": "wrong"}):
        es.indices.get_mapping.return_value = {"search": {"mappings": {"_meta": meta}}}
        with pytest.raises(ValueError, match="v2"):
            worker.prepare_search_index(cast(Elasticsearch, es), "search", "expected")
    es.indices.create.assert_not_called()

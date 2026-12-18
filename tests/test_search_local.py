import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from qdrant_client import models

import news_rag_reconstruction.search_local as module
from news_rag_reconstruction.search_local import LocalSearchConfig, main, parse_date_range
from news_rag_reconstruction.search_models import SearchRequest, SearchResult


def config() -> dict[str, Any]:
    return {
        "es_url": "http://localhost:19200",
        "search_index": "fixture-search",
        "qdrant_url": "http://localhost:16333",
        "collection": "fixture",
        "model_name": "explicit-model",
        "model_cache": "/private/cache",
        "dimension": 2,
        "threads": 2,
        "bm25_limit": 20,
        "dense_limit": 100,
        "rrf_constant": 60,
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("dimension", True),
        ("threads", 0),
        ("model_name", ""),
        ("bm25_limit", 201),
        ("dense_limit", 1001),
        ("rrf_constant", 0),
    ],
)
def test_bad_local_config_rejected(field: str, value: Any) -> None:
    values = config()
    values[field] = value
    with pytest.raises(ValueError):
        LocalSearchConfig.from_dict(values)


def test_date_only_uses_timezone_and_end_is_exclusive() -> None:
    dates = parse_date_range("2026-10-08", "2026-10-09", "Asia/Seoul")
    assert dates is not None
    assert dates.start == datetime(2026, 10, 7, 15, tzinfo=UTC)
    assert dates.end == datetime(2026, 10, 8, 15, tzinfo=UTC)
    assert not dates.contains(dates.end)
    assert parse_date_range(None, None, "Asia/Seoul") is None


@pytest.mark.parametrize(
    "start,end,timezone",
    [
        ("2026-10-08", None, "Asia/Seoul"),
        ("2026-10-08T00:00:00", "2026-10-09", "Asia/Seoul"),
        ("bad", "2026-10-09", "Asia/Seoul"),
        ("2026-10-09", "2026-10-08", "Asia/Seoul"),
        (None, None, "Invalid/Zone"),
    ],
)
def test_bad_cli_dates_rejected(start: str | None, end: str | None, timezone: str) -> None:
    with pytest.raises(ValueError):
        parse_date_range(start, end, timezone)


def test_main_serializes_result_with_iso_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config()))
    search = Mock(
        side_effect=lambda cfg, request: SearchResult(request.query, request.date_range, ())
    )
    monkeypatch.setattr(module, "search_local", search)
    main(
        [
            "--config",
            str(path),
            "--query",
            "fixture",
            "--top-k",
            "5",
            "--start",
            "2026-10-08",
            "--end",
            "2026-10-09",
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["reconstruction_status"] == "RECONSTRUCTED"
    assert result["date_range"]["start"] == "2026-10-07T15:00:00+00:00"
    assert result["articles"] == []


def test_main_failure_prints_no_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config()))
    monkeypatch.setattr(module, "search_local", Mock(side_effect=RuntimeError("fixture failure")))
    with pytest.raises(RuntimeError, match="fixture failure"):
        main(["--config", str(path), "--query", "fixture"])
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "kind", ["missing_index", "mapping", "missing_collection", "dimension", "named"]
)
def test_runtime_mismatch_fails_read_only_before_model_init(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    es = Mock()
    es.indices.exists.return_value = kind != "missing_index"
    properties = {
        "article_id": {"type": "keyword"},
        "title": {"type": "text"},
        "content": {"type": "text"},
        "published_at": {"type": "date"},
    }
    if kind == "mapping":
        properties["title"]["type"] = "keyword"
    es.indices.get_mapping.return_value = {
        "fixture-search": {"mappings": {"properties": properties}}
    }
    qdrant = Mock()
    qdrant.collection_exists.return_value = kind != "missing_collection"
    params = models.VectorParams(
        size=3 if kind == "dimension" else 2, distance=models.Distance.COSINE
    )
    vectors: models.VectorParams | dict[str, models.VectorParams] = (
        {"named": params} if kind == "named" else params
    )
    qdrant.get_collection.return_value.config.params.vectors = vectors
    model = Mock()
    monkeypatch.setattr(module, "Elasticsearch", Mock(return_value=es))
    monkeypatch.setattr(module, "QdrantClient", Mock(return_value=qdrant))
    monkeypatch.setattr(module, "TextEmbedding", model)
    with pytest.raises(ValueError):
        module.search_local(LocalSearchConfig.from_dict(config()), SearchRequest("query", 5))
    model.assert_not_called()
    es.indices.create.assert_not_called()
    qdrant.create_collection.assert_not_called()
    es.close.assert_called_once()


def install_runtime(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock, Mock, Mock]:
    es, qdrant, model, service = Mock(), Mock(), Mock(), Mock()
    es.indices.exists.return_value = True
    es.indices.get_mapping.return_value = {
        "fixture-search": {
            "mappings": {
                "properties": {
                    "article_id": {"type": "keyword"},
                    "title": {"type": "text"},
                    "content": {"type": "text"},
                    "published_at": {"type": "date"},
                }
            }
        }
    }
    qdrant.collection_exists.return_value = True
    qdrant.get_collection.return_value.config.params.vectors = models.VectorParams(
        size=2, distance=models.Distance.COSINE
    )
    monkeypatch.setattr(module, "Elasticsearch", Mock(return_value=es))
    monkeypatch.setattr(module, "QdrantClient", Mock(return_value=qdrant))
    monkeypatch.setattr(module, "TextEmbedding", model)
    monkeypatch.setattr(module, "HybridSearchService", Mock(return_value=service))
    return es, qdrant, model, service


def test_open_runtime_reuses_model_and_closes_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    es, qdrant, model, service = install_runtime(monkeypatch)
    with module.open_local_search(LocalSearchConfig.from_dict(config())) as opened:
        assert opened is service
        opened.search(SearchRequest("경제", 5))
        opened.search(SearchRequest("국방", 5))
        es.close.assert_not_called()
        qdrant.close.assert_not_called()
    model.assert_called_once()
    assert service.search.call_count == 2
    es.close.assert_called_once()
    qdrant.close.assert_called_once()


@pytest.mark.parametrize("phase", ["mapping", "collection", "model", "request"])
def test_runtime_cleanup_on_initialization_or_request_failure(
    phase: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    es, qdrant, model, service = install_runtime(monkeypatch)
    if phase == "mapping":
        es.indices.get_mapping.side_effect = RuntimeError("fixture")
    elif phase == "collection":
        qdrant.get_collection.side_effect = RuntimeError("fixture")
    elif phase == "model":
        model.side_effect = RuntimeError("fixture")
    else:
        service.search.side_effect = RuntimeError("fixture")
    with pytest.raises(RuntimeError, match="fixture"):
        with module.open_local_search(LocalSearchConfig.from_dict(config())) as opened:
            opened.search(SearchRequest("경제", 5))
    es.close.assert_called_once()
    if phase != "mapping":
        qdrant.close.assert_called_once()

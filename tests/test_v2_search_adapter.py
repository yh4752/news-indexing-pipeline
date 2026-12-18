from dataclasses import replace
from typing import cast
from unittest.mock import Mock

import pytest
from qdrant_client import QdrantClient

from news_rag_reconstruction.adapters.search_qdrant import QdrantSearch
from news_rag_reconstruction.models import EmbeddingVector
from news_rag_reconstruction.search_local import LocalSearchConfig


@pytest.mark.parametrize("name", [None, "dense_title", "dense_content"])
def test_query_explicitly_selects_vector_space_without_changing_v1_default(
    name: str | None,
) -> None:
    qd = Mock()
    qd.query_points.return_value.points = []
    search = QdrantSearch(cast(QdrantClient, qd), "fixture", name)
    assert search.search(EmbeddingVector((1.0, 0.0)), None, 5) == ()
    if name is None:
        assert "using" not in qd.query_points.call_args.kwargs
    else:
        assert qd.query_points.call_args.kwargs["using"] == name


def test_search_config_rejects_unknown_vector_names() -> None:
    config = LocalSearchConfig(
        "http://localhost:19200",
        "search",
        "http://localhost:16333",
        "points",
        "fixture",
        "/cache",
        2,
        1,
        20,
        100,
        60,
    )
    assert replace(config, vector_name="dense_content").vector_name == "dense_content"
    with pytest.raises(ValueError):
        replace(config, vector_name="arbitrary")

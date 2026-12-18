from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
from fastembed import TextEmbedding

from news_rag_reconstruction.adapters.local_embedding import LocalEmbeddingProvider


def test_local_provider_converts_ordered_sdk_vectors() -> None:
    model = Mock()
    model.embed.return_value = iter([np.array([0.1, 0.2]), np.array([0.3, 0.4])])
    provider = LocalEmbeddingProvider(cast(TextEmbedding, model), dimension=2, batch_size=4)
    vectors = provider.embed_texts(["First", "Second"])
    assert [vector.values for vector in vectors] == [(0.1, 0.2), (0.3, 0.4)]
    model.embed.assert_called_once_with(["First", "Second"], batch_size=4)


@pytest.mark.parametrize("values", [[1.0], [1.0, float("nan")], [1.0, float("inf")]])
def test_local_provider_rejects_bad_vectors(values: list[float]) -> None:
    model = Mock()
    model.embed.return_value = iter([np.array(values)])
    with pytest.raises(ValueError, match="dimension or finite"):
        LocalEmbeddingProvider(cast(TextEmbedding, model), 2, 4).embed_texts(["First"])


def test_empty_local_embedding_makes_no_model_call() -> None:
    model = Mock()
    assert LocalEmbeddingProvider(cast(TextEmbedding, model), 2, 4).embed_texts([]) == ()
    model.embed.assert_not_called()


def test_local_provider_propagates_backend_failure() -> None:
    model = Mock()
    model.embed.side_effect = RuntimeError("model failure")
    with pytest.raises(RuntimeError, match="model failure"):
        LocalEmbeddingProvider(cast(TextEmbedding, model), 2, 4).embed_texts(["First"])

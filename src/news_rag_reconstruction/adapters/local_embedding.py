"""RECONSTRUCTED local CPU embedding; not the historical HTTP embedding provider."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

from fastembed import TextEmbedding

from news_rag_reconstruction.models import EmbeddingVector


@dataclass(frozen=True, slots=True)
class LocalEmbeddingProvider:
    model: TextEmbedding
    dimension: int
    batch_size: int

    def __post_init__(self) -> None:
        if self.dimension <= 0 or self.batch_size <= 0:
            raise ValueError("dimension and batch_size must be positive")

    def embed_texts(self, texts: Sequence[str]) -> tuple[EmbeddingVector, ...]:
        if not texts:
            return ()
        vectors = []
        for values in self.model.embed(list(texts), batch_size=self.batch_size):
            vector = tuple(float(value) for value in values)
            if len(vector) != self.dimension or not all(isfinite(value) for value in vector):
                raise ValueError("embedding dimension or finite values check failed")
            vectors.append(EmbeddingVector(vector))
        if len(vectors) != len(texts):
            raise ValueError("embedding provider must return one vector per input text")
        return tuple(vectors)

"""RECONSTRUCTED dual-vector transform; title input details are historical HOLD."""

from dataclasses import dataclass
from math import isfinite

from news_rag_reconstruction.chunking import CharacterChunker
from news_rag_reconstruction.embeddings import EmbeddingProvider
from news_rag_reconstruction.models import Article, EmbeddingVector, PointId, VectorPayload
from news_rag_reconstruction.point_ids import PointIdStrategy
from news_rag_reconstruction.search_models import bounded_integer, required_text


@dataclass(frozen=True, slots=True)
class NamedVectorPoint:
    point_id: PointId
    dense_title: EmbeddingVector
    dense_content: EmbeddingVector
    payload: VectorPayload


@dataclass(frozen=True, slots=True)
class V2IndexingPipeline:
    chunker: CharacterChunker
    embedding_provider: EmbeddingProvider
    point_id_strategy: PointIdStrategy
    dimension: int

    def __post_init__(self) -> None:
        bounded_integer(self.dimension, "dimension")

    def build_points(self, article: Article) -> tuple[NamedVectorPoint, ...]:
        chunks = self.chunker.chunk(article)
        if not chunks:
            return ()
        required_text(article.title, "title")
        vectors = tuple(
            self.embedding_provider.embed_texts([article.title, *[c.text for c in chunks]])
        )
        if len(vectors) != len(chunks) + 1:
            raise ValueError("embedding must return one vector for title and every content chunk")
        for vector in vectors:
            if (
                len(vector.values) != self.dimension
                or not all(isfinite(value) for value in vector.values)
                or not any(vector.values)
            ):
                raise ValueError("named vectors must have matching finite nonzero dimensions")
        return tuple(
            NamedVectorPoint(
                self.point_id_strategy.create(chunk.article_id, chunk.chunk_index),
                vectors[0],
                vector,
                VectorPayload(
                    chunk.article_id,
                    chunk.chunk_index,
                    chunk.text,
                    chunk.title,
                    chunk.organization,
                    chunk.published_at,
                    "RECONSTRUCTED",
                ),
            )
            for chunk, vector in zip(chunks, vectors[1:], strict=True)
        )
